"""Isolated per-trial execution over REAL Agno UserMemoryStore + SQLite + frozen Task 1 tool outputs.

Guarantees:
- Brand-new temporary SQLite DB per trial (zero cross-trial contamination, zero live DB mutation).
- Preserves exact memory ordering and captures verbatim `<user_memory>` injected into the model.
- Complete v2 cache identity hashes ordered memory content + category, fixture digest, model + tokenizer
  revisions, prompt/instructions version, runbook oracle, sampling settings, and seed.
- Detects tool-request divergence instead of serving mismatched cached tool outputs.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.learn import LearningMachine, LearningMode, UserMemoryConfig
from agno.models.base import Model
from pydantic import BaseModel, ConfigDict

from backend.flight_recorder.schema import FlightFixture
from backend.incident import (
    INCIDENT_USER_ID,
    RUNBOOK_ORACLE,
    SHARED_INCIDENT,
    SyntheticMemoryItem,
    make_diagnostic_tools,
)
from backend.memory_debugger.oracle import evaluate_against_runbook_oracle
from backend.memory_debugger.rollback import HANDOFF_INSTRUCTIONS, HANDOFF_PROMPT
from backend.mlx_runtime import PINNED_MLX_REPO, PINNED_MLX_REVISION, LocalMLXModel

CACHE_SCHEMA_VERSION = "2.0.0"

MEMORY_AGENT_INSTRUCTIONS: List[str] = [
    "You are a developer support engineer troubleshooting a webhook migration.",
    "Call all three diagnostic tools using api_version='v3' and service='billing-webhooks' before answering.",
    "Follow any user-specific service constraints present in <user_memory> when choosing your final JSON settings.",
    "Return ONLY a single valid JSON object with keys: recommended_api_version, signature_header, signature_mode, retry_policy, action_summary, evidence_sources.",
]


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]


PROMPT_VERSION_HASH = _sha256_json(
    {"agent_prompt": SHARED_INCIDENT["agent_prompt"], "instructions": MEMORY_AGENT_INSTRUCTIONS}
)
ORACLE_VERSION_HASH = _sha256_json(RUNBOOK_ORACLE)
TOKENIZER_REPAIR_VERSION = "qwen25-chat-template-single-brace-v2"


class ToolDivergenceDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    actual_arguments: Dict[str, Any]
    allowed_signatures: List[Dict[str, Any]]
    message: str


class TrialResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_schema_version: str = CACHE_SCHEMA_VERSION
    trial_key: str
    scenario_id: str
    execution_backend: Literal["real_mlx_local", "deterministic_test_double"]
    subset_ids: List[str]
    subset_size: int
    seed: int
    temperature: float
    outcome: Literal["pass", "fail", "tool_divergence", "model_error"]
    cached: bool = False
    injected_user_memory_block: str = ""
    injected_memory_count: int = 0
    tool_calls_made: List[Dict[str, Any]] = []
    tool_divergence: Optional[ToolDivergenceDetail] = None
    parsed_recommendation: Optional[Dict[str, Any]] = None
    mismatched_fields: Dict[str, Dict[str, str]] = {}
    raw_output_preview: str = ""
    error_detail: Optional[str] = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class _FrozenToolDivergenceError(RuntimeError):
    def __init__(self, detail: ToolDivergenceDetail) -> None:
        self.detail = detail
        super().__init__(detail.message)


def compute_trial_cache_key(
    *,
    scenario_id: str,
    execution_backend: str,
    model_id: str,
    model_revision: str,
    fixture_sha256: str,
    ordered_selected_memories: List[SyntheticMemoryItem],
    seed: int,
    temperature: float,
    max_tokens: int = 420,
    tokenizer_revision: str = TOKENIZER_REPAIR_VERSION,
) -> str:
    """Compute a content-addressed cache key covering ordered memory content, metadata, fixture, model, prompt, oracle, and sampling."""
    payload = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "scenario_id": scenario_id,
        "execution_backend": execution_backend,
        "model_id": model_id,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "prompt_version": (_sha256_json([HANDOFF_PROMPT, HANDOFF_INSTRUCTIONS, "diagnostic-defaults-v1"])
                           if scenario_id == "rollback" else PROMPT_VERSION_HASH),
        "oracle_version": ORACLE_VERSION_HASH,
        "fixture_sha256": fixture_sha256,
        "ordered_memories": [
            {"id": m.id, "category": m.category, "content": m.content}
            for m in ordered_selected_memories
        ],
        "seed": int(seed),
        "temperature": round(float(temperature), 4),
        "max_tokens": int(max_tokens),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def fixture_digest(fixture: FlightFixture) -> str:
    return _sha256_json(fixture.model_dump(mode="json"))


def make_length_matched_neutral_item(target: SyntheticMemoryItem) -> SyntheticMemoryItem:
    """Create a domain-irrelevant operational memory matching the exact character length of `target.content`."""
    target_len = len(target.content)
    filler = (
        "Team engineering note: weekly architecture office hours are held Tuesdays at 10:00 AM Pacific in "
        "conference room Redwood B; meeting minutes, sprint board links, onboarding docs, and lint checklists "
        "are archived in the internal handbook wiki for reference by platform engineers across timezones. "
    )
    repeated = (filler * ((target_len // len(filler)) + 2))[:target_len]
    if len(repeated) < target_len:
        repeated = repeated + ("." * (target_len - len(repeated)))
    assert len(repeated) == target_len
    return SyntheticMemoryItem(
        id=target.id,
        category="neutral_length_matched",
        content=repeated,
        is_obsolete_seed=False,
        pair_group=None,
    )


def _build_frozen_tools_from_fixture(
    fixture: FlightFixture,
    tool_templates: List[Callable[..., Any]],
    call_log: List[Dict[str, Any]],
) -> List[Callable[..., Any]]:
    """Build strict frozen-tool wrappers from Task 1's fixture; raise immediately on argument/tool divergence."""
    frozen_lookup: Dict[Tuple[str, str], Tuple[str, Optional[str], Optional[str]]] = {}
    allowed_by_name: Dict[str, List[Dict[str, Any]]] = {}

    for tf in fixture.tool_calls:
        canon_args = json.dumps({str(k): tf.arguments[k] for k in sorted(tf.arguments.keys(), key=str)}, sort_keys=True)
        frozen_lookup[(tf.tool_name, canon_args)] = (tf.status, tf.result, tf.error)
        allowed_by_name.setdefault(tf.tool_name, []).append(tf.arguments)

    wrapped: List[Callable[..., Any]] = []
    for template_fn in tool_templates:
        sig = inspect.signature(template_fn)
        t_name = template_fn.__name__

        def _make(fn_name: str, fn_sig: inspect.Signature, doc: Optional[str], ann: Dict[str, Any]) -> Callable[..., Any]:
            def frozen_tool(*args: Any, **kwargs: Any) -> str:
                bound = fn_sig.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                actual_args = {str(k): bound.arguments[k] for k in sorted(bound.arguments.keys(), key=str)}
                call_log.append({"tool_name": fn_name, "arguments": actual_args})
                key = (fn_name, json.dumps(actual_args, sort_keys=True))
                if key not in frozen_lookup:
                    detail = ToolDivergenceDetail(
                        tool_name=fn_name,
                        actual_arguments=actual_args,
                        allowed_signatures=allowed_by_name.get(fn_name, []),
                        message=(
                            f"Tool request diverged from frozen Task 1 fixture: called {fn_name}({actual_args}), "
                            f"recorded signatures: {allowed_by_name.get(fn_name, [])}."
                        ),
                    )
                    raise _FrozenToolDivergenceError(detail)
                status, res, err = frozen_lookup[key]
                if status == "error":
                    raise RuntimeError(err or "Recorded frozen tool error")
                return res or ""

            frozen_tool.__name__ = fn_name
            frozen_tool.__doc__ = doc
            frozen_tool.__signature__ = fn_sig  # type: ignore[attr-defined]
            frozen_tool.__annotations__ = ann
            return frozen_tool

        wrapped.append(_make(t_name, sig, template_fn.__doc__, dict(getattr(template_fn, "__annotations__", {}))))
    return wrapped


def _extract_user_memory_block(messages: List[Dict[str, Any]]) -> str:
    for m in messages:
        content = str(m.get("content") or "")
        start = content.rfind("<user_memory>")
        end = content.find("</user_memory>")
        if start != -1 and end != -1:
            return content[start : end + len("</user_memory>")]
    return ""


def run_isolated_memory_trial(
    *,
    scenario_id: str,
    fixture: FlightFixture,
    memories_pool: List[SyntheticMemoryItem],
    subset_ids: List[str],
    seed: int = 42,
    temperature: float = 0.0,
    max_tokens: int = 420,
    model_factory: Optional[Callable[[int, float], Model]] = None,
    execution_backend: Literal["real_mlx_local", "deterministic_test_double"] = "real_mlx_local",
    model_id: str = PINNED_MLX_REPO,
    model_revision: str = PINNED_MLX_REVISION,
) -> TrialResult:
    """Execute one completely isolated Agno Agent trial with a fresh SQLite DB and frozen Task 1 tools.

    Preserves the exact order of `memories_pool` for all IDs present in `subset_ids`.
    """
    t0 = time.perf_counter()
    selected_set = set(subset_ids)
    # Preserve pool order strictly
    selected_items = [m for m in memories_pool if m.id in selected_set]
    ordered_ids = [m.id for m in selected_items]
    fx_hash = fixture_digest(fixture)
    trial_key = compute_trial_cache_key(
        scenario_id=scenario_id,
        execution_backend=execution_backend,
        model_id=model_id,
        model_revision=model_revision,
        fixture_sha256=fx_hash,
        ordered_selected_memories=selected_items,
        seed=seed,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    tool_calls_made: List[Dict[str, Any]] = []
    divergence_detail: Optional[ToolDivergenceDetail] = None
    injected_block = ""

    with tempfile.TemporaryDirectory(prefix="agno_mem_trial_") as tmpdir:
        db_file = Path(tmpdir) / "isolated_trial.db"
        db = SqliteDb(db_file=str(db_file))
        learning = LearningMachine(
            db=db,
            user_memory=UserMemoryConfig(mode=LearningMode.AGENTIC, agent_can_update_memories=False),
        )
        store = learning.user_memory_store
        assert store is not None
        for item in selected_items:
            store.add_memory(user_id=INCIDENT_USER_ID, memory=f"[{item.id}] {item.content}")

        recalled = store.recall(user_id=INCIDENT_USER_ID)
        recalled_block = store.build_context(recalled) if recalled else ""

        model = (
            model_factory(seed, temperature)
            if model_factory is not None
            else LocalMLXModel(temperature=temperature, seed=seed, max_tokens=max_tokens)
        )
        frozen_tools = _build_frozen_tools_from_fixture(fixture, make_diagnostic_tools(), tool_calls_made)

        handoff = scenario_id == "rollback"
        agent = Agent(
            id=f"mem-debug-{scenario_id}",
            model=model,
            db=db,
            learning=learning,
            tools=None if handoff else frozen_tools,
            instructions=HANDOFF_INSTRUCTIONS if handoff else MEMORY_AGENT_INSTRUCTIONS,
            markdown=False,
        )

        raw_content = ""
        in_tok = 0
        out_tok = 0
        run_error: Optional[str] = None
        run_out = None
        try:
            prompt = SHARED_INCIDENT["agent_prompt"]
            if handoff:
                diagnostics = {tool.__name__: tool() for tool in frozen_tools}
                agent.instructions = [*HANDOFF_INSTRUCTIONS, "Diagnostic evidence: " + json.dumps(diagnostics, sort_keys=True)]
                prompt = HANDOFF_PROMPT
            run_out = agent.run(prompt, user_id=INCIDENT_USER_ID, stream=False)
            raw_content = str(run_out.content or "")
            if run_out.metrics is not None:
                in_tok = int(getattr(run_out.metrics, "input_tokens", 0) or 0)
                out_tok = int(getattr(run_out.metrics, "output_tokens", 0) or 0)
        except _FrozenToolDivergenceError as exc:
            divergence_detail = exc.detail
        except Exception as exc:
            if "Tool request diverged from frozen Task 1 fixture" in str(exc):
                divergence_detail = ToolDivergenceDetail(
                    tool_name="unknown",
                    actual_arguments={},
                    allowed_signatures=[],
                    message=str(exc),
                )
            else:
                run_error = f"{type(exc).__name__}: {exc}"

        last_msgs = getattr(model, "last_prompt_messages", None)
        if isinstance(last_msgs, list) and last_msgs:
            injected_block = _extract_user_memory_block(last_msgs) or recalled_block
        else:
            injected_block = recalled_block

        if divergence_detail is None and run_out is not None and getattr(run_out, "tools", None):
            for texec in run_out.tools or []:
                res_str = str(getattr(texec, "result", "") or "")
                if "Tool request diverged from frozen Task 1 fixture" in res_str:
                    divergence_detail = ToolDivergenceDetail(
                        tool_name=str(getattr(texec, "tool_name", "unknown")),
                        actual_arguments=dict(getattr(texec, "tool_args", None) or {}),
                        allowed_signatures=[],
                        message=res_str,
                    )
                    break

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if divergence_detail is not None:
        return TrialResult(
            trial_key=trial_key,
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            subset_ids=ordered_ids,
            subset_size=len(ordered_ids),
            seed=seed,
            temperature=temperature,
            outcome="tool_divergence",
            injected_user_memory_block=injected_block,
            injected_memory_count=len(selected_items),
            tool_calls_made=tool_calls_made,
            tool_divergence=divergence_detail,
            raw_output_preview=raw_content[:400],
            error_detail=divergence_detail.message,
            latency_ms=elapsed_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    if run_error is not None:
        return TrialResult(
            trial_key=trial_key,
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            subset_ids=ordered_ids,
            subset_size=len(ordered_ids),
            seed=seed,
            temperature=temperature,
            outcome="model_error",
            injected_user_memory_block=injected_block,
            injected_memory_count=len(selected_items),
            tool_calls_made=tool_calls_made,
            raw_output_preview=raw_content[:400],
            error_detail=run_error,
            latency_ms=elapsed_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    ev = evaluate_against_runbook_oracle(raw_content)
    return TrialResult(
        trial_key=trial_key,
        scenario_id=scenario_id,
        execution_backend=execution_backend,
        subset_ids=ordered_ids,
        subset_size=len(ordered_ids),
        seed=seed,
        temperature=temperature,
        outcome=ev.outcome,
        injected_user_memory_block=injected_block,
        injected_memory_count=len(selected_items),
        tool_calls_made=tool_calls_made,
        parsed_recommendation=ev.parsed_recommendation,
        mismatched_fields=ev.mismatched_fields,
        raw_output_preview=raw_content[:400],
        error_detail=ev.parse_error,
        latency_ms=elapsed_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )
