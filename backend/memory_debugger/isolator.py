"""General Leave-One-Out + Budgeted Delta Debugging isolator for Agno UserMemory regressions.

Methodological guardrails:
- Runs repeated full-memory and empty-memory controls (default 5 each) BEFORE isolating.
- Reserves explicit verification budget so subset search never starves removal/reintroduction checks.
- General Leave-One-Out (LOO) screen preserves memory order and never hardcodes any culprit ID.
- Runs repeated removal + repeated reintroduction + solo sufficiency + length-matched neutral replacement
  control to distinguish semantic text effects from pure context-length effects.
- Falls back to budgeted ddmin when no single-item removal resolves the failure.
- Claims `observed_1_minimal=True` ONLY after verifying every single-item removal from the suspect set.
- Content-addressed v2 cache invalidates stale entries automatically when memory text or config changes.
- Never claims global minimality, unique cause, or guaranteed logarithmic time; never deletes live memories.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from agno.models.base import Model
from pydantic import BaseModel, ConfigDict

from backend.config import MEMORY_DATA_DIR
from backend.flight_recorder.schema import FlightFixture
from backend.incident import SyntheticMemoryItem
from backend.memory_debugger.rollback import HANDOFF_INSTRUCTIONS, HANDOFF_PROMPT
from backend.memory_debugger.trial_runner import (
    CACHE_SCHEMA_VERSION,
    TrialResult,
    compute_trial_cache_key,
    fixture_digest,
    make_length_matched_neutral_item,
    run_isolated_memory_trial,
)
from backend.mlx_runtime import PINNED_MLX_REPO, PINNED_MLX_REVISION


class ControlSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["full_memory", "empty_memory"]
    repetitions: int
    pass_count: int
    fail_count: int
    tool_divergence_count: int
    model_error_count: int
    trials: List[TrialResult]


class LengthMatchedControl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    replaced_ids: List[str]
    matched_char_lengths: Dict[str, int]
    pass_count: int
    fail_count: int
    repetitions: int
    semantic_text_effect_supported: bool
    trials: List[TrialResult]


class VerificationCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    removal_flips_to_pass: bool
    removal_pass_count: int = 0
    removal_repetitions: int = 0
    reintroduction_reproduces_fail: bool
    reintroduction_fail_count: int = 0
    reintroduction_repetitions: int = 0
    suspect_only_reproduces_fail: bool
    every_single_item_removal_checked: bool
    observed_1_minimal: bool
    removal_trial: Optional[TrialResult] = None
    removal_trials: List[TrialResult] = []
    reintroduction_trial: Optional[TrialResult] = None
    reintroduction_trials: List[TrialResult] = []
    suspect_only_trial: Optional[TrialResult] = None
    one_item_removal_trials: List[TrialResult] = []
    length_matched_control: Optional[LengthMatchedControl] = None


class MemoryDebugReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_version: str = "2.0.0"
    generated_at_utc: str
    scenario_id: str
    execution_backend: Literal["real_mlx_local", "deterministic_test_double"]
    model_id: str
    model_revision: str
    status: Literal[
        "no_smaller_subset",
        "isolated_reproducing_subset",
        "isolated_necessary_with_context_interaction",
        "clean_control_no_regression",
        "inconclusive_unstable_controls",
        "inconclusive_budget_exhausted",
        "inconclusive_tool_divergence",
        "inconclusive_verification_failed",
    ]
    summary: str
    guarantees_and_caveats: List[str]
    live_memories_deleted: int = 0
    memory_catalog: List[Dict[str, Any]]
    full_control: ControlSummary
    empty_control: ControlSummary
    suspect_ids: List[str]
    necessary_single_ids: List[str] = []
    suspect_items: List[Dict[str, Any]]
    observed_1_minimal: bool
    verification: Optional[VerificationCheck] = None
    trial_budget: int
    reserved_verification_budget: int = 0
    fresh_trials_executed: int
    cache_hits: int
    total_probe_steps: int
    search_trace: List[Dict[str, Any]]


def _summarize_controls(label: Literal["full_memory", "empty_memory"], trials: List[TrialResult]) -> ControlSummary:
    return ControlSummary(
        label=label,
        repetitions=len(trials),
        pass_count=sum(1 for t in trials if t.outcome == "pass"),
        fail_count=sum(1 for t in trials if t.outcome == "fail"),
        tool_divergence_count=sum(1 for t in trials if t.outcome == "tool_divergence"),
        model_error_count=sum(1 for t in trials if t.outcome == "model_error"),
        trials=trials,
    )


def present_memory_report(data: Dict[str, Any]) -> Dict[str, Any]:
    """Interpret old full-set results without rewriting the recorded experiment."""
    if (
        data.get("status") == "isolated_reproducing_subset"
        and data.get("suspect_ids")
        and set(data["suspect_ids"]) == {item["id"] for item in data["memory_catalog"]}
    ):
        return {**data, "status": "no_smaller_subset", "summary": _FULL_SET_SUMMARY}
    return data


_FULL_SET_SUMMARY = (
    "The full set reproduced the failure. No smaller set was isolated. "
    "The search does not identify an individual cause."
)


def run_memory_debugger(
    *,
    scenario_id: str,
    fixture: FlightFixture,
    memories_pool: List[SyntheticMemoryItem],
    control_repetitions: int = 5,
    verify_repetitions: int = 3,
    trial_budget: int = 48,
    base_seed: int = 42,
    temperature: float = 0.0,
    model_factory: Optional[Callable[[int, float], Model]] = None,
    execution_backend: Literal["real_mlx_local", "deterministic_test_double"] = "real_mlx_local",
    model_id: str = PINNED_MLX_REPO,
    model_revision: str = PINNED_MLX_REVISION,
    cache_file: Optional[Path] = None,
    search_strategy: Literal["loo", "ddmin"] = "loo",
) -> MemoryDebugReport:
    """Run controls, stability gate, general LOO screen + budgeted ddmin, and full verification suite."""
    if search_strategy not in ("loo", "ddmin"):
        raise ValueError("Expected loo or ddmin for search_strategy.")
    if min(control_repetitions, verify_repetitions, trial_budget) < 1:
        raise ValueError("Control count, verification count and trial budget must be positive.")
    all_ids = [m.id for m in memories_pool]
    if not all_ids or len(set(all_ids)) != len(all_ids):
        raise ValueError("A nonempty pool with distinct memory IDs is required.")
    mem_by_id = {m.id: m for m in memories_pool}
    catalog = [
        {
            "id": m.id,
            "category": m.category,
            "content": m.content,
            "char_length": len(m.content),
        }
        for m in memories_pool
    ]

    caveats = [
        "Only reports an observed reproducing or necessary subset; never claims global minimality or a unique cause.",
        "Claims `observed_1_minimal=true` only after checking every single-item removal from the suspect set.",
        "Budgeted search reserves verification slots and is NOT guaranteed logarithmic.",
        "Every trial runs in an isolated temporary SQLite DB; zero live memories are modified or deleted.",
    ]

    if scenario_id == "rollback":
        caveats.extend([
            "Designed stress case with synthetic, stale service guidance. No production inference.",
            "The three diagnostics were replayed before model inference using the unchanged webhook fixture.",
            *HANDOFF_INSTRUCTIONS,
            HANDOFF_PROMPT,
        ])
    if search_strategy == "ddmin":
        caveats.append("Partition-first search does not test every deletion from the original pool.")

    # Load v2 cache safely, ignoring any legacy v1 entries lacking CACHE_SCHEMA_VERSION == "2.0.0"
    cache_store: Dict[str, Dict[str, Any]] = {}
    if cache_file is not None and cache_file.exists():
        try:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if isinstance(v, dict) and v.get("cache_schema_version") == CACHE_SCHEMA_VERSION:
                        cache_store[k] = v
        except Exception:
            cache_store = {}

    fresh_trials = 0
    cache_hits = 0
    search_trace: List[Dict[str, Any]] = []
    budget_exhausted = False
    fx_hash = fixture_digest(fixture)

    # Reserve explicit budget for verification (repeated removal + reintroduction + solo + length-matched neutral)
    verify_reps = min(verify_repetitions, control_repetitions)
    reserved_verify = min(trial_budget, 2 * verify_reps + 1 + min(2, verify_reps))
    search_cap = trial_budget - reserved_verify

    def _probe(
        subset: List[str],
        seed: int,
        phase: str,
        *,
        custom_pool: Optional[List[SyntheticMemoryItem]] = None,
        allow_reserved: bool = False,
    ) -> Optional[TrialResult]:
        nonlocal fresh_trials, cache_hits, budget_exhausted
        active_pool = custom_pool if custom_pool is not None else memories_pool
        sub_set = set(subset)
        ordered_items = [m for m in active_pool if m.id in sub_set]
        ordered_ids = [m.id for m in ordered_items]

        tkey = compute_trial_cache_key(
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
            fixture_sha256=fx_hash,
            ordered_selected_memories=ordered_items,
            seed=seed,
            temperature=temperature,
        )
        # Confirmation must actually rerun inference, even when identical control keys exist.
        confirm = execution_backend == "real_mlx_local" and phase.startswith(
            ("verify_removal_", "verify_reintroduction_", "verify_length_matched_neutral_", "verify_suspect_only")
        )
        if tkey in cache_store and not confirm:
            cache_hits += 1
            tr = TrialResult.model_validate({**cache_store[tkey], "cached": True})
            search_trace.append(
                {
                    "step": len(search_trace),
                    "phase": phase,
                    "subset_ids": ordered_ids,
                    "subset_size": len(ordered_ids),
                    "seed": seed,
                    "outcome": tr.outcome,
                    "cached": True,
                    "latency_ms": tr.latency_ms,
                    "recommended_api_version": (tr.parsed_recommendation or {}).get("recommended_api_version"),
                }
            )
            return tr

        limit = trial_budget if allow_reserved else search_cap
        if fresh_trials >= limit:
            budget_exhausted = True
            return None

        tr = run_isolated_memory_trial(
            scenario_id=scenario_id,
            fixture=fixture,
            memories_pool=active_pool,
            subset_ids=ordered_ids,
            seed=seed,
            temperature=temperature,
            model_factory=model_factory,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
        )
        fresh_trials += 1
        if tr.outcome in ("fail", "pass") and not confirm:
            cache_store[tkey] = tr.model_dump(mode="json")
        if cache_file is not None and not confirm:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cache_store, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        search_trace.append(
            {
                "step": len(search_trace),
                "phase": phase,
                "subset_ids": ordered_ids,
                "subset_size": len(ordered_ids),
                "seed": seed,
                "outcome": tr.outcome,
                "cached": False,
                "latency_ms": tr.latency_ms,
                "recommended_api_version": (tr.parsed_recommendation or {}).get("recommended_api_version"),
            }
        )
        return tr

    # Step 1: Repeated full-memory and empty-memory controls
    full_trials: List[TrialResult] = []
    empty_trials: List[TrialResult] = []
    for rep in range(control_repetitions):
        seed_i = base_seed + rep
        t_full = _probe(all_ids, seed_i, f"control_full_{rep + 1}", allow_reserved=True)
        if t_full is not None:
            full_trials.append(t_full)
        t_empty = _probe([], seed_i, f"control_empty_{rep + 1}", allow_reserved=True)
        if t_empty is not None:
            empty_trials.append(t_empty)

    full_ctrl = _summarize_controls("full_memory", full_trials)
    empty_ctrl = _summarize_controls("empty_memory", empty_trials)

    if budget_exhausted:
        return MemoryDebugReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
            status="inconclusive_budget_exhausted",
            summary="Budget exhausted before all full and empty control trials completed.",
            guarantees_and_caveats=caveats,
            memory_catalog=catalog,
            full_control=full_ctrl,
            empty_control=empty_ctrl,
            suspect_ids=[],
            suspect_items=[],
            observed_1_minimal=False,
            trial_budget=trial_budget,
            reserved_verification_budget=reserved_verify,
            fresh_trials_executed=fresh_trials,
            cache_hits=cache_hits,
            total_probe_steps=len(search_trace),
            search_trace=search_trace,
        )

    if full_ctrl.tool_divergence_count or empty_ctrl.tool_divergence_count:
        return MemoryDebugReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
            status="inconclusive_tool_divergence",
            summary=(
                f"Control trials diverged from frozen tool calls in "
                f"{full_ctrl.tool_divergence_count + empty_ctrl.tool_divergence_count}/{full_ctrl.repetitions + empty_ctrl.repetitions} trials; halted without serving mismatched cached tool output."
            ),
            guarantees_and_caveats=caveats,
            memory_catalog=catalog,
            full_control=full_ctrl,
            empty_control=empty_ctrl,
            suspect_ids=[],
            suspect_items=[],
            observed_1_minimal=False,
            trial_budget=trial_budget,
            reserved_verification_budget=reserved_verify,
            fresh_trials_executed=fresh_trials,
            cache_hits=cache_hits,
            total_probe_steps=len(search_trace),
            search_trace=search_trace,
        )

    if (
        full_ctrl.repetitions > 0
        and full_ctrl.fail_count == 0
        and full_ctrl.pass_count == full_ctrl.repetitions
        and empty_ctrl.pass_count == empty_ctrl.repetitions
    ):
        return MemoryDebugReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
            status="clean_control_no_regression",
            summary=(
                f"Clean control verified: full-memory ({full_ctrl.pass_count}/{full_ctrl.repetitions} pass) and "
                f"empty-memory ({empty_ctrl.pass_count}/{empty_ctrl.repetitions} pass) both match the v3 runbook oracle."
            ),
            guarantees_and_caveats=caveats,
            memory_catalog=catalog,
            full_control=full_ctrl,
            empty_control=empty_ctrl,
            suspect_ids=[],
            suspect_items=[],
            observed_1_minimal=False,
            trial_budget=trial_budget,
            reserved_verification_budget=reserved_verify,
            fresh_trials_executed=fresh_trials,
            cache_hits=cache_hits,
            total_probe_steps=len(search_trace),
            search_trace=search_trace,
        )

    full_fail_rate = full_ctrl.fail_count / max(1, full_ctrl.repetitions)
    empty_pass_rate = empty_ctrl.pass_count / max(1, empty_ctrl.repetitions)
    if full_fail_rate < 0.80 or empty_pass_rate < 0.80 or full_ctrl.model_error_count or empty_ctrl.model_error_count:
        return MemoryDebugReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
            status="inconclusive_unstable_controls",
            summary=(
                f"Inconclusive: controls did not show a stable separation "
                f"(full fail rate {full_fail_rate:.0%}, empty pass rate {empty_pass_rate:.0%}, "
                f"model errors {full_ctrl.model_error_count + empty_ctrl.model_error_count}). "
                f"Refusing to attribute blame to individual memories."
            ),
            guarantees_and_caveats=caveats,
            memory_catalog=catalog,
            full_control=full_ctrl,
            empty_control=empty_ctrl,
            suspect_ids=[],
            suspect_items=[],
            observed_1_minimal=False,
            trial_budget=trial_budget,
            reserved_verification_budget=reserved_verify,
            fresh_trials_executed=fresh_trials,
            cache_hits=cache_hits,
            total_probe_steps=len(search_trace),
            search_trace=search_trace,
        )

    # Partition-first search avoids the linear full-pool screen for expensive trials.
    necessary_singles: List[str] = []
    loo_completed = True
    for mid in (all_ids if search_strategy == "loo" else []):
        sub_minus_one = [x for x in all_ids if x != mid]
        tr = _probe(sub_minus_one, base_seed, f"loo_drop_{mid}")
        if tr is None:
            loo_completed = False
            break
        if tr.outcome == "pass":
            necessary_singles.append(mid)

    suspect_ids: List[str] = []
    if loo_completed and necessary_singles:
        # Candidate set is the exact set of individually necessary items discovered by LOO
        # (size 1 for single cause or context-interacting single cause; size 2 for an interacting pair!)
        suspect_ids = list(necessary_singles)
    elif not budget_exhausted:

        current = list(all_ids)
        n_gran = 2
        while len(current) >= 2 and not budget_exhausted:
            chunk_size = len(current) // n_gran
            rem = len(current) % n_gran
            chunks: List[List[str]] = []
            pos = 0
            for i in range(n_gran):
                sz = chunk_size + (1 if i < rem else 0)
                if sz > 0:
                    chunks.append(current[pos : pos + sz])
                    pos += sz

            reduced = False
            for idx, chunk in enumerate(chunks):
                tr = _probe(chunk, base_seed, f"ddmin_chunk_n{n_gran}_{idx}")
                if tr is None:
                    break
                if tr.outcome == "fail":
                    current = chunk
                    n_gran = 2
                    reduced = True
                    break

            if reduced or budget_exhausted:
                continue

            if n_gran > 2:
                for idx, chunk in enumerate(chunks):
                    chunk_set = set(chunk)
                    complement = [x for x in current if x not in chunk_set]
                    if not complement:
                        continue
                    tr = _probe(complement, base_seed, f"ddmin_complement_n{n_gran}_{idx}")
                    if tr is None:
                        break
                    if tr.outcome == "fail":
                        current = complement
                        n_gran = max(n_gran - 1, 2)
                        reduced = True
                        break

            if not reduced and not budget_exhausted:
                if n_gran >= len(current):
                    break
                n_gran = min(len(current), n_gran * 2)
        suspect_ids = list(current)
    else:
        suspect_ids = list(necessary_singles)

    suspect_items = [
        {"id": mid, "category": mem_by_id[mid].category, "content": mem_by_id[mid].content}
        for mid in suspect_ids
    ]

    if budget_exhausted:
        return MemoryDebugReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
            status="inconclusive_budget_exhausted",
            summary=(
                f"Trial budget ({trial_budget} fresh trials) exhausted during search before a candidate subset could be verified."
            ),
            guarantees_and_caveats=caveats,
            memory_catalog=catalog,
            full_control=full_ctrl,
            empty_control=empty_ctrl,
            suspect_ids=[],
            necessary_single_ids=necessary_singles,
            suspect_items=[],
            observed_1_minimal=False,
            trial_budget=trial_budget,
            reserved_verification_budget=reserved_verify,
            fresh_trials_executed=fresh_trials,
            cache_hits=cache_hits,
            total_probe_steps=len(search_trace),
            search_trace=search_trace,
        )

    # Step 4: Reserved Verification Suite (repeated removal, repeated reintroduction, solo sufficiency, length-matched neutral)
    budget_exhausted = False  # Allow using the explicitly reserved verification slots
    without_suspects = [x for x in all_ids if x not in set(suspect_ids)]

    removal_trials: List[TrialResult] = []
    reintro_trials: List[TrialResult] = []
    for rep in range(verify_reps):
        seed_i = base_seed + rep
        rt = _probe(without_suspects, seed_i, f"verify_removal_{rep + 1}", allow_reserved=True)
        if rt is not None:
            removal_trials.append(rt)
        ri = _probe(all_ids, seed_i, f"verify_reintroduction_{rep + 1}", allow_reserved=True)
        if ri is not None:
            reintro_trials.append(ri)

    suspect_only_trial = _probe(suspect_ids, base_seed, "verify_suspect_only", allow_reserved=True)

    # Length-matched neutral replacement control (in-place at exact same positions, identical char lengths!)
    neutral_pool = [
        make_length_matched_neutral_item(m) if m.id in set(suspect_ids) else m
        for m in memories_pool
    ]
    neutral_trials: List[TrialResult] = []
    for rep in range(min(2, verify_reps)):
        nt = _probe(
            all_ids,
            base_seed + rep,
            f"verify_length_matched_neutral_{rep + 1}",
            custom_pool=neutral_pool,
            allow_reserved=True,
        )
        if nt is not None:
            neutral_trials.append(nt)

    length_matched_ctrl = LengthMatchedControl(
        replaced_ids=list(suspect_ids),
        matched_char_lengths={mid: len(mem_by_id[mid].content) for mid in suspect_ids},
        pass_count=sum(1 for t in neutral_trials if t.outcome == "pass"),
        fail_count=sum(1 for t in neutral_trials if t.outcome == "fail"),
        repetitions=len(neutral_trials),
        semantic_text_effect_supported=bool(neutral_trials) and all(t.outcome == "pass" for t in neutral_trials),
        trials=neutral_trials,
    )

    # Exhaustive 1-item removal check on suspect_ids ONLY when suspect_only reproduces fail
    one_item_trials: List[TrialResult] = []
    all_single_removals_checked = False
    all_single_removals_passed = False
    if suspect_only_trial is not None and suspect_only_trial.outcome == "fail":
        all_single_removals_checked = True
        all_single_removals_passed = True
        for mid in suspect_ids:
            sub_minus_one = [x for x in suspect_ids if x != mid]
            tr = _probe(sub_minus_one, base_seed, f"verify_1_minimal_drop_{mid}", allow_reserved=True)
            if tr is None:
                all_single_removals_checked = False
                all_single_removals_passed = False
                break
            one_item_trials.append(tr)
            if tr.outcome != "pass":
                all_single_removals_passed = False

    if budget_exhausted or not removal_trials or not reintro_trials or suspect_only_trial is None:
        return MemoryDebugReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            scenario_id=scenario_id,
            execution_backend=execution_backend,
            model_id=model_id,
            model_revision=model_revision,
            status="inconclusive_budget_exhausted",
            summary=(
                f"Trial budget ({trial_budget}) exhausted before completing full removal/reintroduction verification. "
                f"Observed candidate(s): {suspect_ids}."
            ),
            guarantees_and_caveats=caveats,
            memory_catalog=catalog,
            full_control=full_ctrl,
            empty_control=empty_ctrl,
            suspect_ids=suspect_ids,
            necessary_single_ids=necessary_singles,
            suspect_items=suspect_items,
            observed_1_minimal=False,
            trial_budget=trial_budget,
            reserved_verification_budget=reserved_verify,
            fresh_trials_executed=fresh_trials,
            cache_hits=cache_hits,
            total_probe_steps=len(search_trace),
            search_trace=search_trace,
        )

    rem_pass = sum(1 for t in removal_trials if t.outcome == "pass")
    reintro_fail = sum(1 for t in reintro_trials if t.outcome == "fail")
    removal_flips = rem_pass == len(removal_trials)
    reintro_fails = reintro_fail == len(reintro_trials)
    suspect_only_fails = suspect_only_trial.outcome == "fail"
    is_1_minimal = bool(suspect_ids) and suspect_only_fails and all_single_removals_checked and all_single_removals_passed

    verification = VerificationCheck(
        removal_flips_to_pass=removal_flips,
        removal_pass_count=rem_pass,
        removal_repetitions=len(removal_trials),
        reintroduction_reproduces_fail=reintro_fails,
        reintroduction_fail_count=reintro_fail,
        reintroduction_repetitions=len(reintro_trials),
        suspect_only_reproduces_fail=suspect_only_fails,
        every_single_item_removal_checked=all_single_removals_checked,
        observed_1_minimal=is_1_minimal,
        removal_trial=removal_trials[0],
        removal_trials=removal_trials,
        reintroduction_trial=reintro_trials[0],
        reintroduction_trials=reintro_trials,
        suspect_only_trial=suspect_only_trial,
        one_item_removal_trials=one_item_trials,
        length_matched_control=length_matched_ctrl,
    )

    invalid_trials = [step for step in search_trace if step["outcome"] not in ("pass", "fail")]
    if invalid_trials:
        status = "inconclusive_verification_failed"
        summary = "Some probes failed to run or diverged from the tool fixture. No cause was established."
        is_1_minimal = False
        verification.observed_1_minimal = False
    elif removal_flips and reintro_fails and suspect_only_fails and len(suspect_ids) == len(all_ids):
        status = "no_smaller_subset"
        summary = _FULL_SET_SUMMARY
    elif removal_flips and reintro_fails and suspect_only_fails:
        status = "isolated_reproducing_subset"
        summary = (
            f"The {len(suspect_ids)}-item subset reproduced the failure. "
            f"Removing the subset passed {rem_pass}/{len(removal_trials)} times. "
            f"Restoring it failed {reintro_fail}/{len(reintro_trials)} times."
        )
    elif removal_flips and reintro_fails and suspect_only_trial.outcome == "pass":
        status = "isolated_necessary_with_context_interaction"
        summary = (
            "Removing this group changed the answer, but the group alone passed. "
            "The result depends on surrounding context."
        )
    else:
        status = "inconclusive_verification_failed"
        summary = "The candidate group did not reliably reverse and restore the failure."

    return MemoryDebugReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        scenario_id=scenario_id,
        execution_backend=execution_backend,
        model_id=model_id,
        model_revision=model_revision,
        status=status,
        summary=summary,
        guarantees_and_caveats=caveats,
        memory_catalog=catalog,
        full_control=full_ctrl,
        empty_control=empty_ctrl,
        suspect_ids=suspect_ids,
        necessary_single_ids=necessary_singles,
        suspect_items=suspect_items,
        observed_1_minimal=is_1_minimal,
        verification=verification,
        trial_budget=trial_budget,
        reserved_verification_budget=reserved_verify,
        fresh_trials_executed=fresh_trials,
        cache_hits=cache_hits,
        total_probe_steps=len(search_trace),
        search_trace=search_trace,
    )


def save_memory_report(report: MemoryDebugReport, path: Optional[Path] = None, version_suffix: str = "_v2") -> Path:
    out_path = path or (
        MEMORY_DATA_DIR / f"memory_debug_{report.scenario_id}_{report.execution_backend}{version_suffix}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return out_path
