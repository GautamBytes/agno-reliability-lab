"""Local Apple Silicon MLX runtime providing:
1) Pinned model loader under project-local HF cache.
2) Real constrained next-token log-probability scoring over binary labels.
3) LocalMLXDecisionModel(agno.models.decision.DecisionModel) for Agno's real reply_not_needed path.
4) LocalMLXModel(agno.models.base.Model) supporting tool calls + structured responses in Agno 3.3.5.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Tuple, Type, Union

from pydantic import BaseModel

from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.decision.base import DecisionModel
from agno.models.decision.types import BinaryQuestion, Choice, DecisionResult, Score, State
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.tools.function import Function

from backend.config import HF_CACHE_DIR, PINNED_MLX_REPO, PINNED_MLX_REVISION_FILE

PINNED_MLX_REVISION = "4f83f8f146fdf28b512a06562b671d7af4fab457"

_MODEL_LOCK = threading.Lock()
_LOADED_MODEL: Any = None
_LOADED_TOKENIZER: Any = None
_LOADED_PATH: Optional[str] = None


def ensure_pinned_model_manifest() -> Dict[str, Any]:
    """Write or read the pinned local model manifest."""
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    snap_dir = (
        HF_CACHE_DIR
        / "hub"
        / f"models--{PINNED_MLX_REPO.replace('/', '--')}"
        / "snapshots"
        / PINNED_MLX_REVISION
    )
    manifest = {
        "repo_id": PINNED_MLX_REPO,
        "revision": PINNED_MLX_REVISION,
        "local_snapshot_path": str(snap_dir),
        "present_locally": snap_dir.exists(),
    }
    PINNED_MLX_REVISION_FILE.parent.mkdir(parents=True, exist_ok=True)
    PINNED_MLX_REVISION_FILE.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def get_mlx_model_and_tokenizer() -> Tuple[Any, Any, str]:
    """Lazily load and cache the pinned MLX model and tokenizer from local snapshot."""
    global _LOADED_MODEL, _LOADED_TOKENIZER, _LOADED_PATH
    if _LOADED_MODEL is not None and _LOADED_TOKENIZER is not None and _LOADED_PATH is not None:
        return _LOADED_MODEL, _LOADED_TOKENIZER, _LOADED_PATH

    with _MODEL_LOCK:
        if _LOADED_MODEL is not None and _LOADED_TOKENIZER is not None and _LOADED_PATH is not None:
            return _LOADED_MODEL, _LOADED_TOKENIZER, _LOADED_PATH

        os.environ["HF_HOME"] = str(HF_CACHE_DIR)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
        manifest = ensure_pinned_model_manifest()
        snap_path = Path(manifest["local_snapshot_path"])
        if not snap_path.exists():
            from huggingface_hub import snapshot_download

            downloaded = snapshot_download(repo_id=PINNED_MLX_REPO, revision=PINNED_MLX_REVISION)
            snap_path = Path(downloaded)
            ensure_pinned_model_manifest()

        from mlx_lm import load

        model, tokenizer = load(str(snap_path))
        # Repair upstream HuggingFace Qwen2.5 tokenizer chat_template typo (`{{"name": ...}}` -> `{"name": ...}`)
        if getattr(tokenizer, "chat_template", None) and '{{\\"name\\"' in tokenizer.chat_template:
            tokenizer.chat_template = tokenizer.chat_template.replace(
                '{{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}}',
                '{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}',
            )
        _LOADED_MODEL = model
        _LOADED_TOKENIZER = tokenizer
        _LOADED_PATH = str(snap_path)
        return model, tokenizer, str(snap_path)


def _single_token_id(tokenizer: Any, label: str) -> int:
    """Resolve a label to a single vocabulary token ID (preferring exact token match)."""
    ids = tokenizer.encode(label, add_special_tokens=False)
    if len(ids) == 1:
        return int(ids[0])
    # Fallback: check exact token lookup
    vocab = tokenizer.get_vocab()
    if label in vocab:
        return int(vocab[label])
    raise ValueError(f"Label '{label}' does not map to a single token (got {ids}).")


def score_binary_labels_mlx(
    system_prompt: str,
    user_prompt: str,
    yes_label: str = "YES",
    no_label: str = "NO",
) -> Dict[str, Any]:
    """Run one MLX forward pass and extract exact next-token logprobs for YES vs NO."""
    import mlx.core as mx

    t0 = time.perf_counter()
    model, tokenizer, _ = get_mlx_model_and_tokenizer()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    yes_id = _single_token_id(tokenizer, yes_label)
    no_id = _single_token_id(tokenizer, no_label)

    # Also capture lowercase / Title-case single-token variants to report mass transparently
    yes_variants = []
    no_variants = []
    for tok in (yes_label, yes_label.lower(), yes_label.capitalize()):
        tids = tokenizer.encode(tok, add_special_tokens=False)
        if len(tids) == 1 and int(tids[0]) not in yes_variants:
            yes_variants.append(int(tids[0]))
    for tok in (no_label, no_label.lower(), no_label.capitalize()):
        tids = tokenizer.encode(tok, add_special_tokens=False)
        if len(tids) == 1 and int(tids[0]) not in no_variants:
            no_variants.append(int(tids[0]))

    with _MODEL_LOCK:
        tokens = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(tokens)
        last_logits = logits[0, -1, :].astype(mx.float32)
        log_probs = last_logits - mx.logsumexp(last_logits, axis=-1, keepdims=True)
        mx.eval(log_probs)

        logp_yes = float(log_probs[yes_id].item())
        logp_no = float(log_probs[no_id].item())
        top_id = int(mx.argmax(last_logits).item())
        top_token = tokenizer.decode([top_id])
        top_logp = float(log_probs[top_id].item())

        # Sum probability across canonical exact token pair
        p_yes_abs = math.exp(logp_yes)
        p_no_abs = math.exp(logp_no)
        label_mass = p_yes_abs + p_no_abs

        # Numerically stable binary softmax over constrained {YES, NO}
        logit_diff = logp_yes - logp_no
        if logit_diff >= 0:
            p_yes_constrained = 1.0 / (1.0 + math.exp(-logit_diff))
        else:
            ez = math.exp(logit_diff)
            p_yes_constrained = ez / (1.0 + ez)

        # Also compute variant-summed mass for diagnostic transparency
        mass_yes_var = sum(math.exp(float(log_probs[i].item())) for i in yes_variants)
        mass_no_var = sum(math.exp(float(log_probs[i].item())) for i in no_variants)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "yes_token": yes_label,
        "no_token": no_label,
        "yes_token_id": yes_id,
        "no_token_id": no_id,
        "logp_yes": logp_yes,
        "logp_no": logp_no,
        "logit_margin_yes_minus_no": logit_diff,
        "p_yes_uncalibrated": p_yes_constrained,
        "p_no_uncalibrated": 1.0 - p_yes_constrained,
        "exact_label_mass": label_mass,
        "variant_label_mass": mass_yes_var + mass_no_var,
        "top_vocab_token": top_token,
        "top_vocab_prob": math.exp(top_logp),
        "input_tokens": len(prompt_ids),
        "output_tokens": 1,
        "latency_ms": latency_ms,
        "model_repo": PINNED_MLX_REPO,
        "model_revision": PINNED_MLX_REVISION,
    }


def _render_state_readable(state: State) -> str:
    """Render Agno DecisionModel state cleanly while preserving every field verbatim."""
    if isinstance(state, str):
        return state
    if isinstance(state, list):
        return "\n".join(str(x) for x in state)
    if isinstance(state, dict) and "thread" in state and "new_message" in state:
        lines: List[str] = ["Thread so far:"]
        thread = state.get("thread") or []
        if not thread:
            lines.append("  (no prior messages)")
        for turn in thread:
            speaker = turn.get("speaker", "unknown")
            text = str(turn.get("text", "")).strip()
            lines.append(f"  [{speaker}]: {text}")
        nm = state.get("new_message") or {}
        lines.append("")
        lines.append(f"New untagged message from [{nm.get('speaker', 'unknown')}]:")
        lines.append(f"  {str(nm.get('text', '')).strip()}")
        lines.append("")
        lines.append(f"assistant_sent_previous_message: {state.get('assistant_sent_previous_message')}")
        lines.append(f"assistant_awaits_approval: {state.get('assistant_awaits_approval')}")
        return "\n".join(lines)
    return json.dumps(state, indent=2, default=str)


def _format_decision_prompt(state: State, question_name: str, question: BinaryQuestion) -> Tuple[str, str]:
    """Build deterministic binary classification prompt for Agno BinaryQuestion/Predicate."""
    sys_prompt = (
        "You classify whether an AI assistant should reply to a new untagged message in a thread. "
        "Output ONLY a single uppercase token: YES or NO."
    )
    rubric_lines = [f"Task ({question_name}): {question.instructions or ''}"]
    if question.yes:
        rubric_lines.append(f"- Answer YES if: {question.yes}")
    if question.no:
        rubric_lines.append(f"- Answer NO if: {question.no}")
    rubric_lines.append("")
    rubric_lines.append(_render_state_readable(state))
    rubric_lines.append("")
    rubric_lines.append("Should the assistant reply to the new message? Answer YES or NO:")
    return sys_prompt, "\n".join(rubric_lines)


@dataclass
class LocalMLXDecisionModel(DecisionModel):
    """Agno DecisionModel subclass backed by real local MLX constrained next-token logprobs.

    Plugs directly into `agno.os.interfaces.slack.followups.reply_not_needed(...)`.
    Raw probabilities are explicitly marked uncalibrated in `raw` telemetry.
    """

    id: str = PINNED_MLX_REPO
    name: str = "LocalMLXDecisionModel"
    provider: Optional[str] = "MLX-Local"
    revision: str = PINNED_MLX_REVISION
    # Optional fault-injection hooks for testing timeout / malformed output fallback paths
    inject_delay_seconds: float = 0.0
    inject_malformed_response: bool = False
    inject_exception: Optional[str] = None
    last_telemetry: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False)

    def _build_request(
        self, state: State, questions: Dict[str, Union[BinaryQuestion, Choice, Score]]
    ) -> Dict[str, Any]:
        return {
            "model": self.id,
            "revision": self.revision,
            "state": state,
            "questions": questions,
        }

    def _evaluate_sync(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if self.inject_delay_seconds > 0:
            time.sleep(self.inject_delay_seconds)
        if self.inject_exception:
            raise self._provider_error(f"Injected failure: {self.inject_exception}")
        if self.inject_malformed_response:
            return {"answers": "MALFORMED_NOT_A_DICT"}

        state = body["state"]
        questions = body["questions"]
        answers: Dict[str, Any] = {}
        total_in = 0
        total_out = 0
        details: Dict[str, Any] = {}

        for name, q in questions.items():
            if not isinstance(q, BinaryQuestion):
                raise self._provider_error(f"LocalMLXDecisionModel only supports BinaryQuestion, got {type(q).__name__}")
            sys_prompt, user_prompt = _format_decision_prompt(state, name, q)
            scored = score_binary_labels_mlx(sys_prompt, user_prompt, yes_label="YES", no_label="NO")
            total_in += scored["input_tokens"]
            total_out += scored["output_tokens"]
            details[name] = scored
            # System One wire format expects `noul` = P(yes)
            answers[name] = {
                "noul": scored["p_yes_uncalibrated"],
                "confidence": scored["exact_label_mass"],
            }

        self.last_telemetry = details
        return {
            "model": f"{self.id}@{self.revision[:8]}",
            "answers": answers,
            "usage": {
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
            },
            "uncalibrated_logprob_details": details,
        }

    def _request(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self._evaluate_sync(body)

    async def _arequest(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if self.inject_delay_seconds > 0:
            await asyncio.sleep(self.inject_delay_seconds)
            # Clear delay for sync helper so we don't sleep twice
            orig = self.inject_delay_seconds
            self.inject_delay_seconds = 0.0
            try:
                return await asyncio.to_thread(self._evaluate_sync, body)
            finally:
                self.inject_delay_seconds = orig
        return await asyncio.to_thread(self._evaluate_sync, body)


# ---------------------------------------------------------------------------
# LocalMLXModel (agno.models.base.Model) for full Agno Agent execution
# ---------------------------------------------------------------------------

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)(?:</tool_call>|(?=<tool_call>)|$)", re.DOTALL)


def _format_tools_for_qwen(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if not tools:
        return []
    formatted: List[Dict[str, Any]] = []
    for t in tools:
        if isinstance(t, dict):
            if t.get("type") == "function" and "function" in t:
                formatted.append(t)
            elif "name" in t:
                formatted.append({"type": "function", "function": t})
    return formatted


def _agno_messages_to_hf(messages: List[Message]) -> List[Dict[str, Any]]:
    hf_msgs: List[Dict[str, Any]] = []
    for m in messages:
        role = m.role
        if role == "developer":
            role = "system"
        content = m.get_content_string() if hasattr(m, "get_content_string") else (str(m.content or ""))
        if role == "assistant" and m.tool_calls:
            structured_tcs: List[Dict[str, Any]] = []
            for tc in m.tool_calls:
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed_args = {}
                structured_tcs.append(
                    {
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": parsed_args},
                    }
                )
            hf_msgs.append({"role": "assistant", "content": content or "", "tool_calls": structured_tcs})
        elif role == "tool":
            hf_msgs.append(
                {
                    "role": "tool",
                    "name": getattr(m, "tool_name", None) or "tool",
                    "content": content,
                }
            )
        else:
            hf_msgs.append({"role": role, "content": content})
    return hf_msgs


def _parse_json_object_lenient(blob: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object emitted inside <tool_call>, handling Qwen's template {{...}} double-brace artifact."""
    s = blob.strip()
    if not s:
        return None
    candidates = [s]
    # Handle doubled braces from Qwen2.5 tokenizer chat_template
    if "{{" in s or "}}" in s:
        candidates.append(s.replace("{{", "{").replace("}}", "}"))
    for cand in candidates:
        c = cand.strip()
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = c.find("{")
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(c)):
            ch = c[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(c[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
    return None


def _parse_qwen_tool_calls(text: str, allowed_tool_names: Optional[set[str]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract Qwen <tool_call> blocks (and bare double-braced tool call objects) into Agno/OpenAI tool_calls format."""
    tool_calls: List[Dict[str, Any]] = []
    seen_spans: List[Tuple[int, int]] = []

    def _append_tc(payload: Dict[str, Any]) -> bool:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            return False
        if allowed_tool_names is not None and name not in allowed_tool_names:
            return False
        args = payload.get("arguments", {})
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, sort_keys=True) if not isinstance(args, str) else args,
                },
            }
        )
        return True

    for match in _TOOL_CALL_TAG_RE.finditer(text):
        payload = _parse_json_object_lenient(match.group(1))
        if payload and _append_tc(payload):
            seen_spans.append(match.span())

    clean_text = _TOOL_CALL_TAG_RE.sub("", text).strip()

    # Handle bare untagged JSON tool call lines Qwen2.5 occasionally emits alongside <tool_call> tags
    if clean_text and ("\"name\"" in clean_text and "\"arguments\"" in clean_text):
        remaining_lines: List[str] = []
        for line in clean_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("{") and "\"name\"" in stripped and "\"arguments\"" in stripped:
                payload = _parse_json_object_lenient(stripped)
                if payload and _append_tc(payload):
                    continue
            remaining_lines.append(line)
        clean_text = "\n".join(remaining_lines).strip()

    return clean_text, tool_calls


def generate_mlx_text(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 420,
    temperature: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run fresh local MLX generation on Apple Silicon and return text + exact token/time metrics."""
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    t0 = time.perf_counter()
    model, tokenizer, _ = get_mlx_model_and_tokenizer()

    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if tools:
        kwargs["tools"] = tools
    try:
        prompt_text = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("tools", None)
        prompt_text = tokenizer.apply_chat_template(messages, **kwargs)

    input_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    sampler = make_sampler(temp=float(temperature))

    with _MODEL_LOCK:
        mx.random.seed(int(seed))
        output_text = generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )

    output_ids = tokenizer.encode(output_text, add_special_tokens=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": output_text,
        "prompt_text": prompt_text,
        "input_tokens": len(input_ids),
        "output_tokens": len(output_ids),
        "total_tokens": len(input_ids) + len(output_ids),
        "latency_ms": elapsed_ms,
    }


@dataclass
class LocalMLXModel(Model):
    """Agno Model subclass backed by real local MLX inference on Apple Silicon."""

    id: str = PINNED_MLX_REPO
    name: str = "LocalMLXModel"
    provider: str = "MLX-Local"
    max_tokens: int = 420
    temperature: float = 0.0
    seed: int = 42
    last_prompt_messages: List[Dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    last_raw_output: str = field(default="", init=False, repr=False)

    def invoke(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        run_response: Optional[Any] = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        hf_msgs = _agno_messages_to_hf(messages)
        hf_tools = _format_tools_for_qwen(tools)
        self.last_prompt_messages = hf_msgs
        gen = generate_mlx_text(
            messages=hf_msgs,
            tools=hf_tools or None,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            seed=self.seed,
        )
        self.last_raw_output = gen["text"]
        allowed_names = {
            str(t["function"]["name"]) for t in hf_tools if isinstance(t, dict) and "function" in t and "name" in t["function"]
        } or None
        return self._parse_provider_response(gen, allowed_tool_names=allowed_names)

    async def ainvoke(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        run_response: Optional[Any] = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        return await asyncio.to_thread(
            self.invoke,
            messages,
            assistant_message,
            response_format,
            tools,
            tool_choice,
            run_response,
            compress_tool_results,
        )

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        raise NotImplementedError("Streaming is intentionally out of scope for Agno Reliability Lab.")

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        raise NotImplementedError("Streaming is intentionally out of scope for Agno Reliability Lab.")
        yield  # pragma: no cover

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        raw_text = response["text"]
        allowed_names = kwargs.get("allowed_tool_names")
        clean_text, tool_calls = _parse_qwen_tool_calls(raw_text, allowed_tool_names=allowed_names)
        metrics = MessageMetrics(
            input_tokens=response["input_tokens"],
            output_tokens=response["output_tokens"],
            total_tokens=response["total_tokens"],
            duration=response["latency_ms"] / 1000.0,
        )
        return ModelResponse(
            role="assistant",
            content=clean_text if clean_text else ("" if tool_calls else raw_text),
            tool_calls=tool_calls or None,
            response_usage=metrics,
            provider_data={
                "model_repo": PINNED_MLX_REPO,
                "model_revision": PINNED_MLX_REVISION,
                "latency_ms": response["latency_ms"],
            },
        )

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        raise NotImplementedError("Streaming deltas are out of scope.")
