"""Deterministic Agno regression mode: re-executes Agno Agent orchestration against recorded doubles.

Validates EVERY boundary strictly:
- Ordered canonical model requests (roles, content, tool declarations, tool call & result ID associations)
- Ordered tool calls (tool name, canonical arguments, parent/sequence alignment)
- Bidirectional terminal status (COMPLETED vs ERROR) and terminal content
- Stops consuming subsequent model or tool frames IMMEDIATELY at the first mismatch,
  even when Agno catches tool-layer exceptions internally.
- Never falls back to live tools, live models, sockets, or DB persistence.
- Clearly separates expected_final_content, recorded_override_final_content, and actual_final_content
  (leaving actual_final_content=None and final_answer_identical=None when halted early).
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Literal, Optional, Type, Union

from agno.agent import Agent
from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.tools.function import Function
from pydantic import BaseModel, ConfigDict

from backend.flight_recorder.schema import (
    FlightFixture,
    IdNormalizer,
    RecordedMessage,
    RecordedModelFrame,
    load_fixture,
    redact_value,
)


class RegressionMismatchError(RuntimeError):
    """Raised immediately when live Agno orchestration diverges from the recorded fixture."""

    def __init__(self, mismatch: "RegressionMismatch") -> None:
        self.mismatch = mismatch
        super().__init__(mismatch.message)


class RegressionMismatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "request_message_mismatch",
        "tool_declaration_mismatch",
        "unexpected_tool_call",
        "reordered_tool_call",
        "argument_mismatch",
        "extra_tool_call",
        "missing_tool_call",
        "extra_model_call",
        "missing_model_call",
        "final_content_mismatch",
        "terminal_status_mismatch",
        "runtime_error",
    ]
    step_index: int
    field_path: Optional[str] = None
    expected: Dict[str, Any]
    actual: Dict[str, Any]
    message: str


class RegressionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["deterministic_regression"] = "deterministic_regression"
    execution_mode: Literal["sync", "async"]
    passed: bool
    first_mismatch: Optional[RegressionMismatch] = None
    halted_before_final_answer: bool = False
    model_calls_verified: int = 0
    tool_calls_verified: int = 0
    expected_model_calls: int = 0
    expected_tool_calls: int = 0
    # Strict separation of expected, actual observed, and unhalted recorded override preview
    expected_final_content: str = ""
    actual_final_content: Optional[str] = None
    recorded_override_final_content: Optional[str] = None
    final_answer_identical: Optional[bool] = None
    override_final_content_matches_expected: Optional[bool] = None
    expected_terminal_status: Literal["COMPLETED", "ERROR"] = "COMPLETED"
    actual_terminal_status: Literal["COMPLETED", "ERROR", "HALTED"] = "COMPLETED"
    live_tools_executed: int = 0
    trace: List[Dict[str, Any]] = []


def _canonical_args_dict(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return {str(k): raw_args[k] for k in sorted(raw_args.keys(), key=str)}
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return {str(k): parsed[k] for k in sorted(parsed.keys(), key=str)}
            return {"_raw": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw_args}
    return {"_raw": str(raw_args)}


def _canonicalize_incoming_messages(
    messages: List[Message],
    normalizer: IdNormalizer,
) -> List[RecordedMessage]:
    """Canonicalize incoming Agno messages using the exact same rules as recording (normalizing only runtime tool IDs)."""
    result: List[RecordedMessage] = []
    for msg in messages:
        role = str(getattr(msg, "role", "unknown"))
        content_str = msg.get_content_string() if hasattr(msg, "get_content_string") else str(msg.content or "")
        sanitized_content, _, _ = redact_value(content_str)
        raw_tc_id = getattr(msg, "tool_call_id", None)
        norm_tc_id = normalizer.normalize("tc", raw_tc_id) if raw_tc_id else None
        msg_tcs: List[Dict[str, Any]] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = tc.get("function", {})
            tc_id = normalizer.normalize("tc", tc.get("id"))
            clean_args, _, _ = redact_value(_canonical_args_dict(fn.get("arguments", {})))
            msg_tcs.append(
                {
                    "tool_call_id": tc_id,
                    "tool_name": str(fn.get("name", "")),
                    "arguments": clean_args,
                }
            )
        result.append(
            RecordedMessage(
                role=role,
                content=str(sanitized_content),
                tool_call_id=norm_tc_id,
                tool_name=getattr(msg, "tool_name", None),
                tool_calls=msg_tcs,
            )
        )
    return result


def _canonicalize_available_tools(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    avail: List[str] = []
    for t in tools or []:
        if isinstance(t, dict):
            fn = t.get("function") if t.get("type") == "function" else t
            if isinstance(fn, dict) and fn.get("name"):
                avail.append(str(fn["name"]))
    return avail


class _StrictVerificationLedger:
    def __init__(self, fixture: FlightFixture) -> None:
        self.fixture = fixture
        self.model_cursor = 0
        self.tool_cursor = 0
        self.first_mismatch: Optional[RegressionMismatch] = None
        self.halted = False
        self.trace: List[Dict[str, Any]] = []
        self._id_normalizer = IdNormalizer()
        self.requests = {
            req.tool_call_id: req for frame in fixture.model_calls for req in frame.response_tool_calls
        }

    def _abort_if_halted(self) -> None:
        if self.halted and self.first_mismatch is not None:
            raise RegressionMismatchError(self.first_mismatch)

    def fail(self, mismatch: RegressionMismatch) -> None:
        if self.first_mismatch is None:
            self.first_mismatch = mismatch
        self.halted = True
        raise RegressionMismatchError(mismatch)

    def verify_and_next_model_frame(
        self,
        incoming_messages: List[Message],
        incoming_tools: Optional[List[Dict[str, Any]]],
        override_frames: Optional[List[RecordedModelFrame]] = None,
    ) -> RecordedModelFrame:
        # Never consume subsequent model frames once a prior mismatch occurred
        self._abort_if_halted()

        if self.model_cursor >= len(self.fixture.model_calls):
            self.fail(
                RegressionMismatch(
                    kind="extra_model_call",
                    step_index=self.model_cursor,
                    field_path=f"model_calls[{self.model_cursor}]",
                    expected={"model_call_count": len(self.fixture.model_calls)},
                    actual={"attempted_model_step": self.model_cursor},
                    message=f"Extra model invocation at step {self.model_cursor}; fixture recorded {len(self.fixture.model_calls)}.",
                )
            )

        # Check if any tool calls expected from the PREVIOUS model frame were skipped before this model call started
        if self.model_cursor > 0:
            prev_mc_id = self.fixture.model_calls[self.model_cursor - 1].model_call_id
            if (
                self.tool_cursor < len(self.fixture.tool_calls)
                and self.fixture.tool_calls[self.tool_cursor].parent_model_call_id == prev_mc_id
            ):
                missing_tf = self.fixture.tool_calls[self.tool_cursor]
                self.fail(
                    RegressionMismatch(
                        kind="missing_tool_call",
                        step_index=self.tool_cursor,
                        field_path=f"tool_calls[{self.tool_cursor}]",
                        expected={"tool_name": missing_tf.tool_name, "arguments": missing_tf.arguments},
                        actual={"executed_tool_calls": self.tool_cursor},
                        message=(
                            f"Model step {self.model_cursor} started before expected tool call "
                            f"'{missing_tf.tool_name}' (step {self.tool_cursor}) from '{prev_mc_id}' was executed."
                        ),
                    )
                )

        expected_frame = self.fixture.model_calls[self.model_cursor]

        # 1. Validate tool declarations strictly (sorted comparison catches missing/extra tool bindings)
        actual_tools = _canonicalize_available_tools(incoming_tools)
        if sorted(actual_tools) != sorted(expected_frame.available_tools):
            self.fail(
                RegressionMismatch(
                    kind="tool_declaration_mismatch",
                    step_index=self.model_cursor,
                    field_path=f"model_calls[{self.model_cursor}].available_tools",
                    expected={"available_tools": sorted(expected_frame.available_tools)},
                    actual={"available_tools": sorted(actual_tools)},
                    message=(
                        f"Model step {self.model_cursor} declared tools diverged: "
                        f"expected {sorted(expected_frame.available_tools)}, got {sorted(actual_tools)}."
                    ),
                )
            )

        # 2. Validate ordered canonical request messages (roles, content, tool_call_id & tool_calls associations)
        actual_msgs = _canonicalize_incoming_messages(incoming_messages, self._id_normalizer)
        expected_msgs = expected_frame.request_messages

        if len(actual_msgs) != len(expected_msgs):
            self.fail(
                RegressionMismatch(
                    kind="request_message_mismatch",
                    step_index=self.model_cursor,
                    field_path=f"model_calls[{self.model_cursor}].request_messages",
                    expected={
                        "message_count": len(expected_msgs),
                        "roles": [m.role for m in expected_msgs],
                    },
                    actual={
                        "message_count": len(actual_msgs),
                        "roles": [m.role for m in actual_msgs],
                    },
                    message=(
                        f"Model step {self.model_cursor} message count mismatch: "
                        f"expected {len(expected_msgs)}, got {len(actual_msgs)}."
                    ),
                )
            )

        for msg_idx, (exp_m, act_m) in enumerate(zip(expected_msgs, actual_msgs)):
            if exp_m.model_dump() != act_m.model_dump():
                changed_fields = [
                    k for k in exp_m.model_dump().keys() if exp_m.model_dump()[k] != act_m.model_dump()[k]
                ]
                self.fail(
                    RegressionMismatch(
                        kind="request_message_mismatch",
                        step_index=self.model_cursor,
                        field_path=f"model_calls[{self.model_cursor}].request_messages[{msg_idx}].{changed_fields[0] if changed_fields else 'message'}",
                        expected={
                            "message_index": msg_idx,
                            "role": exp_m.role,
                            "tool_name": exp_m.tool_name,
                            "tool_call_id": exp_m.tool_call_id,
                            "content": exp_m.content[:300],
                            "tool_calls": exp_m.tool_calls,
                        },
                        actual={
                            "message_index": msg_idx,
                            "role": act_m.role,
                            "tool_name": act_m.tool_name,
                            "tool_call_id": act_m.tool_call_id,
                            "content": act_m.content[:300],
                            "tool_calls": act_m.tool_calls,
                        },
                        message=(
                            f"Model step {self.model_cursor} request message [{msg_idx}] ({act_m.role}) diverged "
                            f"in field(s) {changed_fields}."
                        ),
                    )
                )

        if override_frames is not None and self.model_cursor >= len(override_frames):
            self.fail(RegressionMismatch(
                kind="missing_model_call",
                step_index=self.model_cursor,
                field_path=f"model_calls[{self.model_cursor}]",
                expected={"model_calls": len(self.fixture.model_calls)},
                actual={"model_calls": len(override_frames)},
                message=f"Candidate recording has no response at model step {self.model_cursor}.",
            ))
        served_frame = expected_frame if override_frames is None else override_frames[self.model_cursor]
        # Register expected tool call IDs in normalizer so tool responses map deterministically
        for tc in served_frame.response_tool_calls:
            self._id_normalizer.normalize("tc", tc.tool_call_id)

        self.trace.append(
            {
                "kind": "model_call",
                "step_index": self.model_cursor,
                "model_call_id": expected_frame.model_call_id,
                "request_messages_verified": len(actual_msgs),
                "requested_tools": [tc.tool_name for tc in served_frame.response_tool_calls],
            }
        )
        self.model_cursor += 1
        return served_frame

    def verify_and_serve_tool(self, tool_name: str, arguments: Dict[str, Any], *, portable: bool = False) -> str:
        # Stop consuming subsequent tool calls immediately once halted
        self._abort_if_halted()

        norm_args = {str(k): arguments[k] for k in sorted(arguments.keys(), key=str)}
        if self.tool_cursor >= len(self.fixture.tool_calls):
            self.fail(
                RegressionMismatch(
                    kind="extra_tool_call",
                    step_index=self.tool_cursor,
                    field_path=f"tool_calls[{self.tool_cursor}]",
                    expected={"tool_call_count": len(self.fixture.tool_calls)},
                    actual={"tool_name": tool_name, "arguments": norm_args},
                    message=f"Extra tool call '{tool_name}' at tool step {self.tool_cursor}; fixture recorded {len(self.fixture.tool_calls)} tool calls.",
                )
            )

        expected = self.fixture.tool_calls[self.tool_cursor]
        # Verify parent model call alignment: expected tool must belong to the most recently verified model frame
        current_model_id = self.fixture.model_calls[self.model_cursor - 1].model_call_id if self.model_cursor > 0 else None
        if current_model_id is not None and expected.parent_model_call_id != current_model_id:
            self.fail(
                RegressionMismatch(
                    kind="reordered_tool_call",
                    step_index=self.tool_cursor,
                    field_path=f"tool_calls[{self.tool_cursor}].parent_model_call_id",
                    expected={"parent_model_call_id": expected.parent_model_call_id, "tool_name": expected.tool_name},
                    actual={"parent_model_call_id": current_model_id, "tool_name": tool_name},
                    message=(
                        f"Tool step {self.tool_cursor} ('{tool_name}') fired under model frame '{current_model_id}', "
                        f"expected parent '{expected.parent_model_call_id}'."
                    ),
                )
            )

        if expected.tool_name != tool_name:
            remaining_names = [tf.tool_name for tf in self.fixture.tool_calls[self.tool_cursor + 1 :]]
            kind: Literal["reordered_tool_call", "unexpected_tool_call"] = (
                "reordered_tool_call" if tool_name in remaining_names else "unexpected_tool_call"
            )
            self.fail(
                RegressionMismatch(
                    kind=kind,
                    step_index=self.tool_cursor,
                    field_path=f"tool_calls[{self.tool_cursor}].tool_name",
                    expected={"tool_name": expected.tool_name, "arguments": expected.arguments},
                    actual={"tool_name": tool_name, "arguments": norm_args},
                    message=(
                        f"Tool step {self.tool_cursor}: expected '{expected.tool_name}', got '{tool_name}' ({kind})."
                    ),
                )
            )

        # The model omits Python defaults. The capture stores the bound invocation separately.
        # Require the original supplied keys before restoring only those omitted defaults.
        supplied = self.requests[expected.tool_call_id].arguments
        if portable and supplied.keys() == norm_args.keys():
            norm_args = {**expected.arguments, **norm_args}
        reference = supplied if portable and supplied.keys() != arguments.keys() else expected.arguments
        if json.dumps(reference, sort_keys=True) != json.dumps(norm_args, sort_keys=True):
            diff_keys = sorted(
                k for k in reference.keys() | norm_args.keys()
                if k not in reference or k not in norm_args
                or json.dumps(reference[k], sort_keys=True) != json.dumps(norm_args[k], sort_keys=True)
            )
            self.fail(
                RegressionMismatch(
                    kind="argument_mismatch",
                    step_index=self.tool_cursor,
                    field_path=f"tool_calls[{self.tool_cursor}].arguments.{diff_keys[0]}" if diff_keys else f"tool_calls[{self.tool_cursor}].arguments",
                    expected={"tool_name": expected.tool_name, "arguments": reference},
                    actual={"tool_name": tool_name, "arguments": norm_args},
                    message=(
                        f"Tool step {self.tool_cursor} ('{tool_name}') argument divergence in {diff_keys}: "
                        f"expected {reference}, got {norm_args}."
                    ),
                )
            )

        self.trace.append(
            {
                "kind": "tool_call",
                "step_index": self.tool_cursor,
                "tool_call_id": expected.tool_call_id,
                "parent_model_call_id": expected.parent_model_call_id,
                "tool_name": tool_name,
                "arguments": norm_args,
                "status": expected.status,
            }
        )
        self.tool_cursor += 1
        if expected.status == "error":
            err_msg = expected.error or "Recorded tool error"
            # Recorder stores "{TypeName}: {message}"; strip duplicate prefix so Agno formats identical tool error text
            if ": " in err_msg:
                prefix, rest = err_msg.split(": ", 1)
                if prefix.isidentifier() and prefix.endswith("Error"):
                    err_msg = rest
            raise RuntimeError(err_msg)
        return expected.result or ""


@dataclass
class _RecordedModelDouble(Model):
    """Deterministic Agno Model double that validates every incoming request before serving recorded frames."""

    ledger: _StrictVerificationLedger = field(default=None, repr=False)  # type: ignore[assignment]
    override_frames: Optional[List[RecordedModelFrame]] = field(default=None, repr=False)

    def _serve(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]],
    ) -> ModelResponse:
        frame = self.ledger.verify_and_next_model_frame(
            incoming_messages=messages,
            incoming_tools=tools,
            override_frames=self.override_frames,
        )
        if frame.error:
            raise RuntimeError(frame.error)
        tcs = [
            {
                "id": tc.tool_call_id,
                "type": "function",
                "function": {
                    "name": tc.tool_name,
                    "arguments": json.dumps(tc.arguments, sort_keys=True),
                },
            }
            for tc in frame.response_tool_calls
        ]
        return ModelResponse(
            role="assistant",
            content=frame.response_content,
            tool_calls=tcs or None,
            response_usage=MessageMetrics(
                input_tokens=frame.input_tokens,
                output_tokens=frame.output_tokens,
                total_tokens=frame.input_tokens + frame.output_tokens,
            ),
        )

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
        return self._serve(messages=messages, tools=tools)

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
        return self._serve(messages=messages, tools=tools)

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        raise NotImplementedError("Streaming is out of scope.")

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        raise NotImplementedError("Streaming is out of scope.")
        yield  # pragma: no cover

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        raise NotImplementedError("Streaming is out of scope.")


def _make_verifying_tool_double(
    template_fn: Callable[..., Any],
    ledger: _StrictVerificationLedger,
) -> Callable[..., Any]:
    """Build a signature-preserving tool double that NEVER invokes the original live tool."""
    sig = inspect.signature(template_fn)
    tool_name = template_fn.__name__

    def tool_double(*args: Any, **kwargs: Any) -> str:
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return ledger.verify_and_serve_tool(tool_name, dict(bound.arguments))

    tool_double.__name__ = tool_name
    tool_double.__doc__ = template_fn.__doc__ or f"Deterministic recorded double for {tool_name}."
    tool_double.__signature__ = sig  # type: ignore[attr-defined]
    tool_double.__annotations__ = dict(getattr(template_fn, "__annotations__", {}))
    return tool_double


def mutate_frames_v3_to_v2(fixture: FlightFixture) -> List[RecordedModelFrame]:
    """Produce a controlled regression mutation: switches first v3 tool lookup arg to v2 while keeping recorded final answer identical."""
    mutated: List[RecordedModelFrame] = []
    mutated_once = False
    for mf in fixture.model_calls:
        mf_copy = mf.model_copy(deep=True)
        for tc in mf_copy.response_tool_calls:
            if not mutated_once and tc.arguments.get("api_version") == "v3":
                tc.arguments["api_version"] = "v2"
                mutated_once = True
        mutated.append(mf_copy)
    return mutated


def _finalize_report(
    *,
    fixture: FlightFixture,
    ledger: _StrictVerificationLedger,
    execution_mode: Literal["sync", "async"],
    actual_content: Optional[str],
    actual_error: Optional[Exception],
    override_model_frames: Optional[List[RecordedModelFrame]],
) -> RegressionReport:
    expected_content = fixture.terminal.content
    expected_status: Literal["COMPLETED", "ERROR"] = fixture.terminal.status
    override_final = override_model_frames[-1].response_content if override_model_frames else None
    override_matches = (override_final == expected_content) if override_final is not None else None

    if ledger.first_mismatch is not None:
        return RegressionReport(
            execution_mode=execution_mode,
            passed=False,
            first_mismatch=ledger.first_mismatch,
            halted_before_final_answer=True,
            model_calls_verified=ledger.model_cursor,
            tool_calls_verified=ledger.tool_cursor,
            expected_model_calls=len(fixture.model_calls),
            expected_tool_calls=len(fixture.tool_calls),
            expected_final_content=expected_content,
            actual_final_content=None,
            recorded_override_final_content=override_final,
            final_answer_identical=None,
            override_final_content_matches_expected=override_matches,
            expected_terminal_status=expected_status,
            actual_terminal_status="HALTED",
            live_tools_executed=0,
            trace=ledger.trace,
        )

    actual_status: Literal["COMPLETED", "ERROR"] = "ERROR" if actual_error is not None else "COMPLETED"
    final_identical = (actual_content == expected_content) if actual_content is not None else False

    # Bidirectional terminal status verification
    if actual_status != expected_status:
        mismatch = RegressionMismatch(
            kind="terminal_status_mismatch",
            step_index=ledger.model_cursor,
            field_path="terminal.status",
            expected={"status": expected_status, "error": fixture.terminal.error},
            actual={
                "status": actual_status,
                "error": f"{type(actual_error).__name__}: {actual_error}" if actual_error else None,
            },
            message=f"Terminal status mismatch: expected {expected_status}, actual run ended with {actual_status}.",
        )
        return RegressionReport(
            execution_mode=execution_mode,
            passed=False,
            first_mismatch=mismatch,
            halted_before_final_answer=False,
            model_calls_verified=ledger.model_cursor,
            tool_calls_verified=ledger.tool_cursor,
            expected_model_calls=len(fixture.model_calls),
            expected_tool_calls=len(fixture.tool_calls),
            expected_final_content=expected_content,
            actual_final_content=actual_content,
            recorded_override_final_content=override_final,
            final_answer_identical=final_identical,
            override_final_content_matches_expected=override_matches,
            expected_terminal_status=expected_status,
            actual_terminal_status=actual_status,
            live_tools_executed=0,
            trace=ledger.trace,
        )

    if ledger.tool_cursor < len(fixture.tool_calls):
        expected_tf = fixture.tool_calls[ledger.tool_cursor]
        mismatch = RegressionMismatch(
            kind="missing_tool_call",
            step_index=ledger.tool_cursor,
            field_path=f"tool_calls[{ledger.tool_cursor}]",
            expected={"tool_name": expected_tf.tool_name, "arguments": expected_tf.arguments},
            actual={"executed_tool_calls": ledger.tool_cursor},
            message=f"Run ended early: expected tool call '{expected_tf.tool_name}' at step {ledger.tool_cursor} was never invoked.",
        )
        return RegressionReport(
            execution_mode=execution_mode,
            passed=False,
            first_mismatch=mismatch,
            halted_before_final_answer=False,
            model_calls_verified=ledger.model_cursor,
            tool_calls_verified=ledger.tool_cursor,
            expected_model_calls=len(fixture.model_calls),
            expected_tool_calls=len(fixture.tool_calls),
            expected_final_content=expected_content,
            actual_final_content=actual_content,
            recorded_override_final_content=override_final,
            final_answer_identical=final_identical,
            override_final_content_matches_expected=override_matches,
            expected_terminal_status=expected_status,
            actual_terminal_status=actual_status,
            live_tools_executed=0,
            trace=ledger.trace,
        )

    if ledger.model_cursor < len(fixture.model_calls):
        mismatch = RegressionMismatch(
            kind="missing_model_call",
            step_index=ledger.model_cursor,
            field_path=f"model_calls[{ledger.model_cursor}]",
            expected={"model_calls": len(fixture.model_calls)},
            actual={"executed_model_calls": ledger.model_cursor},
            message=f"Run ended early: expected {len(fixture.model_calls)} model calls, executed {ledger.model_cursor}.",
        )
        return RegressionReport(
            execution_mode=execution_mode,
            passed=False,
            first_mismatch=mismatch,
            halted_before_final_answer=False,
            model_calls_verified=ledger.model_cursor,
            tool_calls_verified=ledger.tool_cursor,
            expected_model_calls=len(fixture.model_calls),
            expected_tool_calls=len(fixture.tool_calls),
            expected_final_content=expected_content,
            actual_final_content=actual_content,
            recorded_override_final_content=override_final,
            final_answer_identical=final_identical,
            override_final_content_matches_expected=override_matches,
            expected_terminal_status=expected_status,
            actual_terminal_status=actual_status,
            live_tools_executed=0,
            trace=ledger.trace,
        )

    mismatch = None
    if expected_status == "COMPLETED" and not final_identical:
        mismatch = RegressionMismatch(
            kind="final_content_mismatch",
            step_index=ledger.model_cursor,
            field_path="terminal.content",
            expected={"content": expected_content[:300]},
            actual={"content": (actual_content or "")[:300]},
            message="Final agent response content diverged from recorded fixture.",
        )
    elif override_model_frames is not None and len(override_model_frames) > ledger.model_cursor:
        mismatch = RegressionMismatch(
            kind="extra_model_call",
            step_index=ledger.model_cursor,
            field_path=f"model_calls[{ledger.model_cursor}]",
            expected={"model_calls": len(fixture.model_calls)},
            actual={"model_calls": len(override_model_frames)},
            message=f"Candidate recording includes an unused response at model step {ledger.model_cursor}.",
        )

    return RegressionReport(
        execution_mode=execution_mode,
        passed=mismatch is None,
        first_mismatch=mismatch,
        halted_before_final_answer=False,
        model_calls_verified=ledger.model_cursor,
        tool_calls_verified=ledger.tool_cursor,
        expected_model_calls=len(fixture.model_calls),
        expected_tool_calls=len(fixture.tool_calls),
        expected_final_content=expected_content,
        actual_final_content=actual_content,
        recorded_override_final_content=override_final,
        final_answer_identical=final_identical,
        override_final_content_matches_expected=override_matches,
        expected_terminal_status=expected_status,
        actual_terminal_status=actual_status,
        live_tools_executed=0,
        trace=ledger.trace,
    )


def _portable_tool(name: str, ledger: _StrictVerificationLedger) -> Function:
    """Use fixture data as arguments only. Never import or evaluate a recorded tool."""
    def serve(**kwargs: Any) -> str:
        return ledger.verify_and_serve_tool(name, kwargs, portable=True)

    return Function(name=name, entrypoint=serve, skip_entrypoint_processing=True)


def _replay_agent(
    ledger: _StrictVerificationLedger,
    tool_templates: Optional[List[Callable[..., Any]]],
    override_frames: Optional[List[RecordedModelFrame]],
) -> Agent:
    fixture = ledger.fixture
    model_double = _RecordedModelDouble(
        id=fixture.metadata.model_id,
        name="RecordedModelDouble",
        provider="FlightRecorderDouble",
        ledger=ledger,
        override_frames=override_frames,
    )
    if tool_templates is None:
        tool_doubles = [_portable_tool(name, ledger) for name in fixture.registered_tools]
    else:
        tool_doubles = [_make_verifying_tool_double(fn, ledger) for fn in tool_templates]
    return Agent(
        telemetry=False,
        id=fixture.metadata.agent_id,
        model=model_double,
        tools=tool_doubles,
        instructions=fixture.agent_instructions,
        markdown=False,
    )


def run_regression(
    source: FlightFixture | Path | str | Dict[str, Any],
    tool_templates: Optional[List[Callable[..., Any]]] = None,
    override_model_frames: Optional[List[RecordedModelFrame]] = None,
) -> RegressionReport:
    """Synchronously re-execute Agno Agent orchestration against strict recorded doubles."""
    fixture = source if isinstance(source, FlightFixture) else load_fixture(source)
    ledger = _StrictVerificationLedger(fixture)
    agent = _replay_agent(ledger, tool_templates, override_model_frames)
    actual_content: Optional[str] = None
    actual_error: Optional[Exception] = None
    try:
        out = agent.run(fixture.input_prompt, stream=False)
        if not ledger.halted:
            actual_content = str(out.content or "")
    except RegressionMismatchError:
        actual_content = None
    except Exception as exc:
        actual_error = exc

    return _finalize_report(
        fixture=fixture,
        ledger=ledger,
        execution_mode="sync",
        actual_content=actual_content,
        actual_error=actual_error,
        override_model_frames=override_model_frames,
    )


async def arun_regression(
    source: FlightFixture | Path | str | Dict[str, Any],
    tool_templates: Optional[List[Callable[..., Any]]] = None,
    override_model_frames: Optional[List[RecordedModelFrame]] = None,
) -> RegressionReport:
    """Asynchronously re-execute Agno Agent orchestration against strict recorded doubles."""
    fixture = source if isinstance(source, FlightFixture) else load_fixture(source)
    ledger = _StrictVerificationLedger(fixture)
    agent = _replay_agent(ledger, tool_templates, override_model_frames)
    actual_content: Optional[str] = None
    actual_error: Optional[Exception] = None
    try:
        out = await agent.arun(fixture.input_prompt, stream=False)
        if not ledger.halted:
            actual_content = str(out.content or "")
    except RegressionMismatchError:
        actual_content = None
    except Exception as exc:
        actual_error = exc

    return _finalize_report(
        fixture=fixture,
        ledger=ledger,
        execution_mode="async",
        actual_content=actual_content,
        actual_error=actual_error,
        override_model_frames=override_model_frames,
    )


def export_pytest_case(fixture_filename: Path | str = "webhook_v3.replay.json") -> str:
    """Generate an offline test that resolves its recording relative to the test file."""
    sibling_name = Path(fixture_filename).name
    if not sibling_name or sibling_name == ".." or "\\" in sibling_name:
        raise ValueError("Expected a sibling recording filename")
    return f'''"""Run with pytest --disable-socket --allow-unix-socket after installing the recorder."""
import asyncio
from pathlib import Path

from backend.flight_recorder import arun_regression, load_fixture, playback_fixture, run_regression

FIXTURE_PATH = Path(__file__).resolve().parent / {json.dumps(sibling_name)}


def replay(fixture, frames=None):
    if fixture.metadata.execution_mode == "async":
        return asyncio.run(arun_regression(fixture, override_model_frames=frames))
    return run_regression(fixture, override_model_frames=frames)


def test_passive_playback():
    fixture = load_fixture(FIXTURE_PATH)
    result = playback_fixture(fixture)
    assert result.terminal_status == fixture.terminal.status
    assert result.terminal_content == fixture.terminal.content
    assert result.model_call_count == len(fixture.model_calls)
    assert result.tool_call_count == len(fixture.tool_calls)


def test_replay_without_live_tools():
    fixture = load_fixture(FIXTURE_PATH)
    assert fixture.terminal.status == "COMPLETED", "Capture a completed run for regression"
    report = replay(fixture)
    assert report.passed, report.first_mismatch
    assert report.live_tools_executed == 0
    assert report.tool_calls_verified == len(fixture.tool_calls)
    assert report.model_calls_verified == len(fixture.model_calls)
    assert report.actual_final_content == fixture.terminal.content


def test_detects_drift():
    fixture = load_fixture(FIXTURE_PATH)
    frames = [frame.model_copy(deep=True) for frame in fixture.model_calls]
    if fixture.tool_calls:
        first = fixture.tool_calls[0]
        request = next(req for frame in frames for req in frame.response_tool_calls
                       if req.tool_call_id == first.tool_call_id)
        key = next(iter(request.arguments), "unexpected_argument")
        original = request.arguments.get(key)
        request.arguments[key] = "v2" if original == "v3" else "changed-" + str(original)
        expected = "argument_mismatch"
    else:
        frames[-1].response_content += " changed"
        expected = "final_content_mismatch"
    report = replay(fixture, frames)
    assert not report.passed and report.first_mismatch.kind == expected, report
    assert report.live_tools_executed == 0
    if fixture.tool_calls:
        assert report.halted_before_final_answer
        assert report.actual_final_content is None
'''
