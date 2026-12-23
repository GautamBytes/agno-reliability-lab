"""Model and tool boundary recorder for a single non-streaming Agno Agent (sync and async)."""

from __future__ import annotations

import functools
import inspect
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Tuple, Type, Union

import agno
from agno.agent import Agent
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.run.agent import RunOutput
from agno.run.base import RunStatus
from pydantic import BaseModel

from backend.config import MAX_FIELD_CHARS, MAX_FIXTURE_BYTES
from backend.flight_recorder.schema import (
    FIXTURE_SCHEMA_VERSION,
    FixtureMetadata,
    FlightFixture,
    IdNormalizer,
    RecordedMessage,
    RecordedModelFrame,
    RecordedToolCallRequest,
    RecordedToolFrame,
    TerminalState,
    redact_value,
    serialize_fixture,
)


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


class _CaptureState:
    def __init__(self, max_field_chars: int = MAX_FIELD_CHARS) -> None:
        self.normalizer = IdNormalizer()
        self.max_field_chars = max_field_chars
        self.model_frames: List[RecordedModelFrame] = []
        self.tool_frames: List[RecordedToolFrame] = []
        self.pending_tool_queue: List[Tuple[str, str, str, Dict[str, Any]]] = []
        self.redactions_applied = 0
        self.any_truncated = False

    def sanitize(self, value: Any) -> Any:
        cleaned, redactions, truncated = redact_value(value, max_chars=self.max_field_chars)
        self.redactions_applied += redactions
        self.any_truncated = self.any_truncated or truncated
        return cleaned

    def record_model_invocation(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]],
        response: Optional[ModelResponse],
        latency_ms: float,
        error: Optional[str] = None,
    ) -> None:
        step_idx = len(self.model_frames)
        mc_id = self.normalizer.normalize("mc", f"model_step_{step_idx}")

        rec_messages: List[RecordedMessage] = []
        for msg in messages:
            role = str(getattr(msg, "role", "unknown"))
            content_str = msg.get_content_string() if hasattr(msg, "get_content_string") else str(msg.content or "")
            raw_tc_id = getattr(msg, "tool_call_id", None)
            norm_tc_id = self.normalizer.normalize("tc", raw_tc_id) if raw_tc_id else None
            msg_tcs: List[Dict[str, Any]] = []
            for tc in getattr(msg, "tool_calls", None) or []:
                fn = tc.get("function", {})
                tc_id = self.normalizer.normalize("tc", tc.get("id"))
                msg_tcs.append(
                    {
                        "tool_call_id": tc_id,
                        "tool_name": str(fn.get("name", "")),
                        "arguments": self.sanitize(_canonical_args_dict(fn.get("arguments", {}))),
                    }
                )
            rec_messages.append(
                RecordedMessage(
                    role=role,
                    content=str(self.sanitize(content_str)),
                    tool_call_id=norm_tc_id,
                    tool_name=getattr(msg, "tool_name", None),
                    tool_calls=msg_tcs,
                )
            )

        avail_tools: List[str] = []
        for t in tools or []:
            if isinstance(t, dict):
                fn = t.get("function") if t.get("type") == "function" else t
                if isinstance(fn, dict) and fn.get("name"):
                    avail_tools.append(str(fn["name"]))

        resp_content = ""
        resp_tcs: List[RecordedToolCallRequest] = []
        in_toks = 0
        out_toks = 0

        if response is not None:
            resp_content = str(self.sanitize(response.content or ""))
            if response.response_usage is not None:
                in_toks = int(getattr(response.response_usage, "input_tokens", 0) or 0)
                out_toks = int(getattr(response.response_usage, "output_tokens", 0) or 0)
            else:
                in_toks = int(getattr(response, "input_tokens", 0) or 0)
                out_toks = int(getattr(response, "output_tokens", 0) or 0)

            for idx, tc in enumerate(response.tool_calls or []):
                fn = tc.get("function", {})
                raw_id = tc.get("id") or f"generated_{step_idx}_{idx}"
                tc["id"] = raw_id
                norm_id = self.normalizer.normalize("tc", raw_id)
                t_name = str(fn.get("name", ""))
                args_dict = self.sanitize(_canonical_args_dict(fn.get("arguments", {})))
                resp_tcs.append(
                    RecordedToolCallRequest(
                        tool_call_id=norm_id,
                        tool_name=t_name,
                        arguments=args_dict,
                    )
                )
                self.pending_tool_queue.append((norm_id, mc_id, t_name, args_dict))

        self.model_frames.append(
            RecordedModelFrame(
                step_index=step_idx,
                model_call_id=mc_id,
                request_messages=rec_messages,
                available_tools=avail_tools,
                response_content=resp_content,
                response_tool_calls=resp_tcs,
                input_tokens=in_toks,
                output_tokens=out_toks,
                latency_ms=round(latency_ms, 3),
                error=str(self.sanitize(error)) if error else None,
            )
        )

    def _claim_tool_call_ids(self, tool_name: str, sanitized_args: Dict[str, Any]) -> Tuple[str, str]:
        for idx, (tc_id, mc_id, q_name, q_args) in enumerate(self.pending_tool_queue):
            if q_name == tool_name and q_args == sanitized_args:
                self.pending_tool_queue.pop(idx)
                return tc_id, mc_id
        for idx, (tc_id, mc_id, q_name, _) in enumerate(self.pending_tool_queue):
            if q_name == tool_name:
                self.pending_tool_queue.pop(idx)
                return tc_id, mc_id
        fallback_mc = self.model_frames[-1].model_call_id if self.model_frames else self.normalizer.normalize("mc", "orphan")
        fallback_tc = self.normalizer.normalize("tc", f"orphan_{len(self.tool_frames)}")
        return fallback_tc, fallback_mc

    def record_tool_execution(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Optional[str],
        error: Optional[str],
        latency_ms: float,
    ) -> None:
        sanitized_args = self.sanitize(_canonical_args_dict(arguments))
        tc_id, mc_id = self._claim_tool_call_ids(tool_name, sanitized_args)
        self.tool_frames.append(
            RecordedToolFrame(
                step_index=len(self.tool_frames),
                tool_call_id=tc_id,
                parent_model_call_id=mc_id,
                tool_name=tool_name,
                arguments=sanitized_args,
                status="error" if error is not None else "ok",
                result=str(self.sanitize(result)) if result is not None else None,
                error=str(self.sanitize(error)) if error is not None else None,
                latency_ms=round(latency_ms, 3),
            )
        )


@dataclass
class _RecordingModelProxy(Model):
    """Wraps a real Agno Model to capture exact canonical model-boundary frames."""

    inner: Model = field(default=None)  # type: ignore[assignment]
    capture: _CaptureState = field(default=None, repr=False)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.inner is not None:
            self.id = self.inner.id
            self.name = self.inner.name
            self.provider = self.inner.provider
        super().__post_init__()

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
        t0 = time.perf_counter()
        try:
            resp = self.inner.invoke(
                messages=messages,
                assistant_message=assistant_message,
                response_format=response_format,
                tools=tools,
                tool_choice=tool_choice,
                run_response=run_response,
                compress_tool_results=compress_tool_results,
            )
        except Exception as exc:
            self.capture.record_model_invocation(
                messages=messages,
                tools=tools,
                response=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self.capture.record_model_invocation(
            messages=messages,
            tools=tools,
            response=resp,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return resp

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
        t0 = time.perf_counter()
        try:
            resp = await self.inner.ainvoke(
                messages=messages,
                assistant_message=assistant_message,
                response_format=response_format,
                tools=tools,
                tool_choice=tool_choice,
                run_response=run_response,
                compress_tool_results=compress_tool_results,
            )
        except Exception as exc:
            self.capture.record_model_invocation(
                messages=messages,
                tools=tools,
                response=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self.capture.record_model_invocation(
            messages=messages,
            tools=tools,
            response=resp,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return resp

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        raise NotImplementedError("Flight Recorder only supports non-streaming single-agent runs.")

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        raise NotImplementedError("Flight Recorder only supports non-streaming single-agent runs.")
        yield  # pragma: no cover

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return self.inner._parse_provider_response(response, **kwargs)

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return self.inner._parse_provider_response_delta(response)


def _wrap_tool_callable(fn: Callable[..., Any], capture: _CaptureState) -> Callable[..., Any]:
    sig = inspect.signature(fn)
    tool_name = fn.__name__

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            arg_dict = dict(bound.arguments)
            t0 = time.perf_counter()
            try:
                res = await fn(*args, **kwargs)
                capture.record_tool_execution(
                    tool_name=tool_name,
                    arguments=arg_dict,
                    result=str(res),
                    error=None,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return res
            except Exception as exc:
                capture.record_tool_execution(
                    tool_name=tool_name,
                    arguments=arg_dict,
                    result=None,
                    error=f"{type(exc).__name__}: {exc}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                raise

        return async_wrapper

    @functools.wraps(fn)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        arg_dict = dict(bound.arguments)
        t0 = time.perf_counter()
        try:
            res = fn(*args, **kwargs)
            capture.record_tool_execution(
                tool_name=tool_name,
                arguments=arg_dict,
                result=str(res),
                error=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return res
        except Exception as exc:
            capture.record_tool_execution(
                tool_name=tool_name,
                arguments=arg_dict,
                result=None,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise

    return sync_wrapper


def _build_fixture(
    *,
    agent: Agent,
    inner_model: Model,
    capture: _CaptureState,
    prompt: str,
    run_output: Optional[RunOutput],
    run_error: Optional[Exception],
    execution_mode: str,
    registered_tool_names: List[str],
    incident_id: Optional[str],
    is_counterfactual: bool,
    max_bytes: int,
    is_synthetic_demo: bool,
) -> FlightFixture:
    raw_instructions = agent.instructions
    if isinstance(raw_instructions, str):
        inst_list = [raw_instructions]
    elif isinstance(raw_instructions, list):
        inst_list = [str(x) for x in raw_instructions]
    else:
        inst_list = []

    norm_run_id = capture.normalizer.normalize("run", getattr(run_output, "run_id", None) if run_output else None)
    raw_sess_id = getattr(run_output, "session_id", None) if run_output else None
    norm_sess_id = capture.normalizer.normalize("sess", raw_sess_id) if raw_sess_id else None

    if run_error is not None:
        term_status = "ERROR"
        term_content = ""
        term_error = str(capture.sanitize(f"{type(run_error).__name__}: {run_error}"))
    elif run_output is not None and run_output.status == RunStatus.error:
        term_status = "ERROR"
        term_content = str(capture.sanitize(str(run_output.content or "")))
        term_error = str(capture.sanitize(str(getattr(run_output, "content", "RunStatus.error"))))
    else:
        term_status = "COMPLETED"
        term_content = str(capture.sanitize(str(run_output.content if run_output and run_output.content is not None else "")))
        term_error = None

    safe_prompt = str(capture.sanitize(prompt))
    safe_instructions = [str(capture.sanitize(x)) for x in inst_list]
    fixture = FlightFixture(
        schema_version=FIXTURE_SCHEMA_VERSION,
        metadata=FixtureMetadata(
            agno_version=str(getattr(agno, "__version__", "unknown")),
            execution_mode=execution_mode,  # type: ignore[arg-type]
            model_id=str(inner_model.id),
            model_provider=str(inner_model.get_provider()),
            agent_id=str(agent.id or agent.name or "unnamed-agent"),
            incident_id=incident_id,
            is_synthetic_demo=is_synthetic_demo,
            is_counterfactual=is_counterfactual,
            recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            redactions_applied=capture.redactions_applied,
            any_field_truncated=capture.any_truncated,
            normalized_id_counts=capture.normalizer.summary(),
        ),
        input_prompt=safe_prompt,
        agent_instructions=safe_instructions,
        registered_tools=registered_tool_names,
        model_calls=capture.model_frames,
        tool_calls=capture.tool_frames,
        terminal=TerminalState(
            status=term_status,  # type: ignore[arg-type]
            content=term_content,
            error=term_error,
            normalized_run_id=norm_run_id,
            normalized_session_id=norm_sess_id,
            model_call_count=len(capture.model_frames),
            tool_call_count=len(capture.tool_frames),
        ),
    )
    # Validate size cap before returning
    serialize_fixture(fixture, max_bytes=max_bytes)
    return fixture


def record_agent_run(
    *,
    model: Model,
    tools: List[Callable[..., Any]],
    prompt: str,
    instructions: Optional[List[str]] = None,
    agent_id: str = "webhook-support-agent",
    user_id: Optional[str] = None,
    incident_id: Optional[str] = None,
    is_counterfactual: bool = False,
    is_synthetic_demo: bool = True,
    max_bytes: int = MAX_FIXTURE_BYTES,
    max_field_chars: int = MAX_FIELD_CHARS,
) -> Tuple[Optional[RunOutput], FlightFixture]:
    """Synchronously execute a single non-streaming Agno Agent and record boundary frames."""
    capture = _CaptureState(max_field_chars=max_field_chars)
    proxy_model = _RecordingModelProxy(id=model.id, inner=model, capture=capture)
    wrapped_tools = [_wrap_tool_callable(t, capture) for t in tools]
    tool_names = [t.__name__ for t in tools]

    agent = Agent(
        telemetry=False,
        id=agent_id,
        model=proxy_model,
        tools=wrapped_tools,
        instructions=instructions or [],
        markdown=False,
    )

    run_output: Optional[RunOutput] = None
    run_error: Optional[Exception] = None
    try:
        run_output = agent.run(prompt, user_id=user_id, stream=False)
    except Exception as exc:
        run_error = exc

    fixture = _build_fixture(
        agent=agent,
        inner_model=model,
        capture=capture,
        prompt=prompt,
        run_output=run_output,
        run_error=run_error,
        execution_mode="sync",
        registered_tool_names=tool_names,
        incident_id=incident_id,
        is_counterfactual=is_counterfactual,
        is_synthetic_demo=is_synthetic_demo,
        max_bytes=max_bytes,
    )
    return run_output, fixture


async def arecord_agent_run(
    *,
    model: Model,
    tools: List[Callable[..., Any]],
    prompt: str,
    instructions: Optional[List[str]] = None,
    agent_id: str = "webhook-support-agent",
    user_id: Optional[str] = None,
    incident_id: Optional[str] = None,
    is_counterfactual: bool = False,
    is_synthetic_demo: bool = True,
    max_bytes: int = MAX_FIXTURE_BYTES,
    max_field_chars: int = MAX_FIELD_CHARS,
) -> Tuple[Optional[RunOutput], FlightFixture]:
    """Asynchronously execute a single non-streaming Agno Agent and record boundary frames."""
    capture = _CaptureState(max_field_chars=max_field_chars)
    proxy_model = _RecordingModelProxy(id=model.id, inner=model, capture=capture)
    wrapped_tools = [_wrap_tool_callable(t, capture) for t in tools]
    tool_names = [t.__name__ for t in tools]

    agent = Agent(
        telemetry=False,
        id=agent_id,
        model=proxy_model,
        tools=wrapped_tools,
        instructions=instructions or [],
        markdown=False,
    )

    run_output: Optional[RunOutput] = None
    run_error: Optional[Exception] = None
    try:
        run_output = await agent.arun(prompt, user_id=user_id, stream=False)
    except Exception as exc:
        run_error = exc

    fixture = _build_fixture(
        agent=agent,
        inner_model=model,
        capture=capture,
        prompt=prompt,
        run_output=run_output,
        run_error=run_error,
        execution_mode="async",
        registered_tool_names=tool_names,
        incident_id=incident_id,
        is_counterfactual=is_counterfactual,
        is_synthetic_demo=is_synthetic_demo,
        max_bytes=max_bytes,
    )
    return run_output, fixture


def _capture_options(agent: Agent) -> Dict[str, Any]:
    """Fail before execution if the v1 format cannot reproduce an agent setting."""
    if type(agent) is not Agent or not isinstance(agent.model, Model):
        raise ValueError("Use a plain Agno Agent with an explicit Model.")
    defaults = Agent()
    supported = {"id", "name", "model", "tools", "instructions", "user_id", "telemetry", "debug_mode"}
    unsupported = sorted(
        key for key, value in vars(agent).items()
        if not key.startswith("_") and key not in supported and value != getattr(defaults, key, None)
    )
    if unsupported:
        raise ValueError(f"Unsupported agent settings for offline replay: {', '.join(unsupported)}")
    if agent.tools is not None and not isinstance(agent.tools, (list, tuple)):
        raise ValueError("Use a list of plain tool functions.")
    tools = list(agent.tools or [])
    if any(not inspect.isfunction(tool) for tool in tools):
        raise ValueError("Use plain Python tool functions without toolkit wrappers.")
    if len({tool.__name__ for tool in tools}) != len(tools):
        raise ValueError("Each tool needs a distinct name.")
    instructions = agent.instructions
    if isinstance(instructions, str):
        instructions = [instructions]
    if instructions is not None and (
        not isinstance(instructions, list) or not all(isinstance(line, str) for line in instructions)
    ):
        raise ValueError("Use static text instructions.")
    return dict(model=agent.model, tools=tools, instructions=instructions,
                agent_id=agent.id or agent.name or "recorded-agent", user_id=agent.user_id)


def record_agent(agent: Agent, prompt: str, *, synthetic: bool = False) -> Tuple[Optional[RunOutput], FlightFixture]:
    """Capture a fresh stateless run with the supplied agent's model and live functions."""
    options = _capture_options(agent)
    if any(inspect.iscoroutinefunction(fn) for fn in options["tools"]):
        raise ValueError("Use arecord_agent for asynchronous tools.")
    return record_agent_run(prompt=prompt, is_synthetic_demo=synthetic, **options)


async def arecord_agent(agent: Agent, prompt: str, *, synthetic: bool = False) -> Tuple[Optional[RunOutput], FlightFixture]:
    """Asynchronously capture a fresh stateless run using the same v1 contract."""
    return await arecord_agent_run(prompt=prompt, is_synthetic_demo=synthetic, **_capture_options(agent))
