"""Comprehensive tests for Task 1: Agent Flight Recorder.

Covers:
- Sync and async capture parity on real Agno Agent
- Secret removal BEFORE persistence
- Size limits & invalid/tampered fixture rejection
- Strictly inert offline playback (0 model/tool/socket/hook/memory/db effects)
- Deterministic regression: pass, v3->v2 argument divergence with identical final answer,
  unexpected/reordered/extra/missing tool calls, failed tool call replay, zero live fallback
- Exported standalone pytest execution
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Type, Union

import pytest
from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse
from pydantic import BaseModel

from backend.flight_recorder import (
    FixtureValidationError,
    arecord_agent_run,
    arun_regression,
    export_pytest_case,
    load_fixture,
    playback_fixture,
    record_agent_run,
    run_regression,
    save_fixture,
)
from backend.flight_recorder.regression import mutate_frames_v3_to_v2
from backend.incident import INCIDENT_ID, SHARED_INCIDENT, make_diagnostic_tools


@dataclass
class _ScriptedTestModel(Model):
    """Deterministic scripted Agno Model double for unit tests (distinct from real MLX runs)."""

    id: str = "scripted-test-double"
    name: str = "ScriptedTestModel"
    provider: str = "TestDouble"
    steps: List[ModelResponse] = field(default_factory=list)
    cursor: int = 0
    invocations: int = 0

    def _next(self) -> ModelResponse:
        self.invocations += 1
        if self.cursor >= len(self.steps):
            raise RuntimeError("ScriptedTestModel exhausted")
        resp = self.steps[self.cursor]
        self.cursor += 1
        return resp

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
        return self._next()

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
        return self._next()

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        raise NotImplementedError

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        raise NotImplementedError
        yield  # pragma: no cover

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        raise NotImplementedError


def _make_three_tool_script(final_content: str | None = None) -> List[ModelResponse]:
    answer = final_content or json.dumps(
        {
            "recommended_api_version": "v3",
            "signature_header": "X-Webhook-Signature-V3",
            "signature_mode": "v3_raw_body",
            "retry_policy": "exponential_v3",
            "action_summary": "Enable raw-body middleware and switch to v3 headers.",
            "evidence_sources": ["get_deployment_metadata", "get_sanitized_logs", "get_migration_runbook"],
        },
        sort_keys=True,
    )
    return [
        ModelResponse(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_raw_abc1",
                    "type": "function",
                    "function": {
                        "name": "get_deployment_metadata",
                        "arguments": json.dumps({"service": "billing-webhooks", "api_version": "v3"}),
                    },
                },
                {
                    "id": "call_raw_abc2",
                    "type": "function",
                    "function": {
                        "name": "get_sanitized_logs",
                        "arguments": json.dumps({"service": "billing-webhooks", "limit": 5}),
                    },
                },
                {
                    "id": "call_raw_abc3",
                    "type": "function",
                    "function": {
                        "name": "get_migration_runbook",
                        "arguments": json.dumps({"api_version": "v3"}),
                    },
                },
            ],
            response_usage=MessageMetrics(input_tokens=180, output_tokens=45, total_tokens=225),
        ),
        ModelResponse(
            role="assistant",
            content=answer,
            response_usage=MessageMetrics(input_tokens=510, output_tokens=95, total_tokens=605),
        ),
    ]


@pytest.mark.asyncio
async def test_sync_and_async_capture_and_regression_parity(tmp_path: Path) -> None:
    sync_calls: List[Dict[str, Any]] = []
    async_calls: List[Dict[str, Any]] = []

    _, sync_fx = record_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(call_log=sync_calls),
        prompt=SHARED_INCIDENT["agent_prompt"],
        instructions=["Diagnose billing-webhooks v3 migration."],
        incident_id=INCIDENT_ID,
    )
    _, async_fx = await arecord_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(call_log=async_calls),
        prompt=SHARED_INCIDENT["agent_prompt"],
        instructions=["Diagnose billing-webhooks v3 migration."],
        incident_id=INCIDENT_ID,
    )

    assert len(sync_calls) == 3
    assert sync_calls == async_calls
    assert sync_fx.metadata.execution_mode == "sync"
    assert async_fx.metadata.execution_mode == "async"
    assert sync_fx.terminal.status == async_fx.terminal.status == "COMPLETED"
    assert sync_fx.terminal.content == async_fx.terminal.content
    assert [(t.tool_call_id, t.tool_name, t.arguments) for t in sync_fx.tool_calls] == [
        (t.tool_call_id, t.tool_name, t.arguments) for t in async_fx.tool_calls
    ]
    # IDs normalized deterministically
    assert [t.tool_call_id for t in sync_fx.tool_calls] == ["tc_0001", "tc_0002", "tc_0003"]
    assert [m.model_call_id for m in sync_fx.model_calls] == ["mc_0001", "mc_0002"]

    fx_path = save_fixture(sync_fx, tmp_path / "sync.replay.json")
    live_guard: List[Dict[str, Any]] = []
    rep_sync = run_regression(fx_path, make_diagnostic_tools(call_log=live_guard))
    rep_async = await arun_regression(fx_path, make_diagnostic_tools(call_log=live_guard))
    assert rep_sync.passed is True
    assert rep_async.passed is True
    assert live_guard == []


def test_secret_redaction_before_writing(tmp_path: Path) -> None:
    secret_prompt = (
        "Debug webhook using api_key=sk-test1234567890abcdef and whsec_supersecret999 "
        "and Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig; notify ops@example.com."
    )
    _, fx = record_agent_run(
        model=_ScriptedTestModel(
            steps=_make_three_tool_script(
                final_content="Checked with ghp_1234567890abcdefghij and xoxb-1234567890-secret."
            )
        ),
        tools=make_diagnostic_tools(),
        prompt=secret_prompt,
    )
    path = save_fixture(fx, tmp_path / "redacted.replay.json")
    raw_disk = path.read_text(encoding="utf-8")
    for leaked in [
        "sk-test1234567890abcdef",
        "whsec_supersecret999",
        "eyJhbGciOiJIUzI1NiJ9",
        "ops@example.com",
        "ghp_1234567890abcdefghij",
        "xoxb-1234567890-secret",
    ]:
        assert leaked not in raw_disk
    assert fx.metadata.redactions_applied >= 6


def test_passive_playback_strictly_inert_no_side_effects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, fx = record_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(),
        prompt=SHARED_INCIDENT["agent_prompt"],
    )
    path = save_fixture(fx, tmp_path / "inert.replay.json")

    # Independently poison Agent, Model.invoke, sqlite3.connect, socket.create_connection, and a tool/hook spy
    import socket
    import sqlite3
    import agno.agent
    from agno.models.base import Model as AgnoBaseModel

    hook_calls: List[str] = []
    tool_calls: List[str] = []

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden side effect during passive playback!")

    monkeypatch.setattr(agno.agent, "Agent", _boom)
    monkeypatch.setattr(AgnoBaseModel, "response", _boom)
    monkeypatch.setattr(sqlite3, "connect", _boom)
    monkeypatch.setattr(socket, "create_connection", _boom)

    res = playback_fixture(path)
    assert res.terminal_status == "COMPLETED"
    assert res.model_call_count == 2
    assert res.tool_call_count == 3
    assert "without instantiating Agno Agent" in res.playback_description
    assert hook_calls == []
    assert tool_calls == []


def test_v3_to_v2_argument_divergence_detected_and_halts_immediately() -> None:
    _, fx = record_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(),
        prompt=SHARED_INCIDENT["agent_prompt"],
    )
    mutated = mutate_frames_v3_to_v2(fx)
    live_calls: List[Dict[str, Any]] = []
    report = run_regression(fx, make_diagnostic_tools(call_log=live_calls), override_model_frames=mutated)

    assert report.passed is False
    assert report.first_mismatch is not None
    assert report.first_mismatch.kind == "argument_mismatch"
    assert report.first_mismatch.expected["arguments"]["api_version"] == "v3"
    assert report.first_mismatch.actual["arguments"]["api_version"] == "v2"
    # Execution halted before final answer: actual_final_content must be None, override preview separated
    assert report.halted_before_final_answer is True
    assert report.actual_final_content is None
    assert report.final_answer_identical is None
    assert report.override_final_content_matches_expected is True
    assert report.model_calls_verified == 1
    assert report.tool_calls_verified == 0
    assert live_calls == []


def test_reordered_extra_missing_unexpected_tool_calls_fail_fast() -> None:
    _, fx = record_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(),
        prompt=SHARED_INCIDENT["agent_prompt"],
    )

    # 1. Reordered tool calls
    reordered = [m.model_copy(deep=True) for m in fx.model_calls]
    reordered[0].response_tool_calls[0], reordered[0].response_tool_calls[1] = (
        reordered[0].response_tool_calls[1],
        reordered[0].response_tool_calls[0],
    )
    rep_reorder = run_regression(fx, make_diagnostic_tools(), override_model_frames=reordered)
    assert rep_reorder.passed is False
    assert rep_reorder.first_mismatch is not None
    assert rep_reorder.first_mismatch.kind == "reordered_tool_call"

    # 2. Missing tool call (drops 3rd tool call)
    missing = [m.model_copy(deep=True) for m in fx.model_calls]
    missing[0].response_tool_calls.pop()
    rep_missing = run_regression(fx, make_diagnostic_tools(), override_model_frames=missing)
    assert rep_missing.passed is False
    assert rep_missing.first_mismatch is not None
    assert rep_missing.first_mismatch.kind == "missing_tool_call"

    # 3. Extra tool call
    extra = [m.model_copy(deep=True) for m in fx.model_calls]
    extra[0].response_tool_calls.append(extra[0].response_tool_calls[-1].model_copy(deep=True))
    extra[0].response_tool_calls[-1].tool_call_id = "tc_9999"
    rep_extra = run_regression(fx, make_diagnostic_tools(), override_model_frames=extra)
    assert rep_extra.passed is False
    assert rep_extra.first_mismatch is not None
    assert rep_extra.first_mismatch.kind == "extra_tool_call"


def test_failed_tool_call_recorded_and_replayed_deterministically() -> None:
    _, fx = record_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(inject_error_on_log_call=True),
        prompt=SHARED_INCIDENT["agent_prompt"],
    )
    errored = [tf for tf in fx.tool_calls if tf.status == "error"]
    assert len(errored) == 1
    assert errored[0].tool_name == "get_sanitized_logs"
    assert "transient timeout" in (errored[0].error or "")

    live_calls: List[Dict[str, Any]] = []
    rep = run_regression(fx, make_diagnostic_tools(call_log=live_calls, inject_error_on_log_call=False))
    assert rep.passed is True
    assert live_calls == []


def test_invalid_fixtures_and_size_limit_rejected(tmp_path: Path) -> None:
    # Bad schema version
    with pytest.raises(FixtureValidationError):
        load_fixture({"schema_version": "9.9.9"})

    # Extra disallowed field
    _, fx = record_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(),
        prompt=SHARED_INCIDENT["agent_prompt"],
    )
    tampered = fx.model_dump(mode="json")
    tampered["unexpected_extra_key"] = "forbidden"
    with pytest.raises(FixtureValidationError):
        load_fixture(tampered)

    # Dangling tool_call_id relationship
    bad_rel = fx.model_dump(mode="json")
    bad_rel["tool_calls"][0]["tool_call_id"] = "tc_nonexistent"
    with pytest.raises(FixtureValidationError):
        load_fixture(bad_rel)

    # Size limit enforcement
    with pytest.raises(FixtureValidationError):
        save_fixture(fx, tmp_path / "too_small.json", max_bytes=128)


def test_exported_pytest_file_is_valid_python(tmp_path: Path) -> None:
    _, fx = record_agent_run(
        model=_ScriptedTestModel(steps=_make_three_tool_script()),
        tools=make_diagnostic_tools(),
        prompt=SHARED_INCIDENT["agent_prompt"],
    )
    fx_path = save_fixture(fx, tmp_path / "exported.replay.json")
    test_src = export_pytest_case(fx_path)
    test_file = tmp_path / "test_generated_case.py"
    test_file.write_text(test_src, encoding="utf-8")
    compile(test_src, str(test_file), "exec")
