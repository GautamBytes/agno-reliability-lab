"""Strictly inert passive offline playback of a recorded FlightFixture.

Passive playback parses and validates the sanitized JSON fixture directly.
It does not instantiate an Agno Agent, invoke any Model or tool, open sockets,
run hooks, or touch memory stores or databases.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict

from backend.flight_recorder.schema import FlightFixture, load_fixture

PASSIVE_PLAYBACK_DESCRIPTION = (
    "Passive playback reads and validates the sanitized JSON fixture without instantiating "
    "Agno Agent, calling any model or tool, opening network sockets, running hooks, or writing to storage."
)


class PlaybackTimelineEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seq: int
    kind: Literal["model_call", "tool_call"]
    id: str
    parent_id: Optional[str] = None
    summary: str
    status: str
    details: Dict[str, Any]


class PlaybackResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["passive_playback"] = "passive_playback"
    playback_description: str = PASSIVE_PLAYBACK_DESCRIPTION
    schema_version: str
    agent_id: str
    model_id: str
    execution_mode: str
    terminal_status: str
    terminal_content: str
    terminal_error: Optional[str]
    model_call_count: int
    tool_call_count: int
    total_input_tokens: int
    total_output_tokens: int
    redactions_applied: int
    timeline: List[PlaybackTimelineEntry]


def playback_fixture(source: FlightFixture | Path | str | Dict[str, Any]) -> PlaybackResult:
    """Reconstruct a recorded run purely from its validated JSON representation."""
    fixture = source if isinstance(source, FlightFixture) else load_fixture(source)

    tools_by_parent: Dict[str, List[Any]] = {}
    for tf in fixture.tool_calls:
        tools_by_parent.setdefault(tf.parent_model_call_id, []).append(tf)

    timeline: List[PlaybackTimelineEntry] = []
    seq = 0
    for mf in fixture.model_calls:
        tc_names = [tc.tool_name for tc in mf.response_tool_calls]
        summary = (
            f"Requested {len(tc_names)} tool(s): {', '.join(tc_names)}"
            if tc_names
            else f"Produced final response ({len(mf.response_content)} chars)"
        )
        timeline.append(
            PlaybackTimelineEntry(
                seq=seq,
                kind="model_call",
                id=mf.model_call_id,
                parent_id=None,
                summary=summary,
                status="error" if mf.error else "ok",
                details={
                    "step_index": mf.step_index,
                    "message_count": len(mf.request_messages),
                    "available_tools": mf.available_tools,
                    "request_messages": [m.model_dump() for m in mf.request_messages],
                    "response_tool_calls": [tc.model_dump() for tc in mf.response_tool_calls],
                    "response_content": mf.response_content,
                    "input_tokens": mf.input_tokens,
                    "output_tokens": mf.output_tokens,
                    "error": mf.error,
                },
            )
        )
        seq += 1

        for tf in tools_by_parent.get(mf.model_call_id, []):
            timeline.append(
                PlaybackTimelineEntry(
                    seq=seq,
                    kind="tool_call",
                    id=tf.tool_call_id,
                    parent_id=tf.parent_model_call_id,
                    summary=f"{tf.tool_name}({', '.join(f'{k}={v!r}' for k, v in tf.arguments.items())})",
                    status=tf.status,
                    details={
                        "step_index": tf.step_index,
                        "tool_name": tf.tool_name,
                        "arguments": tf.arguments,
                        "result": tf.result,
                        "error": tf.error,
                    },
                )
            )
            seq += 1

    return PlaybackResult(
        playback_description=PASSIVE_PLAYBACK_DESCRIPTION,
        schema_version=fixture.schema_version,
        agent_id=fixture.metadata.agent_id,
        model_id=fixture.metadata.model_id,
        execution_mode=fixture.metadata.execution_mode,
        terminal_status=fixture.terminal.status,
        terminal_content=fixture.terminal.content,
        terminal_error=fixture.terminal.error,
        model_call_count=len(fixture.model_calls),
        tool_call_count=len(fixture.tool_calls),
        total_input_tokens=sum(m.input_tokens for m in fixture.model_calls),
        total_output_tokens=sum(m.output_tokens for m in fixture.model_calls),
        redactions_applied=fixture.metadata.redactions_applied,
        timeline=timeline,
    )
