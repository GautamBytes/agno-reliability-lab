"""Corrupt exports and incomplete candidate tapes must never produce a clean replay."""

import pytest

from backend.config import FIXTURES_DIR
from backend.flight_recorder.regression import arun_regression, run_regression
from backend.flight_recorder.schema import FixtureValidationError, load_fixture
from backend.incident import make_diagnostic_tools


def test_swapping_sibling_tool_identifiers_breaks_the_recording():
    recording = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    first, second = recording.tool_calls[:2]
    first.tool_call_id, second.tool_call_id = second.tool_call_id, first.tool_call_id
    with pytest.raises(FixtureValidationError, match="tool_name"):
        load_fixture(recording.model_dump(mode="json"))


def test_dictionary_load_obeys_the_same_payload_limit():
    recording = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    with pytest.raises(FixtureValidationError, match="size"):
        load_fixture(recording.model_dump(mode="json"), max_bytes=256)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("change", ["missing_model_call", "extra_model_call"])
@pytest.mark.asyncio
async def test_candidate_frame_count_mismatch_cannot_be_hidden_by_baseline(change, async_mode):
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    frames = fixture.model_calls.copy()
    if change == "missing_model_call":
        frames.pop()
    else:
        frames.append(frames[-1].model_copy(deep=True))
    calls = []
    tools = make_diagnostic_tools(call_log=calls)
    if async_mode:
        report = await arun_regression(fixture, tools, override_model_frames=frames)
    else:
        report = run_regression(fixture, tools, override_model_frames=frames)
    assert calls == []
    assert not report.passed
    assert report.first_mismatch.kind == change
