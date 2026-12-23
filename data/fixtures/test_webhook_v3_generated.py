"""Run with pytest --disable-socket --allow-unix-socket after installing the recorder."""
import asyncio
from pathlib import Path

from backend.flight_recorder import arun_regression, load_fixture, playback_fixture, run_regression

FIXTURE_PATH = Path(__file__).resolve().parent / "webhook_v3_live.replay.json"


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
