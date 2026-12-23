"""Task 1: Agent Flight Recorder — capture, inert playback, deterministic regression, and pytest export."""

from backend.flight_recorder.playback import PlaybackResult, playback_fixture
from backend.flight_recorder.recorder import arecord_agent, arecord_agent_run, record_agent, record_agent_run
from backend.flight_recorder.regression import (
    RegressionMismatch,
    RegressionReport,
    arun_regression,
    export_pytest_case,
    run_regression,
)
from backend.flight_recorder.schema import (
    FIXTURE_SCHEMA_VERSION,
    FixtureValidationError,
    FlightFixture,
    load_fixture,
    redact_value,
    save_fixture,
)

__all__ = [
    "FIXTURE_SCHEMA_VERSION",
    "FixtureValidationError",
    "FlightFixture",
    "PlaybackResult",
    "RegressionMismatch",
    "RegressionReport",
    "arecord_agent",
    "arecord_agent_run",
    "arun_regression",
    "export_pytest_case",
    "load_fixture",
    "playback_fixture",
    "record_agent",
    "record_agent_run",
    "redact_value",
    "run_regression",
    "save_fixture",
]
