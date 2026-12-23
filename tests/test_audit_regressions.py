"""Audit regression proofs for Tasks 1, 2, and 3.

These tests reproduce every defect surfaced by the independent audit:
1. Flight Recorder false passes (changed prompt, changed instructions, inconsistent tool result,
   wrong-parent tool call, ERROR expected vs COMPLETED actual, continued frame consumption after mismatch).
2. Exported pytest portability (relative sibling fixture resolution, zero absolute local paths).
3. Memory Debugger cache invalidation when memory content changes at the same ID.
4. Routing report consistency when a human review changes a label in an isolated review store.
"""

from __future__ import annotations

import collections
from pathlib import Path

import pytest

from backend.config import FIXTURES_DIR
from backend.flight_recorder import FixtureValidationError, export_pytest_case, load_fixture, run_regression
from backend.flight_recorder.regression import mutate_frames_v3_to_v2
from backend.incident import (
    SYNTHETIC_MEMORIES_CLEAN_CONTROL,
    SYNTHETIC_MEMORIES_SINGLE_CAUSE,
    make_diagnostic_tools,
)
from backend.memory_debugger.isolator import run_memory_debugger
from tests.test_task3_memory_debugger import _factory


def _base_fixture():
    return load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")


def test_flight_recorder_rejects_changed_input_prompt() -> None:
    fx = _base_fixture().model_copy(deep=True)
    fx.input_prompt = "What is the capital of Iceland?"
    rep = run_regression(fx, make_diagnostic_tools())
    assert rep.passed is False
    assert rep.first_mismatch is not None
    assert rep.first_mismatch.kind == "request_message_mismatch"
    assert rep.model_calls_verified == 0


def test_flight_recorder_rejects_changed_instructions() -> None:
    fx = _base_fixture().model_copy(deep=True)
    fx.agent_instructions = ["Answer only in Spanish."]
    rep = run_regression(fx, make_diagnostic_tools())
    assert rep.passed is False
    assert rep.first_mismatch is not None
    assert rep.first_mismatch.kind == "request_message_mismatch"
    assert rep.model_calls_verified == 0


def test_flight_recorder_rejects_inconsistent_tool_result() -> None:
    fx = _base_fixture().model_copy(deep=True)
    fx.tool_calls[0].result = "Other inconsistent tool data"
    rep = run_regression(fx, make_diagnostic_tools())
    assert rep.passed is False
    assert rep.first_mismatch is not None
    assert rep.first_mismatch.kind == "request_message_mismatch"
    assert rep.model_calls_verified == 1  # Fails at model call 1 (mc_0002) request validation!


def test_flight_recorder_rejects_wrong_parent_model_frame() -> None:
    fx = _base_fixture().model_copy(deep=True)
    raw = fx.model_dump(mode="json")
    # Point tc_0001 to valid model call mc_0002, which never declared tc_0001
    raw["tool_calls"][0]["parent_model_call_id"] = raw["model_calls"][-1]["model_call_id"]
    with pytest.raises(FixtureValidationError):
        load_fixture(raw)


def test_flight_recorder_rejects_expected_error_when_actual_completes() -> None:
    fx = _base_fixture().model_copy(deep=True)
    fx.terminal.status = "ERROR"
    fx.terminal.error = "timed out"
    rep = run_regression(fx, make_diagnostic_tools())
    assert rep.passed is False
    assert rep.first_mismatch is not None
    assert rep.first_mismatch.kind == "terminal_status_mismatch"


def test_flight_recorder_halts_immediately_without_consuming_later_model_frames() -> None:
    fx = _base_fixture()
    mutated = mutate_frames_v3_to_v2(fx)
    rep = run_regression(fx, make_diagnostic_tools(), override_model_frames=mutated)
    assert rep.passed is False
    assert rep.first_mismatch is not None
    assert rep.first_mismatch.kind == "argument_mismatch"
    # Must halt after mc_0001 + failing tc_0001; must NEVER consume mc_0002!
    assert rep.model_calls_verified == 1
    assert rep.tool_calls_verified == 0
    assert rep.halted_before_final_answer is True
    assert rep.actual_final_content is None
    assert rep.final_answer_identical is None


def test_exported_pytest_has_no_absolute_paths_and_uses_sibling_fixture(tmp_path: Path) -> None:
    code = export_pytest_case(Path("webhook_v3.replay.json"))
    assert "/Users/" not in code
    assert 'Path(__file__).resolve().parent / "webhook_v3.replay.json"' in code


def test_memory_cache_invalidates_when_memory_content_changes_at_same_id(tmp_path: Path) -> None:
    fx = _base_fixture()
    shared_cache = tmp_path / "shared_cache.json"

    rep_bad = run_memory_debugger(
        scenario_id="single_cause",
        fixture=fx,
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        control_repetitions=5,
        trial_budget=40,
        model_factory=_factory("single_cause"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
        cache_file=shared_cache,
    )
    assert rep_bad.status == "isolated_reproducing_subset"
    assert rep_bad.suspect_ids == ["M09"]

    # Now run with CLEAN_CONTROL (same IDs M01..M16, M09 content fixed) against the SAME warm cache
    rep_fixed_warm = run_memory_debugger(
        scenario_id="single_cause",
        fixture=fx,
        memories_pool=SYNTHETIC_MEMORIES_CLEAN_CONTROL,
        control_repetitions=5,
        trial_budget=40,
        model_factory=_factory("single_cause"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
        cache_file=shared_cache,
    )
    assert rep_fixed_warm.status == "clean_control_no_regression"
    assert rep_fixed_warm.suspect_ids == []

    # Re-running the exact same clean pool MUST hit warm cache!
    rep_fixed_repeat = run_memory_debugger(
        scenario_id="single_cause",
        fixture=fx,
        memories_pool=SYNTHETIC_MEMORIES_CLEAN_CONTROL,
        control_repetitions=5,
        trial_budget=40,
        model_factory=_factory("single_cause"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
        cache_file=shared_cache,
    )
    assert rep_fixed_repeat.fresh_trials_executed == 0
    assert rep_fixed_repeat.cache_hits > 0


def test_routing_reviewed_snapshot_recomputes_policy_totals_consistently(tmp_path: Path) -> None:
    from backend.slack_benchmark.dataset import save_human_review
    from backend.slack_benchmark.runner import build_slack_view_snapshot

    iso_reviews = tmp_path / "isolated_reviews.json"
    base_snap = build_slack_view_snapshot(view="baseline", reviews_path=iso_reviews)
    base_counts = collections.Counter(r["label"] for r in base_snap["locked_test_records"])
    assert base_snap["locked_test_policies"]["stock_0_90"]["n_needs_reply"] == base_counts["needs_reply"]

    target = next(r for r in base_snap["locked_test_records"] if r["label"] == "needs_reply")
    save_human_review(
        sample_id=target["sample_id"],
        label="no_reply",
        rationale="Isolated test review only",
        reviewer="test_auditor",
        reviews_path=iso_reviews,
    )

    # Baseline view MUST stay immutable
    base_after = build_slack_view_snapshot(view="baseline", reviews_path=iso_reviews)
    assert base_after["locked_test_policies"]["stock_0_90"]["n_needs_reply"] == base_counts["needs_reply"]

    # Reviewed view MUST recompute BOTH rows AND policy totals atomically
    rev_snap = build_slack_view_snapshot(view="reviewed", reviews_path=iso_reviews)
    rev_counts = collections.Counter(r["label"] for r in rev_snap["locked_test_records"])
    assert rev_counts["needs_reply"] == base_counts["needs_reply"] - 1
    assert rev_snap["locked_test_policies"]["stock_0_90"]["n_needs_reply"] == rev_counts["needs_reply"]
    assert rev_snap["locked_test_policies"]["always_run"]["n_needs_reply"] == rev_counts["needs_reply"]
    assert rev_snap["locked_test_policies"]["tuned_policy"]["n_needs_reply"] == rev_counts["needs_reply"]
