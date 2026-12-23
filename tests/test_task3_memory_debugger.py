"""Comprehensive tests for Task 3: Agent Memory Debugger.

Uses real Agno UserMemoryStore + isolated temporary SQLite DB per trial with clearly labeled
deterministic test doubles (`execution_backend="deterministic_test_double"`).
Real MLX local inference trials are executed and recorded separately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable
from agno.models.base import Model
from backend.demo_model import MemorySensitiveDouble
from backend.config import FIXTURES_DIR
from backend.flight_recorder.schema import load_fixture
from backend.incident import (
    SYNTHETIC_MEMORIES_CLEAN_CONTROL,
    SYNTHETIC_MEMORIES_INTERACTING_PAIR,
    SYNTHETIC_MEMORIES_SINGLE_CAUSE,
)
from backend.memory_debugger.isolator import run_memory_debugger
from backend.memory_debugger.trial_runner import run_isolated_memory_trial


def _factory(mode: str) -> Callable[[int, float], Model]:
    return lambda seed, temp: MemorySensitiveDouble(seed=seed, mode=mode)


def test_single_cause_isolation_verification_and_caching(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    cache_path = tmp_path / "cache.json"

    rep = run_memory_debugger(
        scenario_id="single_cause",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        control_repetitions=5,
        trial_budget=44,
        model_factory=_factory("single_cause"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
        cache_file=cache_path,
    )
    assert rep.status == "isolated_reproducing_subset"
    assert rep.suspect_ids == ["M09"]
    assert rep.observed_1_minimal is True
    assert rep.live_memories_deleted == 0
    assert rep.verification is not None
    assert rep.verification.removal_flips_to_pass is True
    assert rep.verification.reintroduction_reproduces_fail is True
    assert rep.verification.suspect_only_reproduces_fail is True
    assert rep.verification.length_matched_control is not None
    assert rep.verification.length_matched_control.semantic_text_effect_supported is True
    assert "<user_memory>" in rep.full_control.trials[0].injected_user_memory_block

    # Re-running with same config hits cache cleanly (0 fresh trials)
    rep_cached = run_memory_debugger(
        scenario_id="single_cause",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        control_repetitions=5,
        trial_budget=44,
        model_factory=_factory("single_cause"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
        cache_file=cache_path,
    )
    assert rep_cached.fresh_trials_executed == 0
    assert rep_cached.cache_hits > 0
    assert rep_cached.suspect_ids == ["M09"]


def test_interacting_pair_isolation_and_1_minimality() -> None:
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    rep = run_memory_debugger(
        scenario_id="interacting_pair",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_INTERACTING_PAIR,
        control_repetitions=5,
        trial_budget=60,
        model_factory=_factory("interacting_pair"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
    )
    assert rep.status == "isolated_reproducing_subset"
    assert rep.suspect_ids == ["M13", "M14"]
    assert rep.observed_1_minimal is True
    assert rep.verification is not None
    assert len(rep.verification.one_item_removal_trials) == 2
    assert all(t.outcome == "pass" for t in rep.verification.one_item_removal_trials)


def test_clean_control_and_noisy_control_and_budget_exhaustion() -> None:
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")

    rep_clean = run_memory_debugger(
        scenario_id="clean_control",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_CLEAN_CONTROL,
        control_repetitions=5,
        trial_budget=25,
        model_factory=_factory("single_cause"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
    )
    assert rep_clean.status == "clean_control_no_regression"
    assert rep_clean.suspect_ids == []

    rep_noisy = run_memory_debugger(
        scenario_id="noisy_control",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        control_repetitions=5,
        trial_budget=25,
        model_factory=_factory("noisy"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
    )
    assert rep_noisy.status == "inconclusive_unstable_controls"
    assert rep_noisy.suspect_ids == []

    rep_budget = run_memory_debugger(
        scenario_id="single_cause_low_budget",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        control_repetitions=5,
        trial_budget=11,  # 10 controls + only 1 search probe -> must stop cleanly!
        model_factory=_factory("single_cause"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
    )
    assert rep_budget.status == "inconclusive_budget_exhausted"
    assert rep_budget.observed_1_minimal is False


def test_tool_request_divergence_reports_mismatch_instead_of_wrong_cached_data() -> None:
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    trial = run_isolated_memory_trial(
        scenario_id="tool_diverge",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        subset_ids=["M09"],
        seed=42,
        model_factory=_factory("tool_diverge"),
        execution_backend="deterministic_test_double",
        model_id="deterministic-mem-double",
        model_revision="test-v1",
    )
    assert trial.outcome == "tool_divergence"
    assert trial.tool_divergence is not None
    assert "api_version" in str(trial.tool_divergence.actual_arguments)
