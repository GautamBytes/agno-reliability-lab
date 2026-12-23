"""Check the synthetic recovery drill against stored inferences, then exercise search on unseen IDs."""

import json
from dataclasses import replace

from fastapi.testclient import TestClient

from backend.api.main import app
from backend.config import FIXTURES_DIR, MEMORY_DATA_DIR
from backend.flight_recorder.schema import load_fixture
from backend.memory_debugger import isolator
from backend.memory_debugger.rollback import HANDOFF_PROMPT, ROLLBACK_MEMORIES
from backend.memory_debugger.trial_runner import (
    TrialResult,
    _extract_user_memory_block,
    run_isolated_memory_trial,
)


def test_handoff_rejects_missing_diagnostics_before_model_execution():
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    fixture.tool_calls.clear()
    result = run_isolated_memory_trial(
        scenario_id="rollback",
        fixture=fixture,
        memories_pool=ROLLBACK_MEMORIES,
        subset_ids=["M09"],
        model_factory=lambda seed, temp: None,
        execution_backend="deterministic_test_double",
    )
    assert result.outcome == "tool_divergence"
    assert result.tool_divergence.tool_name == "get_deployment_metadata"
    assert result.input_tokens == 0


def test_extract_actual_injection_not_earlier_instruction_reference():
    messages = [{"content": "Consult <user_memory> if needed.\n<user_memory>note</user_memory>"}]
    assert _extract_user_memory_block(messages) == "<user_memory>note</user_memory>"


def test_partition_search_can_recover_unrelated_relabelled_ids(monkeypatch):
    pool = [replace(m, id=f"note{i}") for i, m in enumerate(ROLLBACK_MEMORIES)]

    def fake_trial(**kwargs):
        subset = kwargs["subset_ids"]
        return TrialResult(
            trial_key="simulation",
            scenario_id="other",
            seed=kwargs["seed"],
            temperature=0.0,
            subset_ids=subset,
            subset_size=len(subset),
            execution_backend="deterministic_test_double",
            outcome="fail" if {"note1", "note14"} <= set(subset) else "pass",
        )

    monkeypatch.setattr(isolator, "run_isolated_memory_trial", fake_trial)
    report = isolator.run_memory_debugger(
        scenario_id="other",
        fixture=load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json"),
        memories_pool=pool,
        search_strategy="ddmin",
        trial_budget=96,
        execution_backend="deterministic_test_double",
    )
    assert report.status == "isolated_reproducing_subset"
    assert report.suspect_ids == ["note1", "note14"]
    assert report.observed_1_minimal
    assert all(not probe["phase"].startswith("loo_") for probe in report.search_trace)


def test_recorded_rollback_has_fresh_confirmation_and_fixed_diagnostics():
    client = TestClient(app)
    result = client.post("/api/memory/run", json={"scenario": "rollback", "mode": "recorded"})
    assert result.status_code == 200
    report = isolator.MemoryDebugReport.model_validate(result.json()["report"])
    assert report.status == "isolated_reproducing_subset"
    assert report.execution_backend == "real_mlx_local"
    assert report.suspect_ids == ["M09"]
    assert report.full_control.fail_count == report.empty_control.pass_count == 5
    assert report.observed_1_minimal
    check = report.verification
    assert check.suspect_only_reproduces_fail
    assert check.removal_pass_count == check.reintroduction_fail_count == 3
    assert check.length_matched_control.pass_count == 2
    assert report.fresh_trials_executed == sum(not row["cached"] for row in report.search_trace)
    assert report.cache_hits == 1
    assert HANDOFF_PROMPT in report.guarantees_and_caveats
    for group, expected in [
        (report.full_control.trials, "v2"),
        (report.empty_control.trials, "v3"),
        (check.removal_trials, "v3"),
        (check.reintroduction_trials, "v2"),
        (check.length_matched_control.trials, "v3"),
        ([check.suspect_only_trial], "v2"),
    ]:
        for trial in group:
            assert not trial.cached and trial.input_tokens > 0 and trial.output_tokens > 0
            assert trial.parsed_recommendation["recommended_api_version"] == expected
            assert trial.tool_calls_made == report.full_control.trials[0].tool_calls_made
            assert len(trial.tool_calls_made) == 3
    for route in ("run", "trial"):
        response = client.post(
            f"/api/memory/{route}",
            json={"scenario": "rollback", "mode": "deterministic_double", "subset_ids": []},
        )
        assert response.status_code == 422


def test_prompt_sensitivity_disclosure_matches_recorded_pilots():
    pilots = json.loads((MEMORY_DATA_DIR / "rollback_prompt_pilots.json").read_text())["variants"]
    assert pilots["choice"]["prompt"] == HANDOFF_PROMPT
    broad, choice = (pilots[key]["trials"][0] for key in ("broad", "choice"))
    assert broad["injected_user_memory_block"] == choice["injected_user_memory_block"]
    assert broad["tool_calls_made"] == choice["tool_calls_made"]
    assert broad["outcome"] == "pass" and choice["outcome"] == "fail"
