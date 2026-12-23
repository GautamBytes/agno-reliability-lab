"""Controlled probes of budget, evidence reuse and non-diagnostic outcomes."""

from backend.config import FIXTURES_DIR
from backend.flight_recorder.schema import load_fixture
from backend.incident import SYNTHETIC_MEMORIES_SINGLE_CAUSE
from backend.memory_debugger import isolator
from backend.memory_debugger.trial_runner import TrialResult


def simulate(monkeypatch, outcome, budget=44):
    def fake_trial(**details):
        ids = details["subset_ids"]
        return TrialResult(
            scenario_id="example",
            trial_key="fake",
            execution_backend="real_mlx_local",
            subset_ids=ids,
            subset_size=len(ids),
            seed=details["seed"],
            temperature=0.0,
            outcome=outcome(ids),
        )

    monkeypatch.setattr(isolator, "run_isolated_memory_trial", fake_trial)
    return isolator.run_memory_debugger(
        scenario_id="example",
        fixture=load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json"),
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        trial_budget=budget,
    )


def test_full_set_and_confirmation_provenance(monkeypatch):
    result = simulate(monkeypatch, lambda ids: "fail" if len(ids) == 16 else "pass")
    assert result.status == "no_smaller_subset"
    assert result.observed_1_minimal
    checks = [s for s in result.search_trace if s["phase"].startswith(("verify_removal_", "verify_reintroduction_"))]
    assert len(checks) == 6
    assert all(not step["cached"] for step in checks)
    assert result.fresh_trials_executed <= result.trial_budget


def test_failed_removal_probe_is_not_evidence_of_minimality(monkeypatch):
    def response(ids):
        if ids == ["M01"]:
            return "model_error"
        return "fail" if {"M01", "M02"}.issubset(ids) else "pass"

    result = simulate(monkeypatch, response)
    assert not result.observed_1_minimal
    assert result.status.startswith("inconclusive")


def test_unfinished_controls_cannot_be_called_clean(monkeypatch):
    result = simulate(monkeypatch, lambda _: "pass", budget=4)
    assert result.status == "inconclusive_budget_exhausted"
    assert result.fresh_trials_executed <= 4


def test_partial_search_cannot_claim_a_culprit(monkeypatch):
    result = simulate(monkeypatch, lambda ids: "fail" if "M01" in ids else "pass", budget=23)
    assert result.status == "inconclusive_budget_exhausted"
    assert not result.observed_1_minimal


def test_archived_full_set_is_not_presented_as_a_reduced_result():
    old = dict(status="isolated_reproducing_subset", suspect_ids=["A","B"],
               memory_catalog=[dict(id="A"),dict(id="B")], summary="Previously a success")
    assert isolator.present_memory_report(old)["status"] == "no_smaller_subset"
    assert old["status"] == "isolated_reproducing_subset"
    reduced = dict(old, suspect_ids=["B"])
    assert isolator.present_memory_report(reduced) == reduced
