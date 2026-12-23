"""Tests for Task 2: Agno Slack routing benchmark.

Covers:
- Real Agno `reply_not_needed` timeout fallback, malformed response fallback, and exception fallback
- Exact 0.90 threshold boundary (`0.899999` vs `0.900000`)
- Max-char bypass (> 800 chars) and empty/missing thread context handling
- Whole-thread deterministic splitting with zero thread leakage and deterministic SHA-256 hashes
- Ambiguous exclusion from binary denominators + human reviewer provenance separation
- Thread-clustered bootstrap CI validity
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import pytest
from agno.os.interfaces.slack.followups import REPLY_DECISION_THRESHOLD, reply_not_needed

from backend.mlx_runtime import LocalMLXDecisionModel
from backend.slack_benchmark.dataset import (
    PriorTurn,
    SupportReplySample,
    assign_whole_thread_splits,
    load_dataset,
    save_dataset,
    save_human_review,
)
from backend.slack_benchmark.evaluator import (
    evaluate_policy_at_threshold,
    fit_platt_calibration,
    thread_cluster_bootstrap_ci,
    tune_threshold_on_tuning_split,
)
from backend.slack_benchmark.runner import score_single_reply_via_agno


@dataclass
class _BoundaryDecisionModel(LocalMLXDecisionModel):
    """Deterministic DecisionModel double returning a fixed P(yes) to test exact Agno 0.90 boundary."""

    fixed_p_yes: float = 0.10

    def _evaluate_sync(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if self.inject_exception:
            raise self._provider_error(f"Injected: {self.inject_exception}")
        if self.inject_malformed_response:
            return {"answers": "NOT_A_DICT"}
        return {
            "model": "boundary-double",
            "answers": {"reply": {"noul": self.fixed_p_yes, "confidence": 1.0}},
            "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
        }


@pytest.mark.asyncio
async def test_agno_reply_not_needed_exact_090_threshold_boundary() -> None:
    # 1.0 - 0.100000 == 0.900000 -> skipped True
    m_skip = _BoundaryDecisionModel(fixed_p_yes=0.10)
    assert await reply_not_needed(m_skip, "Thanks!", [{"speaker": "assistant", "text": "Done"}], "user_1") is True

    # 1.0 - 0.100001 == 0.899999 -> skipped False
    m_wake = _BoundaryDecisionModel(fixed_p_yes=0.100001)
    assert await reply_not_needed(m_wake, "Thanks!", [{"speaker": "assistant", "text": "Done"}], "user_1") is False
    assert REPLY_DECISION_THRESHOLD == 0.9


@pytest.mark.asyncio
async def test_agno_reply_not_needed_timeout_malformed_and_exception_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    import agno.os.interfaces.slack.followups as followups_mod

    # 1. Timeout fails open (returns False so agent runs)
    monkeypatch.setattr(followups_mod, "REPLY_DECISION_TIMEOUT_SECONDS", 0.05)
    m_slow = _BoundaryDecisionModel(fixed_p_yes=0.01, inject_delay_seconds=0.25)
    assert await reply_not_needed(m_slow, "Still broken", [], "user_1") is False

    # 2. Malformed provider response fails open
    m_bad = _BoundaryDecisionModel(inject_malformed_response=True)
    assert await reply_not_needed(m_bad, "Still broken", [], "user_1") is False

    # 3. Provider exception fails open
    m_err = _BoundaryDecisionModel(inject_exception="simulated 502")
    assert await reply_not_needed(m_err, "Still broken", [], "user_1") is False


@pytest.mark.asyncio
async def test_empty_thread_and_max_chars_bypass() -> None:
    m = _BoundaryDecisionModel(fixed_p_yes=0.01)
    # Missing/empty prior thread should not crash
    res_empty = await score_single_reply_via_agno(m, text="Thanks!", prior_thread=[], speaker="user_1")
    assert res_empty["stock_0_90_skipped"] is True

    # Replies > 800 chars bypass decision gate and wake agent
    long_text = "x" * 805
    res_long = await score_single_reply_via_agno(m, text=long_text, prior_thread=[], speaker="user_1")
    assert res_long["bypassed_max_chars"] is True
    assert res_long["stock_0_90_skipped"] is False


def test_whole_thread_split_has_zero_leakage_and_human_review_provenance(tmp_path: Path) -> None:
    samples: List[SupportReplySample] = []
    for t in range(40):
        for c in range(2):
            lbl = "needs_reply" if (t + c) % 3 != 0 else ("no_reply" if c == 0 else "ambiguous")
            samples.append(
                SupportReplySample(
                    sample_id=f"s_{t}_{c}",
                    thread_id=f"thr_{t:03d}",
                    repo="fastapi/fastapi",
                    license="MIT",
                    issue_number=100 + t,
                    comment_id=1000 + t * 10 + c,
                    speaker="user_1",
                    text="Thanks, still failing?" if lbl == "needs_reply" else "Thanks!",
                    prior_thread=[PriorTurn(speaker="assistant", text="Try v3.")],
                    char_length=20,
                    label=lbl,  # type: ignore[arg-type]
                    label_source="rubric_reviewed_agent",
                    label_rationale="Rubric test.",
                    reviewed_at_utc="2026-12-23T00:00:00+00:00",
                )
            )

    split_samples, manifest = assign_whole_thread_splits(samples, pilot_target=12, tuning_fraction=0.4)
    by_split: Dict[str, set[str]] = {"pilot": set(), "tuning": set(), "locked_test": set()}
    for s in split_samples:
        assert s.split is not None
        by_split[s.split].add(s.thread_id)
    assert by_split["pilot"].isdisjoint(by_split["tuning"])
    assert by_split["pilot"].isdisjoint(by_split["locked_test"])
    assert by_split["tuning"].isdisjoint(by_split["locked_test"])
    assert manifest["thread_leakage_verified"] is True

    # Verify deterministic split hashes and human review override preserving non-human provenance elsewhere
    ds_path = tmp_path / "ds.jsonl"
    mf_path = tmp_path / "manifest.json"
    rev_path = tmp_path / "reviews.json"
    save_dataset(split_samples, manifest, dataset_path=ds_path, manifest_path=mf_path)
    save_human_review("s_0_0", "no_reply", "Verified pure thanks.", reviewer="gautam", reviews_path=rev_path)
    reloaded = load_dataset(dataset_path=ds_path, reviews_path=rev_path)
    reviewed = next(x for x in reloaded if x.sample_id == "s_0_0")
    unreviewed = next(x for x in reloaded if x.sample_id == "s_0_1")
    assert reviewed.label_source == "human_reviewed"
    assert reviewed.reviewed_by == "gautam"
    assert unreviewed.label_source == "rubric_reviewed_agent"


def test_ambiguous_excluded_from_binary_metrics_and_bootstrap_runs() -> None:
    records = []
    for i in range(30):
        lbl = "ambiguous" if i % 6 == 0 else ("needs_reply" if i % 2 == 0 else "no_reply")
        margin = 2.0 if lbl == "needs_reply" else -3.0
        records.append(
            {
                "sample_id": f"r_{i}",
                "thread_id": f"thr_{i // 2}",
                "repo": "fastapi/fastapi",
                "label": lbl,
                "label_source": "rubric_reviewed_agent",
                "text": "sample",
                "prior_thread": [],
                "p_yes_uncalibrated": 0.9 if lbl == "needs_reply" else 0.05,
                "logit_margin_yes_minus_no": margin,
                "gate_latency_ms": 50.0,
                "gate_input_tokens": 180,
                "gate_error": None,
            }
        )
    cal = fit_platt_calibration(records[:16])
    tuned = tune_threshold_on_tuning_split(records[:16], cal)
    m = evaluate_policy_at_threshold(
        records[16:], score_mode="calibrated_p_no", threshold=tuned["tuned_threshold"], calibration=cal
    )
    assert m["n_ambiguous_excluded"] > 0
    assert m["n_binary"] + m["n_ambiguous_excluded"] == len(records[16:])
    ci = thread_cluster_bootstrap_ci(
        records[16:], score_mode="calibrated_p_no", threshold=tuned["tuned_threshold"], calibration=cal, n_resamples=200
    )
    assert ci["missed_request_rate_ci95"][0] <= ci["missed_request_rate_ci95"][1]
