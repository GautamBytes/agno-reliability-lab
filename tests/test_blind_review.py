import json
import re
from collections import Counter

import pytest
from pydantic import ValidationError

from backend.slack_benchmark import blind_review as review
from backend.slack_benchmark.dataset import anonymize_body


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    rows = [
        {
            "thread_id": f"thread-{n}", "sample_id": f"id-{n}", "repo": "example",
            "speaker": "user_2", "text": f"</script><img alt='case {n}'>",
            "prior_thread": [{"speaker": "user_1", "text": "prior", "secret": "hidden"}],
            "label": "needs_reply" if n < 25 else "no_reply" if n < 40 else "ambiguous",
            "raw_p_no_uncalibrated": 0.99, "calibrated_p_no_reply": 0.7,
            "gate_error": None,
        }
        for n in range(50)
    ]
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"locked_test_records": rows, "stock_threshold": 0.9,
                                "tuning_selection": {"tuned_threshold": 0.91}}))
    monkeypatch.setattr(review, "BASELINE", path)
    return review.select_cases(rows)


def test_locked_sample_has_distinct_threads_and_stable_strata():
    rows = json.loads(review.BASELINE.read_text())["locked_test_records"]
    sample = review.select_cases(rows)
    assert len({r["thread_id"] for r in sample}) == len(sample) == 50
    assert Counter(r["label"] for r in sample) == {"needs_reply": 28, "no_reply": 3, "ambiguous": 19}
    assert review.select_cases(rows[::-1]) == sample


def test_packet_exposes_only_prior_and_current_turns(synthetic):
    html = review.render_review()
    assert "<img" not in html
    raw = re.search(r'id="data">(.+?)</script>', html)[1]
    for sample in json.loads(raw)["cases"]:
        assert set(sample) == {"prior", "current"}
        assert sample["prior"] == [{"speaker": "user_1", "text": "prior"}]
        assert set(sample["current"]) == {"speaker", "text"}
        assert sample["current"]["text"].startswith("</script>")


def test_no_results_for_missing_answers_or_unconfirmed_review(synthetic):
    sheet = review.Sheet(packet=review._packet(synthetic)["packet"], answers=[None] * 50, self_attested=False)
    assert review.score(sheet)["agreement"] is None
    sheet.answers[3] = "no_reply"
    assert review.score(sheet)["completed"] == 1
    sheet.self_attested = True
    assert review.score(sheet)["agreement"] is None
    sheet.answers = ["needs_reply"] * 50
    sheet.self_attested = False
    assert review.score(sheet)["status"] == "awaiting_attestation"
    sheet.packet = "other"
    with pytest.raises(ValueError, match="different baseline"):
        review.score(sheet)
    with pytest.raises(ValidationError):
        review.Sheet(packet="", answers=["unrecognized"] * 50, self_attested=True)


def test_completed_synthetic_sheet_reports_counts_with_ambiguous_excluded(synthetic):
    answers = [row["label"] for row in synthetic]
    answers[answers.index("needs_reply")] = "ambiguous"
    sheet = review.Sheet(packet=review._packet(synthetic)["packet"], answers=answers, self_attested=True)
    summary = review.score(sheet)
    assert summary["agreement"] == 49 / 50
    assert summary["rubric_rows_reviewer_columns"]["needs_reply"]["ambiguous"] == 1
    assert summary["reviewer_counts"] == {"needs_reply": 24, "no_reply": 15, "ambiguous": 11}
    assert summary["binary_policy_counts"]["stock"]["missed"] == 24
    assert summary["binary_policy_counts"]["always_run"]["unnecessary"] == 15
    assert summary["binary_policy_counts"]["tuned"]["missed"] == 0


def test_anonymizer_sanitizes_paths_ips_and_emails_before_mentions():
    sample = "Trace in /Users/example/src/run.py from 192.0.2.1 or fake@example.org"
    assert anonymize_body(sample, {}) == "Trace in [local-path] from [ip] or [email]"


def test_blind_review_served_with_no_cache():
    from fastapi.testclient import TestClient
    from backend.api.main import app

    response = TestClient(app).get("/api/slack/blind-review")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert response.text == review.render_review()
