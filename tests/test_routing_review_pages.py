"""Regression checks for the routing explorer and its review queue."""
from collections import Counter

from fastapi.testclient import TestClient

from backend.api.main import app


def test_every_locked_case_is_reachable_once():
    with TestClient(app) as client:
        baseline = client.get("/api/slack/report?view=baseline").raise_for_status().json()
        expected = {r["sample_id"] for r in baseline["locked_test_records"]}
        observed = []
        for offset in range(0, len(expected), 25):
            response = client.get(
                "/api/slack/review-queue", params={"split": "locked_test", "limit": 25, "offset": offset}
            ).raise_for_status().json()
            assert response["total_matching"] == len(expected)
            assert len(response["items"]) == min(25, len(expected) - offset)
            observed.extend(item["sample_id"] for item in response["items"])
        assert len(observed) == len(expected)
        assert set(observed) == expected
        assert client.get("/api/slack/review-queue?offset=-1").status_code == 422


def test_policy_counts_match_displayed_scores_and_thresholds():
    with TestClient(app) as client:
        for view in ("baseline", "reviewed"):
            snapshot = client.get(f"/api/slack/report?view={view}").raise_for_status().json()
            rows = snapshot["locked_test_records"]
            for name, field in [("stock_0_90", "raw_p_no_uncalibrated"), ("tuned_policy", "calibrated_p_no_reply")]:
                policy = snapshot["locked_test_policies"][name]
                skipped = Counter(
                    r["label"] for r in rows if not r["gate_error"] and r[field] >= policy["threshold"]
                )
                assert skipped["needs_reply"] == policy["fn_missed_requests"]
                assert skipped["no_reply"] == policy["tn_avoided_calls"]
                assert policy["n_binary"] + policy["n_ambiguous_excluded"] == len(rows)
