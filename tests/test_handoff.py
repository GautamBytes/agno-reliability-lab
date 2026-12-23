import json
from pathlib import Path
from fastapi.testclient import TestClient
from backend.api import main

client = TestClient(main.app)


def test_reviewer_can_reach_every_held_out_label():
    ids = []
    for start in range(0, 312, 25):
        page = client.get("/api/slack/review-queue", params={"split": "locked_test", "limit": 25, "offset": start}).json()
        assert page["total_matching"] == 312
        ids.extend(row["sample_id"] for row in page["items"])
    assert len(ids) == len(set(ids)) == 312
    assert client.get("/api/slack/review-queue?offset=-1").status_code == 422


def test_saved_memory_result_cannot_claim_reduction_when_all_items_remain():
    data = client.post("/api/memory/run", json={"scenario": "single_cause", "mode": "recorded"}).json()["report"]
    assert len(data["suspect_ids"]) == len(data["memory_catalog"]) == 16
    assert data["status"] == "no_smaller_subset"


def test_controls_are_distinct_from_general_search():
    result = client.get("/api/memory/controls").json()
    assert len(result["controls"]) == 5
    assert [row["subset_size"] for row in result["controls"]] == [16,15,1,0,16]
    assert result["controls"][0]["injected_chars"] == result["controls"][-1]["injected_chars"]


def test_reports_use_measured_counts():
    report = client.get("/api/slack/report?view=baseline").json()
    raw = (main.SLACK_DATA_DIR / "raw_gate_measurements.jsonl").read_text().splitlines()
    held = [r for r in map(json.loads,raw) if r["split"] == "locked_test"]
    needs = [r for r in held if r["label"] == "needs_reply"]
    stock = report["locked_test_policies"]["stock_0_90"]
    assert stock["fn_missed_requests"] == sum(r["stock_0_90_skipped"] for r in needs)
    assert stock["n_needs_reply"] == len(needs)
    assert stock["n_ambiguous_excluded"] == sum(r["label"] == "ambiguous" for r in held)


def test_recorded_results_match_raw_observations():
    from scripts.evidence_summary import render
    assert (Path(__file__).resolve().parents[1] / "RESULTS.md").read_text() == render()
