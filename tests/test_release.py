import json

import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.config import SLACK_DATA_DIR
from backend.public_data import sanitize_text

client = TestClient(app)


def has_identifier(value):
    if isinstance(value, dict):
        return any(has_identifier(v) for v in value.values())
    if isinstance(value, list):
        return any(has_identifier(v) for v in value)
    return isinstance(value, str) and sanitize_text(value) != value


def test_benchmark_copies_are_sanitized_and_keep_case_identity():
    for name in ("slack_benchmark_report.json", "split_manifest.json", "slack_pilot_report.json",
                 "bias_diagnosis_v2.json", "public_support_replies.jsonl", "raw_gate_measurements.jsonl"):
        path = SLACK_DATA_DIR / name
        rows = path.read_text().splitlines() if name.endswith(".jsonl") else [path.read_text()]
        for row in rows:
            # Parse escaped strings before scanning embedded diagnostics.
            if has_identifier(json.loads(row)):
                pytest.fail(f"Unmasked identifier in {name}")
    cases = {row["sample_id"]: row for row in map(json.loads, (SLACK_DATA_DIR / "public_support_replies.jsonl").read_text().splitlines())}
    for row in map(json.loads, (SLACK_DATA_DIR / "raw_gate_measurements.jsonl").read_text().splitlines()):
        source = cases[row["sample_id"]]
        assert row["prior_thread"] == source["prior_thread"]
        assert row["text"] == source["text"]
        assert source["char_length"] == len(source["text"])


def test_mask_handles_paths_and_trailing_punctuation():
    text = r'Rate limit for 192.0.2.1. /Users/example/project /home/test/src C:\Users\demo\source a@example.org'
    assert sanitize_text(text) == "Rate limit for [ip]. [local-path] [local-path] [local-path] [email]"


@pytest.mark.parametrize("ids", [["M01", "M01"], ["bogus"]])
def test_invalid_subsets_rejected_before_any_model_call(ids):
    response = client.post("/api/memory/trial", json={"subset_ids": ids, "mode": "deterministic_double"})
    assert response.status_code == 422


def test_blind_review_route():
    response = client.get("/api/slack/blind-review")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "__PACKET__" not in response.text
    assert "raw_p_no_uncalibrated" not in response.text
    assert "label_rationale" not in response.text


@pytest.mark.parametrize("async_mode", [True, False])
def test_inventory_replays_only_its_own_recording(async_mode):
    url = "/api/flight-recorder/regress?workflow=inventory"
    result = client.post(url, json={"async_mode": async_mode}).json()["report"]
    assert result["passed"] and result["tool_calls_verified"] == 1
    assert "A17" in result["actual_final_content"]
    drift = client.post(url, json={"async_mode": async_mode, "mutate": True}).json()["report"]
    assert drift["first_mismatch"]["field_path"].endswith(".sku")
    assert drift["actual_final_content"] is None and drift["live_tools_executed"] == 0
    assert client.get("/api/flight-recorder/fixture?workflow=unknown").status_code == 422
    assert client.post("/api/flight-recorder/playback").json()["tool_call_count"] == 3


def test_no_model_runtime_keeps_recorded_demos_available(monkeypatch):
    from backend.api import main
    monkeypatch.setattr(main, "find_spec", lambda module: None)
    for path, payload in [
        ("flight-recorder/record", {}),
        ("slack/score-live", {"text": "Still broken"}),
        ("memory/run", {"mode": "live_mlx"}),
        ("memory/trial", {"subset_ids": []}),
    ]:
        assert client.post("/api/" + path, json=payload).status_code == 503
    assert client.post("/api/memory/run", json={"scenario": "rollback"}).status_code == 200
    assert client.post("/api/flight-recorder/playback").status_code == 200


def test_rotation_tracks_content_with_changed_ids():
    from scripts.verify_memory_position import rotated_catalog
    from backend.config import MEMORY_DATA_DIR
    response = client.post("/api/memory/run", json={"scenario": "rollback"}).json()
    original = response["report"]
    rotated = json.loads((MEMORY_DATA_DIR / "rollback_rotated.json").read_text())
    assert all(not m.is_obsolete_seed for m in rotated_catalog())
    assert [(m.id, m.content) for m in rotated_catalog()] == [(m["id"], m["content"]) for m in rotated["memory_catalog"]]
    assert original["suspect_items"][0]["content"] == rotated["suspect_items"][0]["content"]
    assert response["position_check"]["id"] == "M04" and original["suspect_ids"] == ["M09"]
    assert original["model_revision"] == rotated["model_revision"]
    assert original["full_control"]["trials"][0]["seed"] != rotated["full_control"]["trials"][0]["seed"]
    assert rotated["verification"]["removal_pass_count"] == rotated["verification"]["reintroduction_fail_count"] == 3
