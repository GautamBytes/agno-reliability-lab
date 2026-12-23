"""FastAPI integration tests covering health, shared incident, all 3 workflows, downloads, failure paths, and reset."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.main import app


client = TestClient(app)


def test_health_and_shared_incident() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["agno_version"] == "3.3.5"
    assert body["artifacts"]["task1_fixture_ready"] is True

    inc = client.get("/api/incident")
    assert inc.status_code == 200
    assert inc.json()["incident"]["followup_message"]["text"] == "Thanks, but production still fails."
    assert len(inc.json()["memories_single_cause"]) == 16


def test_task1_flight_recorder_endpoints_and_portable_downloads() -> None:
    fx = client.get("/api/flight-recorder/fixture")
    assert fx.status_code == 200
    assert fx.json()["fixture"]["schema_version"] == "1.0.0"

    pb = client.post("/api/flight-recorder/playback")
    assert pb.status_code == 200
    assert "without instantiating Agno Agent" in pb.json()["playback_description"]

    reg_pass = client.post("/api/flight-recorder/regress", json={"mutate_v3_to_v2": False})
    assert reg_pass.status_code == 200
    assert reg_pass.json()["report"]["passed"] is True

    reg_fail = client.post("/api/flight-recorder/regress", json={"mutate_v3_to_v2": True})
    assert reg_fail.status_code == 200
    rep = reg_fail.json()["report"]
    assert rep["passed"] is False
    assert rep["first_mismatch"]["kind"] == "argument_mismatch"
    assert rep["halted_before_final_answer"] is True
    assert rep["actual_final_content"] is None
    assert rep["final_answer_identical"] is None
    assert rep["override_final_content_matches_expected"] is True
    assert rep["model_calls_verified"] == 1

    dl_fx = client.get("/api/flight-recorder/export/fixture")
    assert dl_fx.status_code == 200
    assert dl_fx.headers["content-type"].startswith("application/json")

    dl_py = client.get("/api/flight-recorder/export/pytest")
    assert dl_py.status_code == 200
    assert "/Users/" not in dl_py.text
    assert 'Path(__file__).resolve().parent / "webhook_v3.replay.json"' in dl_py.text


def test_task2_views_and_review_error_path_and_task3_and_reset() -> None:
    base_rep = client.get("/api/slack/report?view=baseline")
    assert base_rep.status_code == 200
    assert base_rep.json()["is_immutable_baseline"] is True

    rev_rep = client.get("/api/slack/report?view=reviewed")
    assert rev_rep.status_code == 200
    assert rev_rep.json()["view_mode"] == "reviewed"

    bad_rev = client.post(
        "/api/slack/review",
        json={"sample_id": "nonexistent_id", "label": "no_reply", "rationale": "test", "reviewer": "qa"},
    )
    assert bad_rev.status_code == 404

    mem_run = client.post(
        "/api/memory/run",
        json={"scenario": "single_cause", "mode": "deterministic_double", "controls": 3, "budget": 44},
    )
    assert mem_run.status_code == 200
    assert mem_run.json()["report"]["suspect_ids"] == ["M09"]
    assert mem_run.json()["report"]["live_memories_deleted"] == 0

    mem_trial = client.post(
        "/api/memory/trial",
        json={"scenario": "single_cause", "subset_ids": ["M01", "M02"], "mode": "deterministic_double"},
    )
    assert mem_trial.status_code == 200
    assert mem_trial.json()["trial"]["outcome"] == "pass"

    res = client.post("/api/reset")
    assert res.status_code == 200
    assert res.json()["status"] == "reset_complete"
