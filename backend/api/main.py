"""FastAPI server for Agno Reliability Lab.

Serves:
- Shared synthetic webhook v3 incident metadata
- Task 1: Agent Flight Recorder (recorded + live capture, inert playback, deterministic regression, fixture/pytest downloads)
- Task 2: Slack Routing Benchmark (recorded 400+ MLX benchmark, live single-reply Agno reply_not_needed scoring, reviewer workflow)
- Task 3: Agent Memory Debugger (recorded real MLX + deterministic double reports, live subset trials, budgeted delta debugging)
- Built React + TypeScript frontend from frontend/dist
"""

from __future__ import annotations

import json
from importlib.util import find_spec
import platform
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import agno
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import (
    FIXTURES_DIR,
    FRONTEND_DIST_DIR,
    MEMORY_DATA_DIR,
    PINNED_MLX_REPO,
    RUNTIME_DIR,
    SLACK_DATA_DIR,
)
from backend.flight_recorder import (
    arecord_agent_run,
    arun_regression,
    export_pytest_case,
    load_fixture,
    playback_fixture,
    record_agent_run,
    run_regression,
    save_fixture,
)
from backend.api.recordings import RECORDINGS, Workflow
from backend.incident import (
    INCIDENT_ID,
    INCIDENT_USER_ID,
    RUNBOOK_ORACLE,
    SHARED_INCIDENT,
    SYNTHETIC_MEMORIES_CLEAN_CONTROL,
    SYNTHETIC_MEMORIES_INTERACTING_PAIR,
    SYNTHETIC_MEMORIES_SINGLE_CAUSE,
    make_diagnostic_tools,
)
from backend.memory_debugger.isolator import present_memory_report, run_memory_debugger, save_memory_report
from backend.memory_debugger.trial_runner import run_isolated_memory_trial
from backend.mlx_runtime import (
    PINNED_MLX_REVISION,
    LocalMLXDecisionModel,
    LocalMLXModel,
    ensure_pinned_model_manifest,
)
from backend.slack_benchmark.dataset import load_dataset, save_human_review
from backend.slack_benchmark.evaluator import (
    calibrated_p_no_reply,
    evaluate_policy_at_threshold,
)
from backend.slack_benchmark.runner import (
    BENCHMARK_REPORT_FILE,
    REVIEWED_SNAPSHOT_V2_FILE,
    build_slack_view_snapshot,
    score_single_reply_via_agno,
)

DEFAULT_FIXTURE_PATH = FIXTURES_DIR / "webhook_v3_live.replay.json"
ACTIVE_FIXTURE_PATH = RUNTIME_DIR / "active_fixture.replay.json"

app = FastAPI(title="Agno Reliability Lab", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _current_fixture_path(workflow: Workflow = "webhook") -> Path:
    if workflow == "inventory":
        return FIXTURES_DIR / RECORDINGS[workflow].filename
    if ACTIVE_FIXTURE_PATH.exists():
        return ACTIVE_FIXTURE_PATH
    if DEFAULT_FIXTURE_PATH.exists():
        return DEFAULT_FIXTURE_PATH
    raise HTTPException(status_code=404, detail="No recorded fixture found. Run Task 1 CLI record first.")


# ---------------------------------------------------------------------------
# Health & Shared Incident
# ---------------------------------------------------------------------------


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    manifest = ensure_pinned_model_manifest().copy()
    manifest.pop("local_snapshot_path", None)
    return {
        "status": "ok",
        "agno_version": str(getattr(agno, "__version__", "unknown")),
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "model": manifest,
        "artifacts": {
            "task1_fixture_ready": DEFAULT_FIXTURE_PATH.exists(),
            "task2_report_ready": BENCHMARK_REPORT_FILE.exists(),
            "task3_reports_ready": any(MEMORY_DATA_DIR.glob("memory_debug_*.json")),
        },
        "synthetic_demo_notice": "Controlled local synthetic webhook-v3 incident. No paid APIs, no private Slack data.",
    }


@app.get("/api/incident")
def get_shared_incident() -> Dict[str, Any]:
    gate_skipped = None
    if BENCHMARK_REPORT_FILE.is_file():
        report = json.loads(BENCHMARK_REPORT_FILE.read_text(encoding="utf-8"))
        gate_skipped = next((r["stock_0_90_skipped"] for r in report["paired_incident_demo"]
                             if r["case_id"] == "incident_followup"), None)
    return {
        "gate_skipped": gate_skipped,
        "incident": SHARED_INCIDENT,
        "runbook_oracle": RUNBOOK_ORACLE,
        "memories_single_cause": [
            {
                "id": m.id,
                "category": m.category,
                "content": m.content,
                "is_obsolete_seed": m.is_obsolete_seed,
            }
            for m in SYNTHETIC_MEMORIES_SINGLE_CAUSE
        ],
    }


@app.post("/api/reset")
def reset_workbench_state() -> Dict[str, Any]:
    """Clean one-click reset of ephemeral runtime state while keeping permanent benchmark evidence intact."""
    removed: List[str] = []
    if ACTIVE_FIXTURE_PATH.exists():
        ACTIVE_FIXTURE_PATH.unlink()
        removed.append(str(ACTIVE_FIXTURE_PATH.name))
    return {"status": "reset_complete", "removed_runtime_files": removed}


# ---------------------------------------------------------------------------
# Task 1: Agent Flight Recorder
# ---------------------------------------------------------------------------


def _require_local_model() -> None:
    if find_spec("mlx_lm") is None:
        raise HTTPException(status_code=503, detail="Live inference requires MLX on Apple Silicon. Recorded examples remain available.")


class RecordRequest(BaseModel):
    async_mode: bool = False
    is_counterfactual: bool = True
    seed: int = 42


class RegressRequest(BaseModel):
    mutate: bool = False
    mutate_v3_to_v2: bool = False
    async_mode: bool = False


@app.get("/api/flight-recorder/fixture")
def get_flight_fixture(workflow: Workflow = "webhook") -> Dict[str, Any]:
    path = _current_fixture_path(workflow)
    fx = load_fixture(path)
    pb = playback_fixture(fx)
    return {
        "source_mode": "live_session_override" if path == ACTIVE_FIXTURE_PATH else "recorded_artifact",
        "fixture_path": path.name,
        "fixture": fx.model_dump(mode="json"),
        "playback": pb.model_dump(mode="json"),
    }


@app.post("/api/flight-recorder/record")
async def record_live_flight(req: RecordRequest) -> Dict[str, Any]:
    _require_local_model()
    model = LocalMLXModel(temperature=0.0, seed=req.seed, max_tokens=450)
    tools = make_diagnostic_tools()
    instructions = [
        "You are a developer support engineer troubleshooting a webhook v3 migration.",
        "Always call all three diagnostic tools before giving your final JSON answer.",
        "Output ONLY a valid JSON object with keys: recommended_api_version, signature_header, signature_mode, retry_policy, action_summary, evidence_sources.",
    ]
    if req.async_mode:
        _, fx = await arecord_agent_run(
            model=model,
            tools=tools,
            prompt=SHARED_INCIDENT["agent_prompt"],
            instructions=instructions,
            agent_id="webhook-support-agent",
            user_id=INCIDENT_USER_ID,
            incident_id=INCIDENT_ID,
            is_counterfactual=req.is_counterfactual,
        )
    else:
        _, fx = record_agent_run(
            model=model,
            tools=tools,
            prompt=SHARED_INCIDENT["agent_prompt"],
            instructions=instructions,
            agent_id="webhook-support-agent",
            user_id=INCIDENT_USER_ID,
            incident_id=INCIDENT_ID,
            is_counterfactual=req.is_counterfactual,
        )
    save_fixture(fx, ACTIVE_FIXTURE_PATH)
    pb = playback_fixture(fx)
    return {
        "source_mode": "live_local_mlx",
        "fixture_path": ACTIVE_FIXTURE_PATH.name,
        "fixture": fx.model_dump(mode="json"),
        "playback": pb.model_dump(mode="json"),
    }


@app.post("/api/flight-recorder/playback")
def run_passive_playback(workflow: Workflow = "webhook") -> Dict[str, Any]:
    path = _current_fixture_path(workflow)
    pb = playback_fixture(path)
    return pb.model_dump(mode="json")


@app.post("/api/flight-recorder/regress")
async def run_flight_regression(req: RegressRequest, workflow: Workflow = "webhook") -> Dict[str, Any]:
    path = _current_fixture_path(workflow)
    fx = load_fixture(path)
    example = RECORDINGS[workflow]
    try:
        override = example.candidate(fx) if req.mutate or req.mutate_v3_to_v2 else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    report = (
        await arun_regression(fx, override_model_frames=override)
        if req.async_mode
        else run_regression(fx, override_model_frames=override)
    )
    return {
        "mutation_applied": example.mutation if override else "none",
        "report": report.model_dump(mode="json"),
    }


@app.get("/api/flight-recorder/export/fixture")
def download_flight_fixture(workflow: Workflow = "webhook") -> FileResponse:
    path = _current_fixture_path(workflow)
    return FileResponse(path=path, media_type="application/json", filename=RECORDINGS[workflow].filename)


@app.get("/api/flight-recorder/export/pytest")
def download_flight_pytest(workflow: Workflow = "webhook") -> PlainTextResponse:
    example = RECORDINGS[workflow]
    code = export_pytest_case(example.filename)
    return PlainTextResponse(
        content=code,
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="test_{example.stem}_regression.py"'},
    )


# ---------------------------------------------------------------------------
# Task 2: Slack Routing Benchmark
# ---------------------------------------------------------------------------


class SlackScoreLiveRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    speaker: str = "user_dev"
    prior_thread: List[Dict[str, str]] = Field(default_factory=lambda: list(SHARED_INCIDENT["prior_thread"]))
    awaits_approval: bool = False


class HumanReviewRequest(BaseModel):
    sample_id: str
    label: Literal["needs_reply", "no_reply", "ambiguous"]
    rationale: str = ""
    reviewer: str = "local_reviewer"


@app.get("/api/slack/report")
def get_slack_report(view: Literal["baseline", "reviewed"] = Query(default="reviewed")) -> Dict[str, Any]:
    if not BENCHMARK_REPORT_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Slack benchmark report not found yet. Run `python -m backend.slack_benchmark.cli run`.",
        )
    return build_slack_view_snapshot(view=view)


@app.post("/api/slack/score-live")
async def score_slack_live(req: SlackScoreLiveRequest) -> Dict[str, Any]:
    _require_local_model()
    dm = LocalMLXDecisionModel()
    scored = await score_single_reply_via_agno(
        dm,
        text=req.text,
        prior_thread=req.prior_thread,
        speaker=req.speaker,
        awaits_approval=req.awaits_approval,
    )
    cal = {"slope_a": 1.0, "intercept_b": 0.0}
    tuned_t = 0.90
    if BENCHMARK_REPORT_FILE.exists():
        rep = json.loads(BENCHMARK_REPORT_FILE.read_text(encoding="utf-8"))
        cal = rep.get("calibration_fit_on_tuning_only") or cal
        tuned_t = float((rep.get("tuning_selection") or {}).get("tuned_threshold", 0.90))

    fallback = bool(scored["bypassed_max_chars"] or scored["gate_error"])
    cal_p_no = 0.0 if fallback else round(calibrated_p_no_reply(scored, cal), 6)
    return {
        "execution_mode": "live_local_mlx",
        "agno_function": "agno.os.interfaces.slack.followups.reply_not_needed",
        "model_repo": PINNED_MLX_REPO,
        "model_revision": PINNED_MLX_REVISION,
        "text": req.text,
        "raw_scores_uncalibrated": True,
        "calibrated_p_no_reply": cal_p_no,
        "tuned_threshold": tuned_t,
        "tuned_policy_skipped": not fallback and cal_p_no >= tuned_t,
        "counterfactual_required_if_forced": bool(scored["stock_0_90_skipped"]),
        **scored,
    }


@app.get("/api/slack/blind-review", response_class=HTMLResponse)
def blind_review() -> HTMLResponse:
    from backend.slack_benchmark.blind_review import render_review

    return HTMLResponse(render_review(), headers={"Cache-Control": "no-store"})


@app.get("/api/slack/review-queue")
def get_review_queue(
    split: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    only_unreviewed: bool = Query(default=False),
) -> Dict[str, Any]:
    samples = load_dataset()
    if split:
        samples = [s for s in samples if s.split == split]
    if only_unreviewed:
        samples = [s for s in samples if s.label_source != "human_reviewed"]
    return {
        "total_matching": len(samples),
        "items": [s.model_dump(mode="json") for s in samples[offset:offset + limit]],
    }


@app.post("/api/slack/review")
def submit_human_review(req: HumanReviewRequest) -> Dict[str, Any]:
    samples = {s.sample_id: s for s in load_dataset()}
    if req.sample_id not in samples:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id '{req.sample_id}'.")
    saved = save_human_review(
        sample_id=req.sample_id,
        label=req.label,
        rationale=req.rationale,
        reviewer=req.reviewer,
    )
    # Persist updated versioned reviewed snapshot separately without mutating immutable baseline
    snapshot = build_slack_view_snapshot(view="reviewed", persist_reviewed_path=REVIEWED_SNAPSHOT_V2_FILE)
    return {
        "status": "saved",
        "review": saved,
        "reviewed_snapshot_sha256": snapshot["snapshot_sha256"],
        "human_reviewed_count": snapshot["human_reviewed_count"],
    }


# ---------------------------------------------------------------------------
# Task 3: Agent Memory Debugger
# ---------------------------------------------------------------------------


class MemoryRunRequest(BaseModel):
    scenario: Literal["single_cause", "rollback", "interacting_pair", "clean_control", "noisy_control"] = "single_cause"
    mode: Literal["recorded", "live_mlx", "deterministic_double"] = "recorded"
    controls: int = Field(default=3, ge=1, le=5)
    budget: int = Field(default=48, ge=4, le=60)
    seed: int = 42


class MemorySubsetTrialRequest(BaseModel):
    scenario: Literal["single_cause", "rollback", "interacting_pair", "clean_control"] = "single_cause"
    subset_ids: List[str]
    mode: Literal["live_mlx", "deterministic_double"] = "live_mlx"
    seed: int = 42


def _memory_pool_for(scenario: str) -> List[Any]:
    if scenario == "rollback":
        from backend.memory_debugger.rollback import ROLLBACK_MEMORIES

        return ROLLBACK_MEMORIES
    if scenario == "interacting_pair":
        return SYNTHETIC_MEMORIES_INTERACTING_PAIR
    if scenario == "clean_control":
        return SYNTHETIC_MEMORIES_CLEAN_CONTROL
    return SYNTHETIC_MEMORIES_SINGLE_CAUSE


def _make_deterministic_double_factory(scenario: str):
    if scenario == "rollback":
        raise HTTPException(status_code=422, detail="The rollback experiment requires recorded or live inference.")
    from backend.demo_model import MemorySensitiveDouble

    mode = "noisy" if scenario == "noisy_control" else ("interacting_pair" if scenario == "interacting_pair" else "single_cause")
    return lambda seed, temp: MemorySensitiveDouble(seed=seed, mode=mode)


@app.get("/api/memory/controls")
def get_memory_controls() -> Dict[str, Any]:
    for filename in ("live_controls_v3.json", "live_five_controls_v2.json"):
        path = MEMORY_DATA_DIR / filename
        if path.is_file():
            return {**json.loads(path.read_text(encoding="utf-8")), "artifact": filename}
    raise HTTPException(status_code=404, detail="Run scripts/verify_memory_controls.py to record controls.")


@app.get("/api/memory/reports")
def list_memory_reports() -> Dict[str, Any]:
    reports: Dict[str, Any] = {}
    for p in sorted(MEMORY_DATA_DIR.glob("memory_debug_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            key = f"{data['scenario_id']}::{data['execution_backend']}"
            reports[key] = present_memory_report(data)
        except Exception:
            continue
    return {"reports": reports}


def _position_check(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    path = MEMORY_DATA_DIR / "rollback_rotated.json"
    if not path.is_file():
        return None
    rotated = json.loads(path.read_text(encoding="utf-8"))
    check = rotated.get("verification")
    if not check or len(report["suspect_items"]) != 1 or len(rotated["suspect_items"]) != 1:
        return None
    if rotated["suspect_items"][0]["content"] != report["suspect_items"][0]["content"]:
        return None
    return {
        "id": rotated["suspect_ids"][0],
        "fresh": rotated["fresh_trials_executed"],
        "path": [p["subset_size"] for p in rotated["search_trace"]
                 if p["outcome"] == "fail" and
                 (p["phase"] == "control_full_1" or p["phase"].startswith("ddmin_"))],
        "removal_passes": check["removal_pass_count"],
        "removals": check["removal_repetitions"],
        "restoration_failures": check["reintroduction_fail_count"],
        "restorations": check["reintroduction_repetitions"],
    }


@app.post("/api/memory/run")
def run_memory_debug_endpoint(req: MemoryRunRequest) -> Dict[str, Any]:
    if req.mode == "recorded":
        # Prefer v2 artifacts (with LOO + length-matched neutral control), then v1 originals
        candidates = [
            MEMORY_DATA_DIR / f"memory_debug_{req.scenario}_real_mlx_local_v2.json",
            MEMORY_DATA_DIR / f"memory_debug_{req.scenario}_real_mlx_local.json",
            MEMORY_DATA_DIR / f"memory_debug_{req.scenario}_deterministic_test_double_v2.json",
            MEMORY_DATA_DIR / f"memory_debug_{req.scenario}_deterministic_test_double.json",
        ]
        for candidate in candidates:
            if candidate.exists():
                report = present_memory_report(json.loads(candidate.read_text(encoding="utf-8")))
                return {
                    "source_mode": "recorded_artifact",
                    "artifact_file": candidate.name,
                    "position_check": _position_check(report) if req.scenario == "rollback" else None,
                    "report": report,
                }
        raise HTTPException(
            status_code=404,
            detail=f"No recorded report for scenario '{req.scenario}'. Run live or deterministic mode.",
        )

    fixture = load_fixture(_current_fixture_path())
    pool = _memory_pool_for(req.scenario)

    if req.mode == "deterministic_double":
        rep = run_memory_debugger(
            scenario_id=req.scenario,
            fixture=fixture,
            memories_pool=pool,
            control_repetitions=req.controls,
            trial_budget=req.budget,
            base_seed=req.seed,
            model_factory=_make_deterministic_double_factory(req.scenario),
            execution_backend="deterministic_test_double",
            model_id="deterministic-mem-double",
            model_revision="test-v2",
        )
        return {"source_mode": "deterministic_test_double", "report": rep.model_dump(mode="json")}

    _require_local_model()
    # Live results stay separate from the published benchmark snapshots.
    cache_path = MEMORY_DATA_DIR / f"trial_cache_v2_{req.scenario}.json"
    rep = run_memory_debugger(
        scenario_id=req.scenario,
        fixture=fixture,
        memories_pool=pool,
        control_repetitions=req.controls,
        trial_budget=req.budget,
        base_seed=req.seed,
        execution_backend="real_mlx_local",
        cache_file=cache_path,
        search_strategy="ddmin" if req.scenario == "rollback" else "loo",
    )
    save_memory_report(rep, path=RUNTIME_DIR / f"live_{req.scenario}.json")
    return {"source_mode": "live_local_mlx", "report": rep.model_dump(mode="json")}


@app.post("/api/memory/trial")
def run_single_memory_trial_endpoint(req: MemorySubsetTrialRequest) -> Dict[str, Any]:
    fixture = load_fixture(_current_fixture_path())
    pool = _memory_pool_for(req.scenario)
    if len(set(req.subset_ids)) != len(req.subset_ids) or set(req.subset_ids) - {item.id for item in pool}:
        raise HTTPException(status_code=422, detail="Choose unique IDs from the selected memory catalog.")
    if req.mode == "deterministic_double":
        tr = run_isolated_memory_trial(
            scenario_id=req.scenario,
            fixture=fixture,
            memories_pool=pool,
            subset_ids=req.subset_ids,
            seed=req.seed,
            model_factory=_make_deterministic_double_factory(req.scenario),
            execution_backend="deterministic_test_double",
            model_id="deterministic-mem-double",
            model_revision="test-v1",
        )
    else:
        _require_local_model()
        tr = run_isolated_memory_trial(
            scenario_id=req.scenario,
            fixture=fixture,
            memories_pool=pool,
            subset_ids=req.subset_ids,
            seed=req.seed,
            execution_backend="real_mlx_local",
        )
    return {"trial": tr.model_dump(mode="json")}


# ---------------------------------------------------------------------------
# Serve built React frontend if available
# ---------------------------------------------------------------------------

if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
