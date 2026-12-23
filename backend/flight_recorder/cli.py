"""Standalone CLI for Task 1: Agent Flight Recorder.

Usage:
  .venv/bin/python -m backend.flight_recorder.cli record --out data/fixtures/webhook_v3_live.replay.json
  .venv/bin/python -m backend.flight_recorder.cli playback --fixture data/fixtures/webhook_v3_live.replay.json
  .venv/bin/python -m backend.flight_recorder.cli regress --fixture data/fixtures/webhook_v3_live.replay.json [--mutate-v3-to-v2]
  .venv/bin/python -m backend.flight_recorder.cli export-pytest --fixture data/fixtures/webhook_v3_live.replay.json --out data/fixtures/test_webhook_v3_generated.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from backend.config import FIXTURES_DIR
from backend.flight_recorder.playback import playback_fixture
from backend.flight_recorder.recorder import arecord_agent_run, record_agent_run
from backend.flight_recorder.regression import (
    arun_regression,
    export_pytest_case,
    mutate_frames_v3_to_v2,
    run_regression,
)
from backend.flight_recorder.schema import load_fixture, save_fixture
from backend.incident import INCIDENT_ID, INCIDENT_USER_ID, SHARED_INCIDENT, make_diagnostic_tools
from backend.mlx_runtime import LocalMLXModel


def main() -> int:
    parser = argparse.ArgumentParser(description="Agno Reliability Lab — Task 1 Flight Recorder CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record a live non-streaming Agno Agent run with local MLX.")
    p_rec.add_argument("--out", type=Path, default=FIXTURES_DIR / "webhook_v3_live.replay.json")
    p_rec.add_argument("--async-mode", action="store_true")
    p_rec.add_argument("--seed", type=int, default=42)

    p_play = sub.add_parser("playback", help="Run strictly inert offline passive playback.")
    p_play.add_argument("--fixture", type=Path, required=True)

    p_reg = sub.add_parser("regress", help="Re-execute Agno orchestration against deterministic doubles.")
    p_reg.add_argument("--fixture", type=Path, required=True)
    p_reg.add_argument("--async-mode", action="store_true")
    p_reg.add_argument("--mutate-v3-to-v2", action="store_true")

    p_exp = sub.add_parser("export-pytest", help="Export a standalone runnable pytest case.")
    p_exp.add_argument("--fixture", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()

    if args.cmd == "record":
        model = LocalMLXModel(temperature=0.0, seed=args.seed, max_tokens=450)
        tools = make_diagnostic_tools()
        instructions = [
            "You are a developer support engineer troubleshooting a webhook v3 migration.",
            "Always call all three diagnostic tools before giving your final JSON answer.",
            "Output ONLY a valid JSON object with keys: recommended_api_version, signature_header, signature_mode, retry_policy, action_summary, evidence_sources.",
        ]
        if args.async_mode:
            _, fixture = asyncio.run(
                arecord_agent_run(
                    model=model,
                    tools=tools,
                    prompt=SHARED_INCIDENT["agent_prompt"],
                    instructions=instructions,
                    agent_id="webhook-support-agent",
                    user_id=INCIDENT_USER_ID,
                    incident_id=INCIDENT_ID,
                )
            )
        else:
            _, fixture = record_agent_run(
                model=model,
                tools=tools,
                prompt=SHARED_INCIDENT["agent_prompt"],
                instructions=instructions,
                agent_id="webhook-support-agent",
                user_id=INCIDENT_USER_ID,
                incident_id=INCIDENT_ID,
            )
        save_fixture(fixture, args.out)
        print(
            json.dumps(
                {
                    "saved_to": str(args.out),
                    "model_calls": len(fixture.model_calls),
                    "tool_calls": len(fixture.tool_calls),
                    "terminal_status": fixture.terminal.status,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "playback":
        res = playback_fixture(args.fixture)
        print(json.dumps(res.model_dump(mode="json"), indent=2))
        return 0

    if args.cmd == "regress":
        fixture = load_fixture(args.fixture)
        override = mutate_frames_v3_to_v2(fixture) if args.mutate_v3_to_v2 else None
        if override is not None and override == fixture.model_calls:
            parser.error("This recording has no v3 lookup to mutate.")
        report = (
            asyncio.run(arun_regression(fixture, override_model_frames=override))
            if args.async_mode or fixture.metadata.execution_mode == 'async'
            else run_regression(fixture, override_model_frames=override)
        )
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return 0 if report.passed else 1

    if args.cmd == "export-pytest":
        fixture = load_fixture(args.fixture)
        if fixture.terminal.status != "COMPLETED" or not fixture.model_calls:
            parser.error("Export requires a completed recording with at least one model response.")
        if args.fixture.resolve() == args.out.resolve():
            parser.error("The pytest output and fixture must be different files.")
        code = export_pytest_case(args.fixture)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sibling = args.out.parent / args.fixture.name
        if sibling.resolve() == args.out.resolve():
            parser.error("Choose a different name for the pytest output.")
        if sibling.resolve() != args.fixture.resolve():
            if sibling.exists():
                if sibling.read_bytes() != args.fixture.read_bytes():
                    parser.error(f"A different fixture already exists at {sibling}.")
            else:
                with sibling.open("xb") as f:
                    f.write(args.fixture.read_bytes())
        args.out.write_text(code, encoding="utf-8")
        print(f"Wrote pytest case to {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
