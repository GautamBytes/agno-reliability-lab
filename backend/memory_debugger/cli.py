"""Standalone CLI for Task 3: Agent Memory Debugger.

Usage:
  .venv/bin/python -m backend.memory_debugger.cli run --scenario single_cause --fixture data/fixtures/webhook_v3_live.replay.json
  .venv/bin/python -m backend.memory_debugger.cli run --scenario clean_control --fixture data/fixtures/webhook_v3_live.replay.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend.config import FIXTURES_DIR, RUNTIME_DIR
from backend.flight_recorder.schema import load_fixture
from backend.incident import (
    SYNTHETIC_MEMORIES_CLEAN_CONTROL,
    SYNTHETIC_MEMORIES_INTERACTING_PAIR,
    SYNTHETIC_MEMORIES_SINGLE_CAUSE,
)
from backend.memory_debugger.isolator import run_memory_debugger, save_memory_report
from backend.memory_debugger.rollback import ROLLBACK_MEMORIES

SCENARIOS = {
    "rollback": ROLLBACK_MEMORIES,
    "single_cause": SYNTHETIC_MEMORIES_SINGLE_CAUSE,
    "interacting_pair": SYNTHETIC_MEMORIES_INTERACTING_PAIR,
    "clean_control": SYNTHETIC_MEMORIES_CLEAN_CONTROL,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Agno Reliability Lab — Task 3 Memory Regression Debugger CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run isolated Agno UserMemoryStore regression isolation with local MLX.")
    p_run.add_argument("--scenario", choices=list(SCENARIOS.keys()), default="single_cause")
    p_run.add_argument("--fixture", type=Path, default=FIXTURES_DIR / "webhook_v3_live.replay.json")
    p_run.add_argument("--controls", type=int, default=5)
    p_run.add_argument("--budget", type=int, default=48)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--strategy", choices=["loo", "ddmin"])
    p_run.add_argument("--no-cache", action="store_true")

    args = parser.parse_args()
    if args.cmd == "run":
        fixture = load_fixture(args.fixture)
        cache_path = None if args.no_cache else (RUNTIME_DIR / f"trial_cache_{args.scenario}.json")
        report = run_memory_debugger(
            scenario_id=args.scenario,
            fixture=fixture,
            memories_pool=SCENARIOS[args.scenario],
            control_repetitions=args.controls,
            trial_budget=args.budget,
            base_seed=args.seed,
            temperature=args.temperature,
            execution_backend="real_mlx_local",
            cache_file=cache_path,
            search_strategy=args.strategy or ("ddmin" if args.scenario == "rollback" else "loo"),
        )
        out_path = save_memory_report(report, path=RUNTIME_DIR / f"memory_debug_{args.scenario}.json")
        print(
            json.dumps(
                {
                    "saved_to": str(out_path),
                    "scenario_id": report.scenario_id,
                    "status": report.status,
                    "summary": report.summary,
                    "suspect_ids": report.suspect_ids,
                    "observed_1_minimal": report.observed_1_minimal,
                    "fresh_trials_executed": report.fresh_trials_executed,
                    "cache_hits": report.cache_hits,
                },
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
