"""Run all live local MLX benchmarks (Task 2 pilot + 537-reply full benchmark, Task 3 real MLX + deterministic doubles)."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import FIXTURES_DIR, MEMORY_DATA_DIR, SLACK_DATA_DIR
from backend.flight_recorder.schema import load_fixture
from backend.incident import (
    SYNTHETIC_MEMORIES_CLEAN_CONTROL,
    SYNTHETIC_MEMORIES_INTERACTING_PAIR,
    SYNTHETIC_MEMORIES_SINGLE_CAUSE,
)
from backend.memory_debugger.isolator import run_memory_debugger, save_memory_report
from backend.slack_benchmark.runner import run_slack_benchmark
from backend.demo_model import MemorySensitiveDouble


async def main() -> None:
    t_start = time.perf_counter()

    # 1. Task 2 Pilot (61 replies) first
    print("=== [1/4] Task 2 Slack Routing Pilot (61 replies, real MLX + Agno reply_not_needed) ===", flush=True)
    pilot_rep = await run_slack_benchmark(
        splits_filter=["pilot"],
        resume_cache=True,
        downstream_sample_count=4,
        report_path=SLACK_DATA_DIR / "slack_pilot_report.json",
    )
    print(
        f"Pilot done: scored={pilot_rep['counts']['total_scored']} "
        f"(newly={pilot_rep['counts']['newly_scored_this_run']}) | verdict={pilot_rep['verdict']}",
        flush=True,
    )

    # 2. Task 2 Full Benchmark (537 replies across pilot/tuning/locked_test + 10 downstream counterfactuals)
    print("\n=== [2/4] Task 2 Full Benchmark (537 public replies, real MLX + Agno reply_not_needed) ===", flush=True)
    full_rep = await run_slack_benchmark(
        splits_filter=None,
        resume_cache=True,
        downstream_sample_count=10,
    )
    print(
        f"Full Slack benchmark done: total={full_rep['counts']['total_scored']} "
        f"(tuning={full_rep['counts']['tuning']}, locked_test={full_rep['counts']['locked_test']}) "
        f"| verdict={full_rep['verdict']}",
        flush=True,
    )
    for k, pol in full_rep["locked_test_policies"].items():
        print(
            f"  {k}: missed={pol['fn_missed_requests']}/{pol['n_needs_reply']} ({pol['missed_request_rate']:.1%}), "
            f"unnecessary={pol['fp_unnecessary_calls']}/{pol['n_no_reply']} ({pol['unnecessary_call_rate']:.1%}), "
            f"mean_gate_ms={pol['gate_overhead']['mean_latency_ms']}",
            flush=True,
        )

    # 3. Task 3 Real Local MLX Memory Debugger (single_cause + clean_control + interacting_pair)
    print("\n=== [3/4] Task 3 Real Local MLX Memory Debugger (real Agno UserMemoryStore + isolated SQLite) ===", flush=True)
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    for scen, pool, budget in [
        ("single_cause", SYNTHETIC_MEMORIES_SINGLE_CAUSE, 32),
        ("clean_control", SYNTHETIC_MEMORIES_CLEAN_CONTROL, 16),
        ("interacting_pair", SYNTHETIC_MEMORIES_INTERACTING_PAIR, 44),
    ]:
        t0 = time.perf_counter()
        rep = run_memory_debugger(
            scenario_id=scen,
            fixture=fixture,
            memories_pool=pool,
            control_repetitions=5,
            trial_budget=budget,
            base_seed=42,
            temperature=0.0,
            execution_backend="real_mlx_local",
            cache_file=MEMORY_DATA_DIR / f"trial_cache_{scen}.json",
        )
        p = save_memory_report(rep)
        print(
            f"  Real MLX [{scen}]: status={rep.status} suspects={rep.suspect_ids} "
            f"1-min={rep.observed_1_minimal} fresh={rep.fresh_trials_executed} cached={rep.cache_hits} "
            f"({time.perf_counter() - t0:.1f}s) -> {p.name}",
            flush=True,
        )

    # 4. Task 3 Clearly-Labeled Deterministic Test Double baselines (including noisy_control)
    print("\n=== [4/4] Task 3 Deterministic Test Doubles (for UI comparison & noisy_control) ===", flush=True)
    for scen, pool, mode in [
        ("single_cause", SYNTHETIC_MEMORIES_SINGLE_CAUSE, "single_cause"),
        ("interacting_pair", SYNTHETIC_MEMORIES_INTERACTING_PAIR, "interacting_pair"),
        ("clean_control", SYNTHETIC_MEMORIES_CLEAN_CONTROL, "single_cause"),
        ("noisy_control", SYNTHETIC_MEMORIES_SINGLE_CAUSE, "noisy"),
    ]:
        rep = run_memory_debugger(
            scenario_id=scen,
            fixture=fixture,
            memories_pool=pool,
            control_repetitions=5,
            trial_budget=60,
            base_seed=42,
            model_factory=lambda s, t, m=mode: MemorySensitiveDouble(seed=s, mode=m),
            execution_backend="deterministic_test_double",
            model_id="deterministic-mem-double",
            model_revision="test-v1",
        )
        p = save_memory_report(rep)
        print(f"  Double [{scen}]: status={rep.status} suspects={rep.suspect_ids} -> {p.name}", flush=True)

    print(f"\nALL BENCHMARKS COMPLETE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
