"""Run Task 3 real local MLX memory isolation + deterministic test double baselines."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import FIXTURES_DIR, MEMORY_DATA_DIR
from backend.flight_recorder.schema import load_fixture
from backend.incident import (
    SYNTHETIC_MEMORIES_CLEAN_CONTROL,
    SYNTHETIC_MEMORIES_INTERACTING_PAIR,
    SYNTHETIC_MEMORIES_SINGLE_CAUSE,
)
from backend.memory_debugger.isolator import run_memory_debugger, save_memory_report
from backend.demo_model import MemorySensitiveDouble


def main() -> None:
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")

    print("=== [1/2] Task 3 Real Local MLX Memory Debugger ===", flush=True)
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
            f"1-min={rep.observed_1_minimal} full={rep.full_control.fail_count}/{rep.full_control.repetitions}fail "
            f"empty={rep.empty_control.pass_count}/{rep.empty_control.repetitions}pass "
            f"fresh={rep.fresh_trials_executed} cached={rep.cache_hits} "
            f"({time.perf_counter() - t0:.1f}s) -> {p.name}",
            flush=True,
        )

    print("\n=== [2/2] Task 3 Deterministic Test Doubles ===", flush=True)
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


if __name__ == "__main__":
    main()
