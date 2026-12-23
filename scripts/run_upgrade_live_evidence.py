"""Run all v2 live MLX evidence without modifying original v1 benchmark artifacts:
1) Task 2 controlled YES/NO prior bias diagnosis on TUNING split (4 arms including Llama-3.2-1B-Instruct-4bit).
2) Task 3 real local MLX LOO + repeated removal/reintroduction + solo + length-matched neutral replacement.
3) Task 3 v2 deterministic test double baselines.
"""

from __future__ import annotations

import json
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
from backend.slack_benchmark.bias_diagnosis import run_tuning_bias_diagnosis
from backend.demo_model import MemorySensitiveDouble


def main() -> None:
    t_all = time.perf_counter()

    # 1. Task 2 Tuning-Split YES/NO Bias Diagnosis (4 arms incl. Llama-3.2-1B-Instruct-4bit)
    print("=== [1/3] Task 2 Tuning-Split YES/NO Prior Bias Diagnosis (locked_test untouched) ===", flush=True)
    diag = run_tuning_bias_diagnosis(max_per_class=21, include_second_model=True)
    print("Bias diagnosis summary:", diag["summary"], flush=True)
    for arm in diag["arms"]:
        print(
            f"  {arm['arm']:28s} | P(no)={arm['mean_p_no_reply_uncalibrated']:.3f} | "
            f"margin_sep={arm['margin_separation']:+.2f} | AUC={arm['roc_auc_ranking']:.3f} | "
            f"stock090_miss={arm['stock_0_90_missed_requests']}/{arm['n_needs_reply']} | "
            f"avoided={arm['stock_0_90_avoided_calls']}/{arm['n_no_reply']} | {arm['mean_latency_ms']:.0f}ms",
            flush=True,
        )

    # 2. Task 3 Real Local MLX v2 (LOO + repeated removal/reintro + solo + length-matched neutral)
    print("\n=== [2/3] Task 3 Real Local MLX v2 (LOO + Length-Matched Neutral Control) ===", flush=True)
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    t0 = time.perf_counter()
    rep_sc = run_memory_debugger(
        scenario_id="single_cause",
        fixture=fixture,
        memories_pool=SYNTHETIC_MEMORIES_SINGLE_CAUSE,
        control_repetitions=5,
        verify_repetitions=3,
        trial_budget=48,
        base_seed=42,
        temperature=0.0,
        execution_backend="real_mlx_local",
        cache_file=MEMORY_DATA_DIR / "trial_cache_v2_single_cause.json",
    )
    p_sc = save_memory_report(rep_sc, version_suffix="_v2")
    print(
        f"  Real MLX v2 [single_cause]: status={rep_sc.status} suspects={rep_sc.suspect_ids} "
        f"1-min={rep_sc.observed_1_minimal} fresh={rep_sc.fresh_trials_executed} cached={rep_sc.cache_hits} "
        f"({time.perf_counter() - t0:.1f}s) -> {p_sc.name}",
        flush=True,
    )
    if rep_sc.verification:
        v = rep_sc.verification
        lm = v.length_matched_control
        print(
            f"    verif: removal={v.removal_pass_count}/{v.removal_repetitions} pass | "
            f"reintro={v.reintroduction_fail_count}/{v.reintroduction_repetitions} fail | "
            f"solo_fails={v.suspect_only_reproduces_fail} | "
            f"length_matched_neutral={lm.pass_count if lm else 0}/{lm.repetitions if lm else 0} pass",
            flush=True,
        )

    # 3. Task 3 v2 Deterministic Test Doubles (for all 4 scenarios)
    print("\n=== [3/3] Task 3 v2 Deterministic Test Doubles ===", flush=True)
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
            verify_repetitions=3,
            trial_budget=60,
            base_seed=42,
            model_factory=lambda s, t, m=mode: MemorySensitiveDouble(seed=s, mode=m),
            execution_backend="deterministic_test_double",
            model_id="deterministic-mem-double",
            model_revision="test-v2",
        )
        p = save_memory_report(rep, version_suffix="_v2")
        print(f"  Double v2 [{scen}]: status={rep.status} suspects={rep.suspect_ids} 1-min={rep.observed_1_minimal} -> {p.name}", flush=True)

    print(f"\nALL V2 LIVE EVIDENCE COMPLETE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
