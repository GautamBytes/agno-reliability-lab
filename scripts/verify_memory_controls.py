"""Re-run the preregistered M09 contrast without reading the subset cache."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import FIXTURES_DIR, MEMORY_DATA_DIR, PINNED_MLX_REPO
from backend.incident import SYNTHETIC_MEMORIES_SINGLE_CAUSE
from backend.flight_recorder.schema import load_fixture
from backend.memory_debugger.trial_runner import (
    fixture_digest, make_length_matched_neutral_item, run_isolated_memory_trial,
)
from backend.mlx_runtime import PINNED_MLX_REVISION


def main():
    fixture = load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json")
    pool = SYNTHETIC_MEMORIES_SINGLE_CAUSE
    ids = [m.id for m in pool]
    retained = [i for i in ids if i != "M09"]
    neutral = [make_length_matched_neutral_item(m) if m.id == "M09" else m for m in pool]
    report = dict(model=PINNED_MLX_REPO, revision=PINNED_MLX_REVISION, seed=42,
                  temperature=0, fixture_digest=fixture_digest(fixture), controls=[], confirmations=[])

    def measure(name, selected, memories, seed):
        trial = run_isolated_memory_trial(scenario_id="single_cause", fixture=fixture,
                   memories_pool=memories, subset_ids=selected, seed=seed, temperature=0.0)
        if trial.cached or trial.outcome not in ("pass", "fail"):
            raise RuntimeError(f"Unusable measurement: {name} {trial.outcome} {trial.error_detail}")
        row = dict(control=name, subset_size=len(selected), seed=seed, outcome=trial.outcome,
                   recommended_api_version=trial.parsed_recommendation["recommended_api_version"],
                   injected_chars=len(trial.injected_user_memory_block), input_tokens=trial.input_tokens,
                   latency_ms=trial.latency_ms, parsed_recommendation=trial.parsed_recommendation,
                   trial_key=trial.trial_key, cached=trial.cached)
        print(name, seed, trial.outcome, row["recommended_api_version"], flush=True)
        return row

    for name, selected, memories in [
        ("full_16", ids, pool), ("other_15_without_M09", retained, pool),
        ("M09_alone", ["M09"], pool), ("empty_0", [], pool),
        ("length_matched_neutral_M09_in_16", ids, neutral),
    ]:
        report["controls"].append(measure(name, selected, memories, 42))
    for seed in [101, 102, 103]:
        for phase, selected in [("remove", retained), ("reintroduce", ids)]:
            row = measure(phase, selected, pool, seed)
            report["confirmations"].append(dict(row, phase=phase))
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    out = MEMORY_DATA_DIR / "live_controls_v3.json"
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    main()
