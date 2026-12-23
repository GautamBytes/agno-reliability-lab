"""Recount the frozen baseline and check the demo claims against the stored observations."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def memory_row(filename, label):
    result = json.loads((DATA / "memory" / filename).read_text())
    probes = result["search_trace"]
    assert result["execution_backend"] == "real_mlx_local"
    assert result["fresh_trials_executed"] == sum(not p["cached"] for p in probes)
    assert result["cache_hits"] == sum(p["cached"] for p in probes)
    failing = [p for p in probes if p["outcome"] == "fail" and
               (p["phase"] == "control_full_1" or p["phase"].startswith("ddmin_"))]
    path = " → ".join(str(p["subset_size"]) for p in failing)
    check = result["verification"]
    assert result["status"] == "isolated_reproducing_subset" and check["observed_1_minimal"]
    assert failing[-1]["subset_ids"] == result["suspect_ids"]
    assert not any(t["cached"] for t in check["removal_trials"] + check["reintroduction_trials"])
    return (f"| [{label}](data/memory/{filename}) | {path} | {', '.join(result['suspect_ids'])} | "
            f"{check['removal_pass_count']}/{check['removal_repetitions']} | "
            f"{check['reintroduction_fail_count']}/{check['reintroduction_repetitions']} | "
            f"{result['fresh_trials_executed']} | {result['cache_hits']} |")


def render():
    raw = list(map(json.loads, (DATA / "slack/raw_gate_measurements.jsonl").read_text().splitlines()))
    report = json.loads((DATA / "slack/slack_benchmark_report.json").read_text())
    controls = json.loads((DATA / "memory/live_controls_v3.json").read_text())
    threads = {}
    for row in raw:
        assert threads.setdefault(row["thread_id"], row["split"]) == row["split"], "thread crosses splits"
    assert len(set(r["sample_id"] for r in raw)) == len(raw) == report["counts"]["total_scored"]
    for split in ("pilot", "tuning", "locked_test"):
        assert sum(r["split"] == split for r in raw) == report["counts"][split]
    held = [r for r in raw if r["split"] == "locked_test"]
    records = {r["sample_id"]: r for r in report["locked_test_records"]}
    assert len(records) == len(held)
    for row in held:
        record = records[row["sample_id"]]
        assert record["label"] == row["label"] and record["thread_id"] == row["thread_id"]
        assert record["raw_p_no_uncalibrated"] == row["p_no_uncalibrated"]
    binary = [r for r in held if r["label"] != "ambiguous"]
    needs = [r for r in binary if r["label"] == "needs_reply"]
    other = [r for r in binary if r["label"] == "no_reply"]
    assert len(needs) + len(other) == len(binary)
    cutoff = report["tuning_selection"]["tuned_threshold"]
    stock = report["stock_threshold"]
    lines = []
    for key, label, skip in [
        ("stock_0_90", f"Raw {stock:.2f}", lambda r: r["stock_0_90_skipped"]),
        ("tuned_policy", f"Calibrated {cutoff:.2f}", lambda r: records[r["sample_id"]]["calibrated_p_no_reply"] >= cutoff),
        ("always_run", "Always run", lambda r: False),
    ]:
        p = report["locked_test_policies"][key]
        missed = sum(map(skip, needs))
        extra = sum(not skip(r) for r in other)
        assert (missed, extra, len(held)-len(binary)) == (
            p["fn_missed_requests"], p["fp_unnecessary_calls"], p["n_ambiguous_excluded"])
        assert p["threshold"] == {"stock_0_90": stock, "tuned_policy": cutoff, "always_run": 1}[key]
        lines.append(f"| {label} | {missed}/{len(needs)} | {extra}/{len(other)} | {len(other)-extra} |")
    trials = controls["controls"] + controls["confirmations"]
    assert len(trials) == 11 and all(t["cached"] is False for t in trials)
    assert len({t["trial_key"] for t in trials}) == len(trials)
    evidence = [f'| {t["control"]} | {t["seed"]} | {t["recommended_api_version"]} | {t["outcome"]} |' for t in trials]
    return f"""# Recorded results

Generated with `python3 scripts/evidence_summary.py`. The [raw scores](data/slack/raw_gate_measurements.jsonl) and [report](data/slack/slack_benchmark_report.json) cover {len(raw)} public proxy replies from {len(threads)} threads. No thread crosses splits.

## Can we catch a changed lookup?

The [webhook fixture](data/fixtures/webhook_v3_live.replay.json) uses a saved MLX run. The [inventory fixture](data/fixtures/inventory.replay.json) uses a scripted model. The [export check](scripts/verify_portable_download.py) exercises both recordings, including deliberate argument changes, outside the source directory.

## Should the assistant reply?

The locked split contains {len(held)} replies from {len({r['thread_id'] for r in held})} threads. The binary comparison uses {len(binary)} replies from {len({r['thread_id'] for r in binary})} threads and excludes {len(held)-len(binary)} ambiguous labels.

| Policy | Missed requests | Unnecessary calls | Correct skips |
|---|---:|---:|---:|
{chr(10).join(lines)}

We masked paths, email-like strings and network addresses in the shared copies after collection. {sum(bool(r.get('redacted_after_scoring')) for r in raw)} scored rows include masked text or context. Their scores reflect the original input. A new benchmark run will rescore them.

These are rubric labels on public discussions. They have no independent human validation. The calibrated policy matched always running on this split and added a gate call. This finding applies to the local {report['model']['repo']} adapter, with Agno {report['agno_version']}. It does not estimate production Slack performance.

## Does removing one memory change the recommendation?

[Uncached trials](data/memory/live_controls_v3.json) at temperature {controls['temperature']} using model revision `{controls['revision']}`. The expected API version is v3.

| Intervention | Seed | Answer | Result |
|---|---:|---|---|
{chr(10).join(evidence)}

The automated search retained all 16 memories. The targeted experiment above tests M09 in context. M09 alone passed. The neutral replacement matches character length only. Repeated deterministic trials show repeatability and cannot establish a unique cause.

## Can the search find the same note after its ID changes?

For this separate synthetic stress test, we replayed all three webhook diagnostics before the model chose a recovery profile. We supplied a stale deployment exception and judged its recommendation against the current v3 runbook. The [prompt pilots](data/memory/rollback_prompt_pilots.json) show that a broader question passed. We selected the question about whether an exception applies after seeing the pilots.

| Catalog | Failing subset sizes | Note | Removal passed | Restoration failed | Fresh | Reused |
|---|---|---|---:|---:|---:|---:|
{memory_row("memory_debug_rollback_real_mlx_local_v2.json", "Original slots")}
{memory_row("rollback_rotated.json", "Rotated slots")}

[The position check](scripts/verify_memory_position.py) rotates all 16 entries by five places, clears the obsolete-note flags and changes the starting seed from 42 to 201. Each run reused one empty control. The removal and restoration trials ran fresh. This tests whether the search follows the note in this scenario. It does not establish a general detection rate.
"""


if __name__ == "__main__":
    path = ROOT / "RESULTS.md"
    if "--check" in sys.argv:
        if path.read_text() != render():
            raise SystemExit("RESULTS.md is stale")
    else:
        path.write_text(render())
