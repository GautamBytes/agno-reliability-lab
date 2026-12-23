"""Standalone CLI for Task 2: Agno Slack routing benchmark & reviewer workflow.

Usage:
  .venv/bin/python -m backend.slack_benchmark.cli collect --target 440
  .venv/bin/python -m backend.slack_benchmark.cli run --pilot-only
  .venv/bin/python -m backend.slack_benchmark.cli run
  .venv/bin/python -m backend.slack_benchmark.cli review --limit 10 --reviewer gautam
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from backend.slack_benchmark.dataset import (
    assign_whole_thread_splits,
    fetch_public_oss_support_replies,
    load_dataset,
    save_dataset,
    save_human_review,
)
from backend.slack_benchmark.runner import run_slack_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Agno Reliability Lab — Task 2 Slack Routing Benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Collect & anonymize public OSS support replies and lock whole-thread splits.")
    p_col.add_argument("--target", type=int, default=440)
    p_col.add_argument("--pages-per-repo", type=int, default=4)

    p_run = sub.add_parser("run", help="Run real Agno reply_not_needed benchmark via local MLX DecisionModel.")
    p_run.add_argument("--pilot-only", action="store_true")
    p_run.add_argument("--no-cache", action="store_true")
    p_run.add_argument("--downstream-samples", type=int, default=10)

    p_rev = sub.add_parser("review", help="Interactive prior-context-only human reviewer CLI.")
    p_rev.add_argument("--limit", type=int, default=10)
    p_rev.add_argument("--reviewer", type=str, default="local_reviewer")
    p_rev.add_argument("--split", type=str, default="pilot")

    args = parser.parse_args()

    if args.cmd == "collect":
        samples, stats = fetch_public_oss_support_replies(
            target_count=args.target,
            max_pages_per_repo=args.pages_per_repo,
        )
        split_samples, manifest = assign_whole_thread_splits(samples, pilot_target=60)
        save_dataset(split_samples, manifest, fetch_stats=stats)
        print(json.dumps({"manifest": manifest, "fetch_stats": stats}, indent=2))
        return 0

    if args.cmd == "run":
        splits = ["pilot"] if args.pilot_only else None
        report = asyncio.run(
            run_slack_benchmark(
                splits_filter=splits,
                resume_cache=not args.no_cache,
                downstream_sample_count=args.downstream_samples,
            )
        )
        summary = {
            "counts": report["counts"],
            "verdict": report["verdict"],
            "paired_incident_demo": [
                {
                    "case_id": p["case_id"],
                    "text": p["text"],
                    "stock_0_90_skipped": p["stock_0_90_skipped"],
                    "raw_p_no": p["p_no_uncalibrated"],
                    "calibrated_p_no": p["calibrated_p_no_reply"],
                    "tuned_skipped": p["tuned_policy_skipped"],
                }
                for p in report["paired_incident_demo"]
            ],
            "locked_test_policies": {
                k: {kk: vv for kk, vv in v.items() if kk != "errors"}
                for k, v in report["locked_test_policies"].items()
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "review":
        samples = [s for s in load_dataset() if s.split == args.split and s.label_source != "human_reviewed"]
        reviewed = 0
        for s in samples[: args.limit]:
            print("\n" + "=" * 72)
            print(f"Sample: {s.sample_id} | Repo: {s.repo} ({s.license}) | Split: {s.split}")
            print("PRIOR CONTEXT ONLY:")
            for turn in s.prior_thread:
                print(f"  [{turn.speaker}]: {turn.text}")
            print(f"\nNEW MESSAGE [{s.speaker}]:\n  {s.text}")
            print(f"\nCurrent rubric suggestion ({s.label_source}): {s.label} — {s.label_rationale}")
            choice = input("Assign [y=needs_reply / n=no_reply / a=ambiguous / s=skip / q=quit]: ").strip().lower()
            if choice == "q":
                break
            mapping = {"y": "needs_reply", "n": "no_reply", "a": "ambiguous"}
            if choice in mapping:
                note = input("Short rationale (optional): ").strip()
                save_human_review(s.sample_id, mapping[choice], note or s.label_rationale, reviewer=args.reviewer)  # type: ignore[arg-type]
                reviewed += 1
        print(f"Saved {reviewed} human-reviewed labels.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
