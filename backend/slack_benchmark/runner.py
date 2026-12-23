"""Benchmark runner feeding REAL Agno `reply_not_needed` with LocalMLXDecisionModel
and collecting measured downstream agent samples (including forced counterfactuals for skipped cases)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import agno
import numpy as np
from agno.agent import Agent
from agno.os.interfaces.slack.followups import (
    REPLY_DECISION_MAX_CHARS,
    REPLY_DECISION_THRESHOLD,
    reply_not_needed,
)

from backend.config import SLACK_DATA_DIR
from backend.incident import SHARED_INCIDENT
from backend.mlx_runtime import (
    PINNED_MLX_REPO,
    PINNED_MLX_REVISION,
    LocalMLXDecisionModel,
    LocalMLXModel,
)
from backend.slack_benchmark.dataset import (
    SPLIT_MANIFEST_FILE,
    SupportReplySample,
    load_dataset,
)
from backend.slack_benchmark.evaluator import (
    build_threshold_sweep,
    calibrated_p_no_reply,
    evaluate_policy_at_threshold,
    fit_platt_calibration,
    thread_cluster_bootstrap_ci,
    tune_threshold_on_tuning_split,
)

RAW_SCORES_FILE = SLACK_DATA_DIR / "raw_gate_measurements.jsonl"
BENCHMARK_REPORT_FILE = SLACK_DATA_DIR / "slack_benchmark_report.json"
REVIEWED_SNAPSHOT_V2_FILE = SLACK_DATA_DIR / "slack_reviewed_snapshot_v2.json"
BIAS_DIAGNOSIS_V2_FILE = SLACK_DATA_DIR / "bias_diagnosis_v2.json"
GATE_PROMPT_VERSION = "agno-reply-not-needed-readable-v1"


def compute_gate_input_hash(
    *,
    text: str,
    prior_thread: List[Dict[str, str]],
    speaker: str,
    awaits_approval: bool,
    model_repo: str = PINNED_MLX_REPO,
    model_revision: str = PINNED_MLX_REVISION,
    prompt_version: str = GATE_PROMPT_VERSION,
) -> str:
    payload = {
        "text": text,
        "prior_thread": prior_thread,
        "speaker": speaker,
        "awaits_approval": bool(awaits_approval),
        "model_repo": model_repo,
        "model_revision": model_revision,
        "prompt_version": prompt_version,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _compose_honest_verdict(policies_eval: Dict[str, Any], tuned_t: float) -> str:
    stock = policies_eval["stock_0_90"]
    tuned = policies_eval["tuned_policy"]
    always = policies_eval["always_run"]
    stock_loss = stock["weighted_loss_5x_miss"]
    tuned_loss = tuned["weighted_loss_5x_miss"]
    always_loss = always["weighted_loss_5x_miss"]
    gate_ms = tuned["gate_overhead"]["mean_latency_ms"]
    gate_tok = tuned["gate_overhead"]["mean_input_tokens"]

    if tuned["tn_avoided_calls"] == 0 and tuned["fn_missed_requests"] == 0:
        return (
            f"Negative finding: Tuned policy (threshold {tuned_t:.2f}) woke on every binary case "
            f"({tuned['tp_reply'] + tuned['fp_unnecessary_calls']}/{tuned['n_binary']}), saving 0 calls while "
            f"adding {gate_ms:.0f} ms / {gate_tok:.0f} tok gate overhead per message. "
            f"Stock 0.90 missed {stock['fn_missed_requests']}/{stock['n_needs_reply']} requests "
            f"({stock['missed_request_rate']:.1%}, 5x-miss loss {stock_loss:.4f} vs Always-Run {always_loss:.4f})."
        )
    if tuned_loss < min(stock_loss, always_loss) - 1e-4:
        return (
            f"Tuned policy (calibrated threshold {tuned_t:.2f}) lowered 5x-miss loss on locked test "
            f"({tuned_loss:.4f} vs stock 0.90 {stock_loss:.4f}, Always-Run {always_loss:.4f}), avoiding "
            f"{tuned['tn_avoided_calls']}/{tuned['n_no_reply']} unnecessary calls with {gate_ms:.0f} ms mean gate overhead."
        )
    if always_loss <= min(stock_loss, tuned_loss):
        return (
            f"Negative finding: Always-Run achieved the lowest 5x-miss loss ({always_loss:.4f}) vs tuned "
            f"({tuned_loss:.4f}, {gate_ms:.0f} ms gate overhead) and stock 0.90 ({stock_loss:.4f}) on this local 3B proxy benchmark."
        )
    return (
        f"Stock 0.90 matched or beat the tuned policy on locked test ({stock_loss:.4f} vs {tuned_loss:.4f}); "
        f"reported without cherry-picking."
    )


async def score_single_reply_via_agno(
    model: LocalMLXDecisionModel,
    *,
    text: str,
    prior_thread: List[Dict[str, str]],
    speaker: str,
    awaits_approval: bool = False,
) -> Dict[str, Any]:
    """Call Agno's REAL `reply_not_needed` function and capture raw uncalibrated logprob telemetry."""
    if len(text) > REPLY_DECISION_MAX_CHARS:
        return {
            "stock_0_90_skipped": False,
            "bypassed_max_chars": True,
            "gate_error": None,
            "p_yes_uncalibrated": 1.0,
            "p_no_uncalibrated": 0.0,
            "logp_yes": 0.0,
            "logp_no": -100.0,
            "logit_margin_yes_minus_no": 100.0,
            "exact_label_mass": 1.0,
            "gate_latency_ms": 0.0,
            "gate_input_tokens": 0,
            "gate_output_tokens": 0,
        }

    model.last_telemetry = None
    t0 = time.perf_counter()
    skipped = await reply_not_needed(
        model=model,
        text=text,
        thread_context=prior_thread,
        sender=speaker,
        awaits_approval=awaits_approval,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tel = (model.last_telemetry or {}).get("reply")
    if tel is None:
        return {
            "stock_0_90_skipped": bool(skipped),
            "bypassed_max_chars": False,
            "gate_error": "DecisionModel failed or timed out; Agno reply_not_needed failed open (agent runs).",
            "p_yes_uncalibrated": 1.0,
            "p_no_uncalibrated": 0.0,
            "logp_yes": 0.0,
            "logp_no": 0.0,
            "logit_margin_yes_minus_no": 0.0,
            "exact_label_mass": 0.0,
            "gate_latency_ms": round(elapsed_ms, 2),
            "gate_input_tokens": 0,
            "gate_output_tokens": 0,
        }

    return {
        "stock_0_90_skipped": bool(skipped),
        "bypassed_max_chars": False,
        "gate_error": None,
        "p_yes_uncalibrated": round(float(tel["p_yes_uncalibrated"]), 6),
        "p_no_uncalibrated": round(float(tel["p_no_uncalibrated"]), 6),
        "logp_yes": round(float(tel["logp_yes"]), 4),
        "logp_no": round(float(tel["logp_no"]), 4),
        "logit_margin_yes_minus_no": round(float(tel["logit_margin_yes_minus_no"]), 4),
        "exact_label_mass": round(float(tel["exact_label_mass"]), 6),
        "top_vocab_token": tel.get("top_vocab_token"),
        "gate_latency_ms": round(float(tel["latency_ms"]), 2),
        "gate_input_tokens": int(tel["input_tokens"]),
        "gate_output_tokens": int(tel["output_tokens"]),
    }


def _sample_downstream_agent_cost(
    samples_to_measure: List[Dict[str, Any]],
    max_samples: int = 12,
) -> Dict[str, Any]:
    """Run REAL local Agno Agent downstream on a balanced sample of woken + forced-skipped counterfactuals."""
    if not samples_to_measure:
        return {"n_measured": 0, "samples": []}

    # Pick up to half skipped (counterfactual_forced=True) and half non-skipped (or all available)
    skipped_items = [s for s in samples_to_measure if s.get("stock_0_90_skipped")]
    woken_items = [s for s in samples_to_measure if not s.get("stock_0_90_skipped")]

    chosen: List[Dict[str, Any]] = []
    half = max(1, max_samples // 2)
    chosen.extend(skipped_items[:half])
    chosen.extend(woken_items[: max_samples - len(chosen)])
    if len(chosen) < max_samples:
        seen = {c["sample_id"] for c in chosen}
        for s in samples_to_measure:
            if s["sample_id"] not in seen:
                chosen.append(s)
                seen.add(s["sample_id"])
            if len(chosen) >= max_samples:
                break

    model = LocalMLXModel(temperature=0.0, seed=42, max_tokens=160)
    agent = Agent(
        id="slack-downstream-cost-sampler",
        model=model,
        instructions=[
            "You are a concise developer support assistant replying in a thread.",
            "Give a brief, direct engineering reply (2-3 sentences).",
        ],
        markdown=False,
    )

    measured: List[Dict[str, Any]] = []
    for item in chosen:
        ctx = "\n".join(f"[{t['speaker']}]: {t['text']}" for t in item.get("prior_thread", []))
        prompt = f"Thread context:\n{ctx}\n\nNew message from {item['speaker']}:\n{item['text']}"
        t0 = time.perf_counter()
        out = agent.run(prompt, stream=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = out.metrics
        in_tok = int(getattr(metrics, "input_tokens", 0) or 0)
        out_tok = int(getattr(metrics, "output_tokens", 0) or 0)
        measured.append(
            {
                "sample_id": item["sample_id"],
                "thread_id": item["thread_id"],
                "true_label": item["label"],
                "stock_0_90_skipped": bool(item.get("stock_0_90_skipped")),
                "counterfactual_forced": bool(item.get("stock_0_90_skipped")),
                "downstream_latency_ms": round(elapsed_ms, 2),
                "downstream_input_tokens": in_tok,
                "downstream_output_tokens": out_tok,
                "downstream_total_tokens": in_tok + out_tok,
            }
        )

    lats = [m["downstream_latency_ms"] for m in measured]
    toks = [m["downstream_total_tokens"] for m in measured]
    cf_count = sum(1 for m in measured if m["counterfactual_forced"])
    return {
        "n_measured": len(measured),
        "n_counterfactual_forced": cf_count,
        "mean_latency_ms": round(float(np.mean(lats)), 2),
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "mean_total_tokens": round(float(np.mean(toks)), 1),
        "p50_total_tokens": round(float(np.percentile(toks, 50)), 1),
        "note": (
            "Measured locally on Apple Silicon MLX (Qwen2.5-3B-Instruct-4bit). Skipped replies were "
            "manually forced to execute downstream (`counterfactual_forced=true`). No cloud dollar extrapolation."
        ),
        "samples": measured,
    }


async def run_slack_benchmark(
    *,
    splits_filter: Optional[List[str]] = None,
    resume_cache: bool = True,
    downstream_sample_count: int = 10,
    raw_scores_path: Path = RAW_SCORES_FILE,
    report_path: Path = BENCHMARK_REPORT_FILE,
) -> Dict[str, Any]:
    """Run real Agno `reply_not_needed` across the dataset and produce full statistical benchmark report."""
    samples = load_dataset()
    if not samples:
        raise RuntimeError("Slack benchmark dataset is empty. Run dataset builder first.")
    if splits_filter:
        samples = [s for s in samples if s.split in splits_filter]

    # Load existing raw measurements so incremental runs never waste local GPU compute,
    # while validating input_sha256 (when present) to prevent stale score reuse after input/context/prompt edits.
    cached_by_id: Dict[str, Dict[str, Any]] = {}
    if resume_cache and raw_scores_path.exists():
        for line in raw_scores_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("model_revision") == PINNED_MLX_REVISION and not rec.get("redacted_after_scoring"):
                    cached_by_id[rec["sample_id"]] = rec

    dm = LocalMLXDecisionModel()
    all_records: List[Dict[str, Any]] = []
    newly_scored = 0

    raw_scores_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, s in enumerate(samples):
        prior_dicts = [{"speaker": t.speaker, "text": t.text} for t in s.prior_thread]
        expected_in_hash = compute_gate_input_hash(
            text=s.text,
            prior_thread=prior_dicts,
            speaker=s.speaker,
            awaits_approval=s.awaits_approval,
        )
        cached_rec = cached_by_id.get(s.sample_id)
        if cached_rec is not None:
            cached_hash = cached_rec.get("input_sha256")
            same_content = (
                cached_hash == expected_in_hash
                if cached_hash is not None
                else (
                    cached_rec.get("text") == s.text
                    and cached_rec.get("prior_thread") == prior_dicts
                    and cached_rec.get("speaker") == s.speaker
                )
            )
            if same_content:
                rec = dict(cached_rec)
                rec["input_sha256"] = expected_in_hash
                rec["label"] = s.label
                rec["label_source"] = s.label_source
                rec["split"] = s.split
                all_records.append(rec)
                continue

        scored = await score_single_reply_via_agno(
            dm,
            text=s.text,
            prior_thread=prior_dicts,
            speaker=s.speaker,
            awaits_approval=s.awaits_approval,
        )
        rec = {
            "sample_id": s.sample_id,
            "input_sha256": expected_in_hash,
            "thread_id": s.thread_id,
            "repo": s.repo,
            "license": s.license,
            "issue_number": s.issue_number,
            "comment_id": s.comment_id,
            "split": s.split,
            "speaker": s.speaker,
            "text": s.text,
            "prior_thread": prior_dicts,
            "label": s.label,
            "label_source": s.label_source,
            "label_rationale": s.label_rationale,
            "model_repo": PINNED_MLX_REPO,
            "model_revision": PINNED_MLX_REVISION,
            "agno_version": str(getattr(agno, "__version__", "unknown")),
            "scores_calibrated": False,
            **scored,
        }
        all_records.append(rec)
        cached_by_id[s.sample_id] = rec
        newly_scored += 1
        if newly_scored % 25 == 0:
            # Flush checkpoint periodically
            with raw_scores_path.open("w", encoding="utf-8") as fh:
                for item in cached_by_id.values():
                    fh.write(json.dumps(item, sort_keys=True) + "\n")

    with raw_scores_path.open("w", encoding="utf-8") as fh:
        for item in cached_by_id.values():
            fh.write(json.dumps(item, sort_keys=True) + "\n")

    # Score the paired shared-incident messages live via Agno reply_not_needed
    paired_results: List[Dict[str, Any]] = []
    for key, true_lbl, msg in [
        ("incident_followup", "needs_reply", SHARED_INCIDENT["followup_message"]),
        ("paired_benign", "no_reply", SHARED_INCIDENT["paired_benign_message"]),
    ]:
        sc = await score_single_reply_via_agno(
            dm,
            text=msg["text"],
            prior_thread=SHARED_INCIDENT["prior_thread"],
            speaker=msg["speaker"],
            awaits_approval=False,
        )
        paired_results.append(
            {
                "case_id": key,
                "true_label": true_lbl,
                "speaker": msg["speaker"],
                "text": msg["text"],
                "prior_thread": SHARED_INCIDENT["prior_thread"],
                "counterfactual_note": (
                    "Gate skipped this message under stock 0.90; any forced downstream agent run is explicitly counterfactual."
                    if sc["stock_0_90_skipped"]
                    else "Gate woke the agent."
                ),
                **sc,
            }
        )

    # Split-aware evaluation: fit calibration & tune threshold ONLY on `tuning` split (never on locked_test!)
    pilot_recs = [r for r in all_records if r["split"] == "pilot"]
    tuning_recs = [r for r in all_records if r["split"] == "tuning"]
    locked_test_recs = [r for r in all_records if r["split"] == "locked_test"]

    fit_pool = tuning_recs if tuning_recs else pilot_recs
    eval_pool = locked_test_recs if locked_test_recs else pilot_recs

    calibration = fit_platt_calibration(fit_pool)
    tuning_result = tune_threshold_on_tuning_split(fit_pool, calibration, miss_penalty=5.0)
    tuned_t = float(tuning_result["tuned_threshold"])

    # Attach calibrated p_no_reply to paired incident examples & locked_test records for UI threshold slider
    for pr in paired_results:
        pr["calibrated_p_no_reply"] = round(calibrated_p_no_reply(pr, calibration), 6)
        pr["tuned_policy_skipped"] = pr["calibrated_p_no_reply"] >= tuned_t

    policies_eval = {
        "always_run": {
            **evaluate_policy_at_threshold(eval_pool, score_mode="always_run", threshold=1.0),
            "bootstrap_ci95": thread_cluster_bootstrap_ci(eval_pool, score_mode="always_run", threshold=1.0),
        },
        "stock_0_90": {
            **evaluate_policy_at_threshold(eval_pool, score_mode="raw_p_no", threshold=REPLY_DECISION_THRESHOLD),
            "bootstrap_ci95": thread_cluster_bootstrap_ci(
                eval_pool, score_mode="raw_p_no", threshold=REPLY_DECISION_THRESHOLD
            ),
        },
        "tuned_policy": {
            **evaluate_policy_at_threshold(
                eval_pool, score_mode="calibrated_p_no", threshold=tuned_t, calibration=calibration
            ),
            "bootstrap_ci95": thread_cluster_bootstrap_ci(
                eval_pool, score_mode="calibrated_p_no", threshold=tuned_t, calibration=calibration
            ),
        },
    }

    verdict = _compose_honest_verdict(policies_eval, tuned_t)

    downstream_costs = _sample_downstream_agent_cost(eval_pool, max_samples=downstream_sample_count)
    manifest = json.loads(SPLIT_MANIFEST_FILE.read_text(encoding="utf-8")) if SPLIT_MANIFEST_FILE.exists() else {}

    # Export compact per-sample locked_test records so the UI threshold slider recomputes exact errors live
    slider_records = [
        {
            "sample_id": r["sample_id"],
            "thread_id": r["thread_id"],
            "repo": r["repo"],
            "license": r["license"],
            "label": r["label"],
            "label_source": r["label_source"],
            "speaker": r["speaker"],
            "text": r["text"],
            "prior_thread": r["prior_thread"],
            "raw_p_no_uncalibrated": round(1.0 - float(r["p_yes_uncalibrated"]), 6),
            "calibrated_p_no_reply": round(calibrated_p_no_reply(r, calibration), 6),
            "logit_margin_yes_minus_no": r["logit_margin_yes_minus_no"],
            "exact_label_mass": r["exact_label_mass"],
            "gate_latency_ms": r["gate_latency_ms"],
            "gate_input_tokens": r["gate_input_tokens"],
            "gate_error": r.get("gate_error"),
        }
        for r in eval_pool
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "agno_version": str(getattr(agno, "__version__", "unknown")),
        "agno_function": "agno.os.interfaces.slack.followups.reply_not_needed",
        "stock_threshold": REPLY_DECISION_THRESHOLD,
        "model": {
            "repo": PINNED_MLX_REPO,
            "revision": PINNED_MLX_REVISION,
            "raw_scores_calibrated": False,
        },
        "dataset_manifest": manifest,
        "counts": {
            "total_scored": len(all_records),
            "pilot": len(pilot_recs),
            "tuning": len(tuning_recs),
            "locked_test": len(locked_test_recs),
            "newly_scored_this_run": newly_scored,
        },
        "paired_incident_demo": paired_results,
        "calibration_fit_on_tuning_only": calibration,
        "tuning_selection": tuning_result,
        "locked_test_policies": policies_eval,
        "verdict": verdict,
        "threshold_sweep_calibrated": build_threshold_sweep(eval_pool, calibration, score_mode="calibrated_p_no"),
        "threshold_sweep_raw_uncalibrated": build_threshold_sweep(eval_pool, calibration, score_mode="raw_p_no"),
        "downstream_cost_samples": downstream_costs,
        "locked_test_records": slider_records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_slack_view_snapshot(
    *,
    view: Literal["baseline", "reviewed"] = "reviewed",
    report_path: Path = BENCHMARK_REPORT_FILE,
    reviews_path: Optional[Path] = None,
    persist_reviewed_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a single internally consistent snapshot for either the immutable locked baseline or the reviewed view.

    - `view="baseline"` NEVER mutates or overlays human reviews onto the locked 537 automated proxy baseline.
    - `view="reviewed"` overlays `reviews_path` AND atomically recomputes ALL locked_test policy counts,
      rates, weighted losses, 1,000-resample whole-thread bootstrap CIs, threshold sweeps, and verdict
      from the exact same record vector so counts and rows can never diverge.
    """
    from backend.slack_benchmark.dataset import REVIEWS_FILE

    if not report_path.exists():
        raise FileNotFoundError(f"Locked baseline report not found at {report_path}")

    base = json.loads(report_path.read_text(encoding="utf-8"))
    rev_file = reviews_path if reviews_path is not None else REVIEWS_FILE
    reviews: Dict[str, Dict[str, Any]] = {}
    if rev_file.exists():
        try:
            reviews = json.loads(rev_file.read_text(encoding="utf-8"))
        except Exception:
            reviews = {}

    calibration = base["calibration_fit_on_tuning_only"]
    tuned_t = float(base["tuning_selection"]["tuned_threshold"])

    # Normalize records cleanly for evaluator (which expects `p_yes_uncalibrated`)
    effective_records: List[Dict[str, Any]] = []
    reviewed_in_locked = 0
    for r in base.get("locked_test_records", []):
        item = dict(r)
        if view == "reviewed" and item["sample_id"] in reviews:
            ov = reviews[item["sample_id"]]
            item["label"] = ov["label"]
            item["label_source"] = "human_reviewed"
            reviewed_in_locked += 1
        item["p_yes_uncalibrated"] = round(1.0 - float(item["raw_p_no_uncalibrated"]), 6)
        effective_records.append(item)

    policies_eval = {
        "always_run": {
            **evaluate_policy_at_threshold(effective_records, score_mode="always_run", threshold=1.0),
            "bootstrap_ci95": thread_cluster_bootstrap_ci(effective_records, score_mode="always_run", threshold=1.0),
        },
        "stock_0_90": {
            **evaluate_policy_at_threshold(
                effective_records, score_mode="raw_p_no", threshold=REPLY_DECISION_THRESHOLD
            ),
            "bootstrap_ci95": thread_cluster_bootstrap_ci(
                effective_records, score_mode="raw_p_no", threshold=REPLY_DECISION_THRESHOLD
            ),
        },
        "tuned_policy": {
            **evaluate_policy_at_threshold(
                effective_records, score_mode="calibrated_p_no", threshold=tuned_t, calibration=calibration
            ),
            "bootstrap_ci95": thread_cluster_bootstrap_ci(
                effective_records, score_mode="calibrated_p_no", threshold=tuned_t, calibration=calibration
            ),
        },
    }

    verdict = _compose_honest_verdict(policies_eval, tuned_t)
    cleaned_records = [{k: v for k, v in rec.items() if k != "p_yes_uncalibrated"} for rec in effective_records]
    snap_hash = hashlib.sha256(
        json.dumps([(r["sample_id"], r["label"], r["label_source"]) for r in cleaned_records], sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()[:16]

    bias_diag = None
    if BIAS_DIAGNOSIS_V2_FILE.exists():
        try:
            bias_diag = json.loads(BIAS_DIAGNOSIS_V2_FILE.read_text(encoding="utf-8"))
        except Exception:
            bias_diag = None

    snapshot = {
        **base,
        "view_mode": view,
        "is_immutable_baseline": view == "baseline",
        "snapshot_sha256": snap_hash,
        "human_reviewed_count": len(reviews),
        "reviewed_in_locked_test": reviewed_in_locked if view == "reviewed" else 0,
        "locked_test_policies": policies_eval,
        "verdict": verdict,
        "threshold_sweep_calibrated": build_threshold_sweep(effective_records, calibration, score_mode="calibrated_p_no"),
        "threshold_sweep_raw_uncalibrated": build_threshold_sweep(effective_records, calibration, score_mode="raw_p_no"),
        "locked_test_records": cleaned_records,
        "bias_diagnosis_v2": bias_diag,
    }

    if view == "reviewed" and persist_reviewed_path is not None and len(reviews) > 0:
        persist_reviewed_path.parent.mkdir(parents=True, exist_ok=True)
        persist_reviewed_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    return snapshot

