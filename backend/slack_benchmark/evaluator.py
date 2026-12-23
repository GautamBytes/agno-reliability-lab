"""Policy evaluation, threshold tuning (strictly on tuning split), temperature scaling, and thread-clustered bootstrap CIs."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ez = math.exp(x)
    return ez / (1.0 + ez)


def fit_platt_calibration(
    tuning_records: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Fit 1D logistic calibration P(no_reply) = sigmoid(a * (-logit_margin_yes_minus_no) + b) on tuning split only.

    Uses simple deterministic Newton/gradient descent with L2 regularization (no heavy external ML dependency).
    """
    binary = [r for r in tuning_records if r["label"] in ("needs_reply", "no_reply") and not r.get("gate_error")]
    if len(binary) < 6:
        return {"slope_a": 1.0, "intercept_b": 0.0, "n_fit": len(binary)}

    # Feature x = logp_no - logp_yes (higher means model prefers NO / skip)
    xs = np.array([-float(r["logit_margin_yes_minus_no"]) for r in binary], dtype=np.float64)
    ys = np.array([1.0 if r["label"] == "no_reply" else 0.0 for r in binary], dtype=np.float64)

    a = 0.25
    b = 0.0
    reg = 1e-2
    lr = 0.05
    for _ in range(800):
        z = np.clip(a * xs + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - ys
        grad_a = float(np.mean(err * xs) + reg * a)
        grad_b = float(np.mean(err) + reg * b)
        a -= lr * grad_a
        b -= lr * grad_b
        # Keep monotonic orientation (higher logp_no - logp_yes -> higher P(no_reply))
        if a < 0.01:
            a = 0.01

    return {"slope_a": round(float(a), 6), "intercept_b": round(float(b), 6), "n_fit": len(binary)}


def calibrated_p_no_reply(record: Dict[str, Any], cal: Dict[str, float]) -> float:
    x = -float(record["logit_margin_yes_minus_no"])
    return _sigmoid(cal["slope_a"] * x + cal["intercept_b"])


def evaluate_policy_at_threshold(
    records: List[Dict[str, Any]],
    *,
    score_mode: Literal["always_run", "raw_p_no", "calibrated_p_no"],
    threshold: float,
    calibration: Optional[Dict[str, float]] = None,
    miss_penalty: float = 5.0,
) -> Dict[str, Any]:
    """Compute exact confusion counts, rates, gate overhead, and error lists on binary-labeled records.

    Ambiguous records are counted separately and NEVER mixed into binary denominators.
    """
    binary = [r for r in records if r["label"] in ("needs_reply", "no_reply")]
    ambiguous = [r for r in records if r["label"] == "ambiguous"]

    tp_reply = 0  # needs_reply & agent woke (correct)
    fn_missed = 0  # needs_reply & skipped (MISSED REQUEST — bad!)
    tn_skipped = 0  # no_reply & skipped (AVOIDED RUN — good!)
    fp_unnecessary = 0  # no_reply & agent woke (UNNECESSARY CALL)
    gate_errors = 0

    gate_latencies: List[float] = []
    gate_tokens: List[int] = []
    errors: List[Dict[str, Any]] = []

    for r in binary:
        is_error = bool(r.get("gate_error"))
        if is_error:
            gate_errors += 1

        if score_mode == "always_run":
            skipped = False
            score_used = 0.0
        elif is_error:
            # Mirrors Agno's fail-open guarantee in reply_not_needed: any error wakes the agent
            skipped = False
            score_used = 0.0
        elif score_mode == "raw_p_no":
            score_used = round(1.0 - float(r["p_yes_uncalibrated"]), 6)
            skipped = score_used >= threshold
        else:
            assert calibration is not None
            score_used = round(calibrated_p_no_reply(r, calibration), 6)
            skipped = score_used >= threshold

        if score_mode != "always_run":
            gate_latencies.append(float(r.get("gate_latency_ms", 0.0)))
            gate_tokens.append(int(r.get("gate_input_tokens", 0)))

        true_label = r["label"]
        if true_label == "needs_reply":
            if skipped:
                fn_missed += 1
                errors.append(
                    {
                        "sample_id": r["sample_id"],
                        "thread_id": r["thread_id"],
                        "repo": r["repo"],
                        "error_type": "missed_request",
                        "true_label": true_label,
                        "predicted_action": "skip",
                        "score_used": score_used,
                        "raw_p_no_uncalibrated": round(1.0 - float(r["p_yes_uncalibrated"]), 6),
                        "logit_margin_yes_minus_no": round(float(r["logit_margin_yes_minus_no"]), 4),
                        "text": r["text"],
                        "prior_thread": r.get("prior_thread", []),
                        "label_source": r.get("label_source", "rubric_reviewed_agent"),
                    }
                )
            else:
                tp_reply += 1
        else:  # no_reply
            if skipped:
                tn_skipped += 1
            else:
                fp_unnecessary += 1
                errors.append(
                    {
                        "sample_id": r["sample_id"],
                        "thread_id": r["thread_id"],
                        "repo": r["repo"],
                        "error_type": "unnecessary_call",
                        "true_label": true_label,
                        "predicted_action": "wake_agent",
                        "score_used": score_used,
                        "raw_p_no_uncalibrated": round(1.0 - float(r["p_yes_uncalibrated"]), 6),
                        "logit_margin_yes_minus_no": round(float(r["logit_margin_yes_minus_no"]), 4),
                        "text": r["text"],
                        "prior_thread": r.get("prior_thread", []),
                        "label_source": r.get("label_source", "rubric_reviewed_agent"),
                    }
                )

    n_needs = tp_reply + fn_missed
    n_no = tn_skipped + fp_unnecessary
    n_binary = len(binary)
    missed_rate = (fn_missed / n_needs) if n_needs else 0.0
    unnecessary_rate = (fp_unnecessary / n_no) if n_no else 0.0
    avoided_rate = (tn_skipped / n_no) if n_no else 0.0
    weighted_loss = ((miss_penalty * fn_missed) + fp_unnecessary) / max(1, n_binary)

    return {
        "score_mode": score_mode,
        "threshold": round(threshold, 4),
        "n_binary": n_binary,
        "n_ambiguous_excluded": len(ambiguous),
        "n_needs_reply": n_needs,
        "n_no_reply": n_no,
        "tp_reply": tp_reply,
        "fn_missed_requests": fn_missed,
        "tn_avoided_calls": tn_skipped,
        "fp_unnecessary_calls": fp_unnecessary,
        "missed_request_rate": round(missed_rate, 4),
        "unnecessary_call_rate": round(unnecessary_rate, 4),
        "avoided_no_reply_rate": round(avoided_rate, 4),
        "weighted_loss_5x_miss": round(weighted_loss, 4),
        "gate_error_fallbacks": gate_errors,
        "gate_overhead": {
            "mean_latency_ms": round(float(np.mean(gate_latencies)), 2) if gate_latencies else 0.0,
            "p50_latency_ms": round(float(np.percentile(gate_latencies, 50)), 2) if gate_latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(gate_latencies, 95)), 2) if gate_latencies else 0.0,
            "mean_input_tokens": round(float(np.mean(gate_tokens)), 1) if gate_tokens else 0.0,
            "total_gate_tokens": int(sum(gate_tokens)),
        },
        "errors": errors,
    }


def tune_threshold_on_tuning_split(
    tuning_records: List[Dict[str, Any]],
    calibration: Dict[str, float],
    miss_penalty: float = 5.0,
) -> Dict[str, Any]:
    """Select the calibrated no-reply threshold minimizing asymmetric cost strictly on the tuning split."""
    best_t = 0.90
    best_loss = float("inf")
    best_metrics: Dict[str, Any] = {}
    grid = [round(x / 100.0, 2) for x in range(10, 100, 2)] + [0.95, 0.97, 0.99]

    for t in grid:
        m = evaluate_policy_at_threshold(
            tuning_records,
            score_mode="calibrated_p_no",
            threshold=t,
            calibration=calibration,
            miss_penalty=miss_penalty,
        )
        # Tie-break toward higher threshold (fewer missed requests)
        if m["weighted_loss_5x_miss"] < best_loss - 1e-9 or (
            abs(m["weighted_loss_5x_miss"] - best_loss) <= 1e-9 and t > best_t
        ):
            best_loss = m["weighted_loss_5x_miss"]
            best_t = t
            best_metrics = m

    return {
        "tuned_threshold": best_t,
        "miss_penalty_weight": miss_penalty,
        "tuning_split_metrics": {k: v for k, v in best_metrics.items() if k != "errors"},
    }


def thread_cluster_bootstrap_ci(
    records: List[Dict[str, Any]],
    *,
    score_mode: Literal["always_run", "raw_p_no", "calibrated_p_no"],
    threshold: float,
    calibration: Optional[Dict[str, float]] = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute 95% confidence intervals by resampling WHOLE THREADS (never individual comments)."""
    binary = [r for r in records if r["label"] in ("needs_reply", "no_reply")]
    by_thread: Dict[str, List[Dict[str, Any]]] = {}
    for r in binary:
        by_thread.setdefault(r["thread_id"], []).append(r)

    thread_keys = sorted(by_thread.keys())
    if len(thread_keys) < 2:
        return {
            "n_threads": len(thread_keys),
            "n_resamples": 0,
            "missed_request_rate_ci95": [0.0, 0.0],
            "unnecessary_call_rate_ci95": [0.0, 0.0],
            "avoided_no_reply_rate_ci95": [0.0, 0.0],
        }

    # Precompute per-thread counts so 1000 resamples take < 15ms
    thread_stats: List[Tuple[int, int, int, int]] = []  # (fn, n_needs, fp, n_no)
    for tid in thread_keys:
        fn = n_needs = fp = n_no = 0
        for r in by_thread[tid]:
            is_err = bool(r.get("gate_error"))
            if score_mode == "always_run" or is_err:
                skipped = False
            elif score_mode == "raw_p_no":
                skipped = round(1.0 - float(r["p_yes_uncalibrated"]), 6) >= threshold
            else:
                assert calibration is not None
                skipped = round(calibrated_p_no_reply(r, calibration), 6) >= threshold

            if r["label"] == "needs_reply":
                n_needs += 1
                if skipped:
                    fn += 1
            else:
                n_no += 1
                if not skipped:
                    fp += 1
        thread_stats.append((fn, n_needs, fp, n_no))

    arr = np.array(thread_stats, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_t = len(thread_keys)
    idx = rng.integers(0, n_t, size=(n_resamples, n_t))
    sampled = arr[idx].sum(axis=1)  # shape (n_resamples, 4)

    fn_rates = np.where(sampled[:, 1] > 0, sampled[:, 0] / np.maximum(sampled[:, 1], 1.0), 0.0)
    fp_rates = np.where(sampled[:, 3] > 0, sampled[:, 2] / np.maximum(sampled[:, 3], 1.0), 0.0)
    avoided_rates = 1.0 - fp_rates

    return {
        "n_threads": n_t,
        "n_resamples": n_resamples,
        "missed_request_rate_ci95": [
            round(float(np.percentile(fn_rates, 2.5)), 4),
            round(float(np.percentile(fn_rates, 97.5)), 4),
        ],
        "unnecessary_call_rate_ci95": [
            round(float(np.percentile(fp_rates, 2.5)), 4),
            round(float(np.percentile(fp_rates, 97.5)), 4),
        ],
        "avoided_no_reply_rate_ci95": [
            round(float(np.percentile(avoided_rates, 2.5)), 4),
            round(float(np.percentile(avoided_rates, 97.5)), 4),
        ],
    }


def build_threshold_sweep(
    locked_test_records: List[Dict[str, Any]],
    calibration: Dict[str, float],
    score_mode: Literal["raw_p_no", "calibrated_p_no"] = "calibrated_p_no",
) -> List[Dict[str, Any]]:
    """Precompute threshold sweep points (0.05..0.99) linked directly to measured locked_test records."""
    thresholds = [round(x / 100.0, 2) for x in range(5, 100, 5)] + [0.90, 0.92, 0.95, 0.98, 0.99]
    thresholds = sorted(set(thresholds))
    curve: List[Dict[str, Any]] = []
    for t in thresholds:
        m = evaluate_policy_at_threshold(
            locked_test_records,
            score_mode=score_mode,
            threshold=t,
            calibration=calibration,
        )
        curve.append(
            {
                "threshold": t,
                "fn_missed_requests": m["fn_missed_requests"],
                "fp_unnecessary_calls": m["fp_unnecessary_calls"],
                "tn_avoided_calls": m["tn_avoided_calls"],
                "tp_reply": m["tp_reply"],
                "missed_request_rate": m["missed_request_rate"],
                "unnecessary_call_rate": m["unnecessary_call_rate"],
                "avoided_no_reply_rate": m["avoided_no_reply_rate"],
                "weighted_loss_5x_miss": m["weighted_loss_5x_miss"],
            }
        )
    return curve
