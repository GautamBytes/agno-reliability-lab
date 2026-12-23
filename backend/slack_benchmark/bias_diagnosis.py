"""Controlled YES/NO prior bias diagnosis on the TUNING split only (never touches locked_test).

Compares four arms on the exact same stratified tuning subset (all tuning `no_reply` + matched `needs_reply`):
1. `qwen3b_stock_yes_no`: baseline Qwen2.5-3B-Instruct-4bit with Agno's YES/NO rubric
2. `qwen3b_swapped_no_yes`: same Qwen2.5-3B model with NO criteria presented first & "Answer NO or YES:"
3. `qwen3b_neutral_reply_skip`: same Qwen2.5-3B model with balanced single-token REPLY/SKIP labels
4. `llama1b_stock_yes_no`: second independent local model family (Llama-3.2-1B-Instruct-4bit) on stock YES/NO
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from agno.os.interfaces.slack.followups import REPLY_DECISION_THRESHOLD, _REPLY_QUESTION, _reply_state

from backend.config import HF_CACHE_DIR, SLACK_DATA_DIR
from backend.mlx_runtime import (
    PINNED_MLX_REPO,
    PINNED_MLX_REVISION,
    _render_state_readable,
    _single_token_id,
    get_mlx_model_and_tokenizer,
)
from backend.slack_benchmark.dataset import load_dataset
from backend.slack_benchmark.runner import BIAS_DIAGNOSIS_V2_FILE, RAW_SCORES_FILE

SECOND_MODEL_REPO = "mlx-community/Llama-3.2-1B-Instruct-4bit"


def _score_two_tokens_with_model(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    pos_label: str,
    neg_label: str,
) -> Dict[str, Any]:
    import mlx.core as mx

    t0 = time.perf_counter()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    pos_id = _single_token_id(tokenizer, pos_label)
    neg_id = _single_token_id(tokenizer, neg_label)

    tokens = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(tokens)
    last_logits = logits[0, -1, :].astype(mx.float32)
    log_probs = last_logits - mx.logsumexp(last_logits, axis=-1, keepdims=True)
    mx.eval(log_probs)

    logp_pos = float(log_probs[pos_id].item())
    logp_neg = float(log_probs[neg_id].item())
    margin = logp_pos - logp_neg
    if margin >= 0:
        p_pos = 1.0 / (1.0 + math.exp(-margin))
    else:
        ez = math.exp(margin)
        p_pos = ez / (1.0 + ez)

    return {
        "logp_pos": round(logp_pos, 4),
        "logp_neg": round(logp_neg, 4),
        "margin_pos_minus_neg": round(margin, 4),
        "p_pos_uncalibrated": round(p_pos, 6),
        "p_neg_uncalibrated": round(1.0 - p_pos, 6),
        "exact_label_mass": round(math.exp(logp_pos) + math.exp(logp_neg), 6),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "input_tokens": len(prompt_ids),
    }


def _build_arm_prompts(state: Dict[str, Any], arm: str) -> Tuple[str, str, str, str]:
    rendered = _render_state_readable(state)
    q = _REPLY_QUESTION
    if arm == "swapped_no_yes":
        sys_p = (
            "You classify whether an AI assistant should reply to a new untagged message in a thread. "
            "Output ONLY a single uppercase token: NO or YES."
        )
        usr_p = "\n".join(
            [
                f"Task (reply): {q.instructions}",
                f"- Answer NO if: {q.no}",
                f"- Answer YES if: {q.yes}",
                "",
                rendered,
                "",
                "Should the assistant reply to the new message? Answer NO or YES:",
            ]
        )
        return sys_p, usr_p, "YES", "NO"

    if arm == "neutral_a_b":
        sys_p = (
            "Classify an untagged thread follow-up as A or B. "
            "Weigh both options equally. Output ONLY a single uppercase letter: A or B."
        )
        usr_p = "\n".join(
            [
                f"Context rule: {q.instructions}",
                f"- Output A (reply needed) when: {q.yes}",
                f"- Output B (no reply needed) when: {q.no}",
                "",
                rendered,
                "",
                "Label (A or B):",
            ]
        )
        return sys_p, usr_p, "A", "B"

    # stock_yes_no
    sys_p = (
        "You classify whether an AI assistant should reply to a new untagged message in a thread. "
        "Output ONLY a single uppercase token: YES or NO."
    )
    usr_p = "\n".join(
        [
            f"Task (reply): {q.instructions}",
            f"- Answer YES if: {q.yes}",
            f"- Answer NO if: {q.no}",
            "",
            rendered,
            "",
            "Should the assistant reply to the new message? Answer YES or NO:",
        ]
    )
    return sys_p, usr_p, "YES", "NO"


def _summarize_arm(name: str, model_repo: str, model_rev: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    needs = [r for r in rows if r["label"] == "needs_reply"]
    no_rep = [r for r in rows if r["label"] == "no_reply"]
    fn_stock = sum(1 for r in needs if r["p_neg_uncalibrated"] >= REPLY_DECISION_THRESHOLD)
    fp_stock = sum(1 for r in no_rep if r["p_neg_uncalibrated"] < REPLY_DECISION_THRESHOLD)
    tn_stock = sum(1 for r in no_rep if r["p_neg_uncalibrated"] >= REPLY_DECISION_THRESHOLD)

    # Exact ROC-AUC on margin (pos - neg) to measure pure ranking separability independent of prior bias
    pairs = 0
    wins = 0.0
    for p in needs:
        for n in no_rep:
            pairs += 1
            if p["margin_pos_minus_neg"] > n["margin_pos_minus_neg"]:
                wins += 1.0
            elif p["margin_pos_minus_neg"] == n["margin_pos_minus_neg"]:
                wins += 0.5
    auc = round(wins / max(1, pairs), 4)

    mean_margin_needs = float(np.mean([r["margin_pos_minus_neg"] for r in needs])) if needs else 0.0
    mean_margin_no = float(np.mean([r["margin_pos_minus_neg"] for r in no_rep])) if no_rep else 0.0
    mean_p_neg_all = float(np.mean([r["p_neg_uncalibrated"] for r in rows])) if rows else 0.0

    return {
        "arm": name,
        "model_repo": model_repo,
        "model_revision": model_rev,
        "n_samples": len(rows),
        "n_needs_reply": len(needs),
        "n_no_reply": len(no_rep),
        "mean_p_no_reply_uncalibrated": round(mean_p_neg_all, 4),
        "mean_margin_needs_reply": round(mean_margin_needs, 3),
        "mean_margin_no_reply": round(mean_margin_no, 3),
        "margin_separation": round(mean_margin_needs - mean_margin_no, 3),
        "roc_auc_ranking": auc,
        "stock_0_90_missed_requests": fn_stock,
        "stock_0_90_missed_rate": round(fn_stock / max(1, len(needs)), 4),
        "stock_0_90_unnecessary_calls": fp_stock,
        "stock_0_90_avoided_calls": tn_stock,
        "mean_exact_label_mass": round(float(np.mean([r["exact_label_mass"] for r in rows])), 4),
        "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in rows])), 2),
    }


def run_tuning_bias_diagnosis(
    max_per_class: int = 21,
    include_second_model: bool = True,
    out_path: Path = BIAS_DIAGNOSIS_V2_FILE,
) -> Dict[str, Any]:
    """Run controlled label-order, neutral-label, and second-model diagnosis strictly on TUNING split."""
    samples = [s for s in load_dataset() if s.split == "tuning" and s.label in ("needs_reply", "no_reply")]
    no_items = [s for s in samples if s.label == "no_reply"][:max_per_class]
    yes_items = [s for s in samples if s.label == "needs_reply"][:max_per_class]
    cohort = sorted(no_items + yes_items, key=lambda s: s.sample_id)

    # Load existing Qwen stock scores from raw_gate_measurements.jsonl to reuse baseline arm honestly
    raw_by_id: Dict[str, Dict[str, Any]] = {}
    if RAW_SCORES_FILE.exists():
        for ln in RAW_SCORES_FILE.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                raw_by_id[rec["sample_id"]] = rec

    qwen_model, qwen_tok, _ = get_mlx_model_and_tokenizer()

    stock_rows: List[Dict[str, Any]] = []
    swapped_rows: List[Dict[str, Any]] = []
    neutral_rows: List[Dict[str, Any]] = []

    for s in cohort:
        prior = [{"speaker": t.speaker, "text": t.text} for t in s.prior_thread]
        state = _reply_state(s.text, prior, s.speaker, s.awaits_approval)

        if s.sample_id in raw_by_id and raw_by_id[s.sample_id].get("model_revision") == PINNED_MLX_REVISION:
            r = raw_by_id[s.sample_id]
            stock_rows.append(
                {
                    "sample_id": s.sample_id,
                    "label": s.label,
                    "logp_pos": r["logp_yes"],
                    "logp_neg": r["logp_no"],
                    "margin_pos_minus_neg": r["logit_margin_yes_minus_no"],
                    "p_pos_uncalibrated": r["p_yes_uncalibrated"],
                    "p_neg_uncalibrated": r["p_no_uncalibrated"],
                    "exact_label_mass": r["exact_label_mass"],
                    "latency_ms": r["gate_latency_ms"],
                }
            )
        else:
            sp, up, pl, nl = _build_arm_prompts(state, "stock_yes_no")
            sc = _score_two_tokens_with_model(qwen_model, qwen_tok, sp, up, pl, nl)
            stock_rows.append({"sample_id": s.sample_id, "label": s.label, **sc})

        sp2, up2, pl2, nl2 = _build_arm_prompts(state, "swapped_no_yes")
        sc2 = _score_two_tokens_with_model(qwen_model, qwen_tok, sp2, up2, pl2, nl2)
        swapped_rows.append({"sample_id": s.sample_id, "label": s.label, **sc2})

        sp3, up3, pl3, nl3 = _build_arm_prompts(state, "neutral_a_b")
        sc3 = _score_two_tokens_with_model(qwen_model, qwen_tok, sp3, up3, pl3, nl3)
        neutral_rows.append({"sample_id": s.sample_id, "label": s.label, **sc3})

    arms = [
        _summarize_arm("qwen3b_stock_yes_no", PINNED_MLX_REPO, PINNED_MLX_REVISION, stock_rows),
        _summarize_arm("qwen3b_swapped_no_yes", PINNED_MLX_REPO, PINNED_MLX_REVISION, swapped_rows),
        _summarize_arm("qwen3b_neutral_a_b", PINNED_MLX_REPO, PINNED_MLX_REVISION, neutral_rows),
    ]

    second_model_status = "skipped"
    if include_second_model:
        try:
            os.environ["HF_HOME"] = str(HF_CACHE_DIR)
            os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
            from huggingface_hub import HfApi, snapshot_download
            from mlx_lm import load as mlx_load

            info = HfApi().model_info(SECOND_MODEL_REPO)
            rev2 = str(info.sha)
            snap2 = snapshot_download(repo_id=SECOND_MODEL_REPO, revision=rev2)
            m2, tok2 = mlx_load(str(snap2))

            llama_rows: List[Dict[str, Any]] = []
            for s in cohort:
                prior = [{"speaker": t.speaker, "text": t.text} for t in s.prior_thread]
                state = _reply_state(s.text, prior, s.speaker, s.awaits_approval)
                sp, up, pl, nl = _build_arm_prompts(state, "stock_yes_no")
                sc = _score_two_tokens_with_model(m2, tok2, sp, up, pl, nl)
                llama_rows.append({"sample_id": s.sample_id, "label": s.label, **sc})

            arms.append(_summarize_arm("llama1b_stock_yes_no", SECOND_MODEL_REPO, rev2, llama_rows))
            second_model_status = f"completed ({SECOND_MODEL_REPO}@{rev2[:10]})"
            # Free second model memory promptly
            del m2, tok2
        except Exception as exc:
            second_model_status = f"unavailable: {type(exc).__name__}: {exc}"

    # Plain factual interpretation grounded strictly in measured tuning numbers
    a_stock, a_swap, a_neut = arms[0], arms[1], arms[2]
    order_shift = round(a_swap["mean_margin_needs_reply"] - a_stock["mean_margin_needs_reply"], 3)
    lexical_shift = round(a_neut["mean_margin_needs_reply"] - a_stock["mean_margin_needs_reply"], 3)

    summary = (
        f"Tuning-split bias diagnosis ({len(cohort)} balanced proxy replies; locked_test untouched): "
        f"Stock YES/NO has mean P(no)={a_stock['mean_p_no_reply_uncalibrated']:.3f} (AUC={a_stock['roc_auc_ranking']:.3f}, "
        f"misses {a_stock['stock_0_90_missed_requests']}/{a_stock['n_needs_reply']}). "
        f"Swapping label order shifts mean needs_reply margin by {order_shift:+.2f} nats (AUC={a_swap['roc_auc_ranking']:.3f}); "
        f"neutral A/B labels shift margin by {lexical_shift:+.2f} nats (AUC={a_neut['roc_auc_ranking']:.3f}, "
        f"misses {a_neut['stock_0_90_missed_requests']}/{a_neut['n_needs_reply']})."
    )
    if len(arms) == 4:
        a_l2 = arms[3]
        summary += (
            f" Second family (Llama-3.2-1B-4bit) gives mean P(no)={a_l2['mean_p_no_reply_uncalibrated']:.3f}, "
            f"AUC={a_l2['roc_auc_ranking']:.3f}, misses {a_l2['stock_0_90_missed_requests']}/{a_l2['n_needs_reply']}."
        )

    payload = {
        "schema_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_used": "tuning_only_locked_test_untouched",
        "sample_ids": [s.sample_id for s in cohort],
        "cohort_counts": {
            "total": len(cohort),
            "needs_reply": len(yes_items),
            "no_reply": len(no_items),
        },
        "second_model_status": second_model_status,
        "summary": summary,
        "arms": arms,
        "caveat": (
            "Measured strictly on the tuning split of public OSS proxy comments using local 4-bit MLX models. "
            "Do not generalize these local model bias figures to hosted Agno DecisionModel providers in production."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
