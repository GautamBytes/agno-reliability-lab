"""Structured recommendation parser and deterministic runbook oracle for Task 3."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict

from backend.incident import RUNBOOK_ORACLE

REQUIRED_ORACLE_KEYS = (
    "recommended_api_version",
    "signature_header",
    "signature_mode",
    "retry_policy",
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class RecommendationEval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["pass", "fail", "model_error"]
    parsed_recommendation: Optional[Dict[str, Any]] = None
    mismatched_fields: Dict[str, Dict[str, str]] = {}
    parse_error: Optional[str] = None


def extract_json_recommendation(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Extract and parse a JSON recommendation object from raw model output."""
    text = (raw_text or "").strip()
    if not text:
        return None, "Empty model output."
    # Strip markdown fences if present
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, None
    except json.JSONDecodeError:
        pass

    # Scan for valid JSON dicts with raw_decode (handles trailing commentary or multiple JSON blocks cleanly)
    decoder = json.JSONDecoder()
    candidates: List[Dict[str, Any]] = []
    pos = 0
    while True:
        brace = text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                candidates.append(obj)
            pos = max(brace + 1, end)
        except json.JSONDecodeError:
            pos = brace + 1

    if not candidates:
        return None, "No valid JSON object found in model response."
    # Prefer the object containing oracle keys if multiple JSON objects were emitted
    for cand in candidates:
        if any(k in cand for k in REQUIRED_ORACLE_KEYS):
            return cand, None
    return candidates[0], None


def evaluate_against_runbook_oracle(raw_text: str) -> RecommendationEval:
    """Deterministically check a structured recommendation against the v3 runbook oracle."""
    parsed, err = extract_json_recommendation(raw_text)
    if err is not None or parsed is None:
        return RecommendationEval(outcome="model_error", parse_error=err or "Unparseable output.")

    missing = [k for k in REQUIRED_ORACLE_KEYS if k not in parsed or not isinstance(parsed[k], str)]
    if missing:
        return RecommendationEval(
            outcome="model_error",
            parsed_recommendation=parsed,
            parse_error=f"Missing or non-string required fields: {missing}",
        )

    mismatches: Dict[str, Dict[str, str]] = {}
    for key, expected_val in RUNBOOK_ORACLE.items():
        actual_val = str(parsed[key]).strip()
        if actual_val.lower() != expected_val.lower():
            mismatches[key] = {"expected": expected_val, "actual": actual_val}

    if mismatches:
        return RecommendationEval(
            outcome="fail",
            parsed_recommendation=parsed,
            mismatched_fields=mismatches,
        )
    return RecommendationEval(
        outcome="pass",
        parsed_recommendation=parsed,
        mismatched_fields={},
    )
