"""Prepare a blind audit and score the exported decisions against a frozen baseline."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from backend.config import SLACK_DATA_DIR

BASELINE = SLACK_DATA_DIR / "slack_benchmark_report.json"
SIZE = 50
Label = Literal["needs_reply", "no_reply", "ambiguous"]
LABELS = ("needs_reply", "no_reply", "ambiguous")


class Sheet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    packet: str
    answers: list[Label | None] = Field(min_length=SIZE, max_length=SIZE)
    self_attested: StrictBool


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def select_cases(rows: list[dict]) -> list[dict]:
    """Allocate by largest remainder, select rare labels first and forbid repeated threads."""
    counts = Counter(row["label"] for row in rows)
    if len(rows) < SIZE or set(counts) - set(LABELS):
        raise ValueError("Expected at least 50 locked replies with known rubric labels")
    total = len(rows)
    quota = {key: SIZE * count // total for key, count in counts.items()}
    order = sorted(counts, key=lambda k: (-(SIZE * counts[k] % total), k))
    for label in order[:SIZE - sum(quota.values())]:
        quota[label] += 1
    selected, seen = [], set()
    candidates = sorted(rows, key=lambda row: _digest(["blind-v1", row["sample_id"]]))
    for label in sorted(counts, key=lambda k: (counts[k], k)):
        for row in candidates:
            if quota[label] and row["label"] == label and row["thread_id"] not in seen:
                selected.append(row)
                seen.add(row["thread_id"])
                quota[label] -= 1
    if len(selected) != SIZE:
        raise ValueError("Insufficient distinct threads for this blind review")
    return sorted(selected, key=lambda row: _digest(["order-v1", row["sample_id"]]))


def _packet(rows: list[dict]) -> dict:
    def message(turn: dict) -> dict:
        return {"speaker": turn["speaker"], "text": turn["text"]}

    return {
        "packet": _digest(["blind-v1", rows]),
        "cases": [
            {"prior": [message(m) for m in r["prior_thread"]], "current": message(r)}
            for r in rows
        ],
    }


def render_review() -> str:
    report = json.loads(BASELINE.read_text(encoding="utf-8"))
    packet = _packet(select_cases(report["locked_test_records"]))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("__PACKET__", json.dumps(packet).replace("<", "\\u003c"))


def score(sheet: Sheet) -> dict:
    report = json.loads(BASELINE.read_text(encoding="utf-8"))
    rows = select_cases(report["locked_test_records"])
    if sheet.packet != _packet(rows)["packet"]:
        raise ValueError("This review was created from a different baseline")
    done = sum(value is not None for value in sheet.answers)
    result = {"completed": done, "total": SIZE, "agreement": None}
    if done != SIZE or not sheet.self_attested:
        return dict(result, status="incomplete" if done != SIZE else "awaiting_attestation")

    matrix = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    for row, label in zip(rows, sheet.answers, strict=True):
        matrix[row["label"]][label] += 1
    matches = sum(matrix[label][label] for label in LABELS)

    policies = {}
    for name, key, cutoff in [
        ("stock", "raw_p_no_uncalibrated", report["stock_threshold"]),
        ("tuned", "calibrated_p_no_reply", report["tuning_selection"]["tuned_threshold"]),
        ("always_run", None, None),
    ]:
        missed = unnecessary = 0
        for row, label in zip(rows, sheet.answers, strict=True):
            skip = key is not None and not row["gate_error"] and row[key] >= cutoff
            missed += int(skip and label == "needs_reply")
            unnecessary += int(not skip and label == "no_reply")
        policies[name] = {"missed": missed, "unnecessary": unnecessary, "cutoff": cutoff}
    return dict(result, status="self_attested", packet=sheet.packet, matches=matches,
                agreement=matches / SIZE, rubric_rows_reviewer_columns=matrix,
                reviewer_counts={k: sheet.answers.count(k) for k in LABELS},
                binary_policy_counts=policies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "score"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "create":
            args.file.write_text(render_review(), encoding="utf-8")
        else:
            print(json.dumps(score(Sheet.model_validate_json(args.file.read_bytes())), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
