"""Versioned allowlisted JSON schema, secret redaction, size limits, and ID normalization for Task 1."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.config import MAX_FIELD_CHARS, MAX_FIXTURE_BYTES

FIXTURE_SCHEMA_VERSION = "1.0.0"


class FixtureValidationError(ValueError):
    """Raised when a flight fixture fails schema, integrity, or size validation."""


# Patterns redacted BEFORE any fixture is written or returned
_SECRET_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bwhsec_[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_WEBHOOK_SECRET]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b"), "Bearer [REDACTED_TOKEN]"),
    (
        re.compile(r'(?i)("?(?:api[_-]?key|secret|password|passwd|token|authorization)"?\s*[:=]\s*"?)([^"\s,;}{]+)("?)'),
        r"\1[REDACTED_SECRET]\3",
    ),
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]


def redact_text(text: str, max_chars: int = MAX_FIELD_CHARS) -> Tuple[str, int, bool]:
    """Redact known secrets and bound string length."""
    redactions = 0
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out, n = pattern.subn(repl, out)
        redactions += n
    truncated = False
    if len(out) > max_chars:
        out = out[:max_chars] + f"... [TRUNCATED:{len(out) - max_chars}_CHARS]"
        truncated = True
    return out, redactions, truncated


def redact_value(value: Any, max_chars: int = MAX_FIELD_CHARS) -> Tuple[Any, int, bool]:
    """Recursively sanitize and redact arbitrary JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float)):
        return value, 0, False
    if isinstance(value, str):
        return redact_text(value, max_chars=max_chars)
    if isinstance(value, list):
        items = []
        total_redactions = 0
        any_trunc = False
        for item in value:
            v, r, t = redact_value(item, max_chars=max_chars)
            items.append(v)
            total_redactions += r
            any_trunc = any_trunc or t
        return items, total_redactions, any_trunc
    if isinstance(value, dict):
        result: Dict[str, Any] = {}
        total_redactions = 0
        any_trunc = False
        for k, val in sorted(value.items(), key=lambda kv: str(kv[0])):
            ks = str(k)
            if re.search(r"(?i)(secret|password|passwd|api_key|apikey|access_token|private_key)", ks):
                result[ks] = "[REDACTED_SECRET]"
                total_redactions += 1
            else:
                v, r, t = redact_value(val, max_chars=max_chars)
                result[ks] = v
                total_redactions += r
                any_trunc = any_trunc or t
        return result, total_redactions, any_trunc
    return redact_text(str(value), max_chars=max_chars)


class IdNormalizer:
    """Explicitly normalizes generated runtime IDs while preserving referential relationships."""

    def __init__(self) -> None:
        self._maps: Dict[str, Dict[str, str]] = {}

    def normalize(self, prefix: str, raw_id: Optional[str]) -> str:
        bucket = self._maps.setdefault(prefix, {})
        key = raw_id or f"__anon_{len(bucket) + 1}"
        if key not in bucket:
            bucket[key] = f"{prefix}_{len(bucket) + 1:04d}"
        return bucket[key]

    def summary(self) -> Dict[str, int]:
        return {prefix: len(mapping) for prefix, mapping in sorted(self._maps.items())}


class RecordedMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str = ""
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)


class RecordedToolCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_call_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class RecordedModelFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=0)
    model_call_id: str
    request_messages: List[RecordedMessage]
    available_tools: List[str] = Field(default_factory=list)
    response_content: str = ""
    response_tool_calls: List[RecordedToolCallRequest] = Field(default_factory=list)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error: Optional[str] = None


class RecordedToolFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=0)
    tool_call_id: str
    parent_model_call_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error"]
    result: Optional[str] = None
    error: Optional[str] = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class TerminalState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["COMPLETED", "ERROR"]
    content: str = ""
    error: Optional[str] = None
    normalized_run_id: str
    normalized_session_id: Optional[str] = None
    model_call_count: int = Field(ge=0)
    tool_call_count: int = Field(ge=0)


class FixtureMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agno_version: str
    execution_mode: Literal["sync", "async"]
    model_id: str
    model_provider: str
    agent_id: str
    incident_id: Optional[str] = None
    is_synthetic_demo: bool = True
    is_counterfactual: bool = False
    recorded_at_utc: str
    redactions_applied: int = Field(default=0, ge=0)
    any_field_truncated: bool = False
    normalized_id_counts: Dict[str, int] = Field(default_factory=dict)


class FlightFixture(BaseModel):
    """Allowlisted, schema-versioned single-agent non-streaming boundary recording."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0.0"] = FIXTURE_SCHEMA_VERSION
    metadata: FixtureMetadata
    input_prompt: str
    agent_instructions: List[str] = Field(default_factory=list)
    registered_tools: List[str] = Field(default_factory=list)
    model_calls: List[RecordedModelFrame] = Field(default_factory=list)
    tool_calls: List[RecordedToolFrame] = Field(default_factory=list)
    terminal: TerminalState

    @model_validator(mode="after")
    def _validate_integrity(self) -> "FlightFixture":
        # Verify strictly increasing step indices and exact parent-child model/tool relationships
        model_index_by_id: Dict[str, int] = {}
        declarations: Dict[str, tuple[str, str]] = {}
        for expected_idx, mf in enumerate(self.model_calls):
            if mf.step_index != expected_idx:
                raise ValueError(f"model_calls[{expected_idx}].step_index must be {expected_idx}, got {mf.step_index}")
            if mf.model_call_id in model_index_by_id:
                raise ValueError(f"Duplicate model_call_id: {mf.model_call_id}")
            model_index_by_id[mf.model_call_id] = expected_idx
            for tc in mf.response_tool_calls:
                if tc.tool_call_id in declarations:
                    raise ValueError(f"Duplicate response tool_call_id: {tc.tool_call_id}")
                declarations[tc.tool_call_id] = (mf.model_call_id, tc.tool_name)

        seen_tool_ids = set()
        last_parent_step = -1
        for expected_idx, tf in enumerate(self.tool_calls):
            if tf.step_index != expected_idx:
                raise ValueError(f"tool_calls[{expected_idx}].step_index must be {expected_idx}, got {tf.step_index}")
            if tf.parent_model_call_id not in model_index_by_id:
                raise ValueError(
                    f"tool_calls[{expected_idx}].parent_model_call_id '{tf.parent_model_call_id}' not found in model_calls"
                )
            if tf.tool_call_id not in declarations:
                raise ValueError(
                    f"tool_calls[{expected_idx}].tool_call_id '{tf.tool_call_id}' not declared by any model call"
                )
            expected_parent, declared_name = declarations[tf.tool_call_id]
            if tf.parent_model_call_id != expected_parent:
                raise ValueError(
                    f"tool_calls[{expected_idx}].parent_model_call_id '{tf.parent_model_call_id}' does not match "
                    f"declaring model frame '{expected_parent}' for tool_call_id '{tf.tool_call_id}'"
                )
            if tf.tool_name != declared_name:
                raise ValueError(
                    f"tool_calls[{expected_idx}].tool_name does not match the declaration for {tf.tool_call_id}"
                )
            parent_step = model_index_by_id[tf.parent_model_call_id]
            if parent_step < last_parent_step:
                raise ValueError(
                    f"tool_calls[{expected_idx}] references earlier model frame '{tf.parent_model_call_id}' out of order"
                )
            last_parent_step = parent_step
            if tf.tool_call_id in seen_tool_ids:
                raise ValueError(f"Duplicate executed tool_call_id: {tf.tool_call_id}")
            seen_tool_ids.add(tf.tool_call_id)

        if self.terminal.model_call_count != len(self.model_calls):
            raise ValueError("terminal.model_call_count does not match len(model_calls)")
        if self.terminal.tool_call_count != len(self.tool_calls):
            raise ValueError("terminal.tool_call_count does not match len(tool_calls)")
        return self


def serialize_fixture(fixture: FlightFixture, max_bytes: int = MAX_FIXTURE_BYTES) -> str:
    """Serialize a validated FlightFixture and enforce the strict size limit."""
    raw = json.dumps(fixture.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    byte_len = len(raw.encode("utf-8"))
    if byte_len > max_bytes:
        raise FixtureValidationError(
            f"Serialized fixture ({byte_len} bytes) exceeds size limit ({max_bytes} bytes)."
        )
    return raw


def save_fixture(fixture: FlightFixture, path: Path, max_bytes: int = MAX_FIXTURE_BYTES) -> Path:
    raw = serialize_fixture(fixture, max_bytes=max_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw, encoding="utf-8")
    return path


def load_fixture(source: Path | str | Dict[str, Any], max_bytes: int = MAX_FIXTURE_BYTES) -> FlightFixture:
    """Load and strictly validate a FlightFixture from disk, JSON string, or dict."""
    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
        if len(raw_bytes) > max_bytes:
            raise FixtureValidationError(
                f"Fixture file '{source}' ({len(raw_bytes)} bytes) exceeds max allowed size ({max_bytes} bytes)."
            )
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise FixtureValidationError(f"Invalid JSON in fixture '{source}': {exc}") from exc
    elif isinstance(source, str):
        if len(source.encode("utf-8")) > max_bytes:
            raise FixtureValidationError("Fixture JSON string exceeds max allowed size.")
        try:
            payload = json.loads(source)
        except Exception as exc:
            raise FixtureValidationError(f"Invalid fixture JSON string: {exc}") from exc
    elif isinstance(source, dict):
        try:
            size = len(json.dumps(source, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise FixtureValidationError(f"Invalid JSON fixture: {exc}") from exc
        if size > max_bytes:
            raise FixtureValidationError("Fixture object exceeds max allowed size.")
        payload = source
    else:
        raise FixtureValidationError(f"Unsupported fixture source type: {type(source).__name__}")

    if not isinstance(payload, dict):
        raise FixtureValidationError("Fixture root must be a JSON object.")

    version = payload.get("schema_version")
    if version != FIXTURE_SCHEMA_VERSION:
        raise FixtureValidationError(
            f"Unsupported fixture schema_version={version!r}; expected {FIXTURE_SCHEMA_VERSION!r}."
        )

    try:
        return FlightFixture.model_validate(payload)
    except ValidationError as exc:
        raise FixtureValidationError(f"Fixture schema validation failed: {exc}") from exc
