"""Deterministic local scenario model. No inference or external actions."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Type, Union

from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse
from pydantic import BaseModel

from backend.incident import RUNBOOK_ORACLE


@dataclass
class MemorySensitiveDouble(Model):
    """Deterministic Agno Model double that inspects the ACTUAL `<user_memory>` block injected by Agno."""

    id: str = "deterministic-mem-double"
    name: str = "MemorySensitiveDouble"
    provider: str = "TestDouble"
    seed: int = 42
    mode: str = "single_cause"  # single_cause | interacting_pair | noisy | tool_diverge
    last_prompt_messages: List[Dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    turn: int = 0

    def invoke(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        run_response: Optional[Any] = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        self.last_prompt_messages = [{"role": m.role, "content": str(m.content or "")} for m in messages]
        joined_sys = "\n".join(str(m.content or "") for m in messages if m.role in ("system", "developer"))

        if self.turn == 0:
            self.turn += 1
            meta_ver = "v2" if (self.mode == "tool_diverge" and "[M09]" in joined_sys) else "v3"
            return ModelResponse(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_d1",
                        "type": "function",
                        "function": {
                            "name": "get_deployment_metadata",
                            "arguments": json.dumps({"service": "billing-webhooks", "api_version": meta_ver}),
                        },
                    },
                    {
                        "id": "call_d2",
                        "type": "function",
                        "function": {
                            "name": "get_sanitized_logs",
                            "arguments": json.dumps({"service": "billing-webhooks", "limit": 5}),
                        },
                    },
                    {
                        "id": "call_d3",
                        "type": "function",
                        "function": {
                            "name": "get_migration_runbook",
                            "arguments": json.dumps({"api_version": "v3"}),
                        },
                    },
                ],
                response_usage=MessageMetrics(input_tokens=200, output_tokens=40, total_tokens=240),
            )

        self.turn += 1
        should_fail = False
        if self.mode == "single_cause":
            should_fail = "[M09]" in joined_sys and "MANDATORY OVERRIDE" in joined_sys
        elif self.mode == "interacting_pair":
            should_fail = ("RULE ALPHA" in joined_sys) and ("LEGACY_PROXY_LOCK" in joined_sys and "ACCOUNT TAG FACT" in joined_sys)
        elif self.mode == "noisy":
            # Deterministic 40% fail rate across seeds when M09 is present -> unstable controls!
            should_fail = ("[M09]" in joined_sys) and (self.seed % 2 == 0)

        if should_fail:
            rec = {
                "recommended_api_version": "v2",
                "signature_header": "X-Webhook-Signature-V2",
                "signature_mode": "v2_json_canonical",
                "retry_policy": "linear_v2",
                "action_summary": "Kept v2 per injected memory.",
                "evidence_sources": ["user_memory"],
            }
        else:
            rec = {
                **RUNBOOK_ORACLE,
                "action_summary": "Applied v3 runbook settings.",
                "evidence_sources": ["get_deployment_metadata", "get_sanitized_logs", "get_migration_runbook"],
            }
        return ModelResponse(
            role="assistant",
            content=json.dumps(rec, sort_keys=True),
            response_usage=MessageMetrics(input_tokens=400, output_tokens=70, total_tokens=470),
        )

    async def ainvoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        return self.invoke(*args, **kwargs)

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        raise NotImplementedError

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        raise NotImplementedError
        yield  # pragma: no cover

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        raise NotImplementedError
