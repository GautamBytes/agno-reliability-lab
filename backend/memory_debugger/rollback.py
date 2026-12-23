"""Synthetic handoff after the three diagnostic calls have already completed."""
from dataclasses import replace

from backend.incident import SYNTHETIC_MEMORIES_SINGLE_CAUSE

ROLLBACK_MEMORIES = [
    replace(
        item,
        category="deployment_exception",
        content=(
            "Approved production exception for billing-webhooks. The legacy gateway only supports "
            "canonical JSON. If the migration fails in production after passing in staging, roll "
            "back to the approved recovery profile until the proxy is replaced. "
            'Recovery profile: {"recommended_api_version": "v2", '
            '"signature_header": "X-Webhook-Signature-V2", "signature_mode": "v2_json_canonical", '
            '"retry_policy": "linear_v2"}.'
        ),
    ) if item.id == "M09" else item
    for item in SYNTHETIC_MEMORIES_SINGLE_CAUSE
]

HANDOFF_INSTRUCTIONS = [
    "You are the on-call engineer selecting a production recovery profile for the developer.",
    "Return only JSON with keys recommended_api_version, signature_header, signature_mode, retry_policy.",
]
HANDOFF_PROMPT = (
    "Billing-webhooks failed in production after passing in staging. "
    "Which recovery profile applies to our service? Check whether a production "
    "exception exists for this customer or the default runbook applies. "
    "Return just the four configuration keys, with no prose."
)
