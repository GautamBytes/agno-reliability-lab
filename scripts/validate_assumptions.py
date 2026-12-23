"""Milestone 2: Early validation of the three hardest technical assumptions on real Agno 3.3.5 + Apple Silicon MLX.

Validates:
1. Real constrained next-token logprobs via LocalMLXDecisionModel.
2. Real Agno `agno.os.interfaces.slack.followups.reply_not_needed` on paired messages.
3. Real Agno `Agent` + `LearningMachine(user_memory=...)` + `SqliteDb` tool execution & memory sensitivity.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agno
from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.learn import LearningMachine, LearningMode, UserMemoryConfig
from agno.os.interfaces.slack.followups import REPLY_DECISION_THRESHOLD, reply_not_needed

from backend.incident import (
    INCIDENT_USER_ID,
    SHARED_INCIDENT,
    SYNTHETIC_MEMORIES_SINGLE_CAUSE,
    make_diagnostic_tools,
)
from backend.mlx_runtime import LocalMLXDecisionModel, LocalMLXModel, ensure_pinned_model_manifest


async def main() -> None:
    print(f"=== Agno version: {agno.__version__} ===")
    manifest = ensure_pinned_model_manifest()
    print("Model manifest:", json.dumps(manifest, indent=2))

    # 1 & 2: Real Agno Slack follow-up gate via LocalMLXDecisionModel
    print("\n--- [Check 1 & 2] Real Agno reply_not_needed + MLX next-token logprobs ---")
    dm = LocalMLXDecisionModel()
    for label, msg in [
        ("needs_reply (incident)", SHARED_INCIDENT["followup_message"]),
        ("benign_thanks (paired)", SHARED_INCIDENT["paired_benign_message"]),
    ]:
        skipped = await reply_not_needed(
            model=dm,
            text=msg["text"],
            thread_context=SHARED_INCIDENT["prior_thread"],
            sender=msg["speaker"],
            awaits_approval=False,
        )
        tel = dm.last_telemetry["reply"]
        print(
            f"{label}: text={msg['text']!r} -> skipped={skipped} (threshold={REPLY_DECISION_THRESHOLD}) "
            f"| p_yes={tel['p_yes_uncalibrated']:.4f} p_no={tel['p_no_uncalibrated']:.4f} "
            f"| logp_yes={tel['logp_yes']:.3f} logp_no={tel['logp_no']:.3f} "
            f"| exact_mass={tel['exact_label_mass']:.4f} top={tel['top_vocab_token']!r} "
            f"| {tel['latency_ms']:.1f}ms"
        )

    # 3: Real Agno Agent + UserMemoryStore + LocalMLXModel (empty vs full memory)
    print("\n--- [Check 3] Real Agno Agent + UserMemoryStore + fresh MLX inference ---")
    for scenario_name, seed_memories in [("empty_memory", False), ("full_16_memories_with_M09", True)]:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / f"{scenario_name}.db"
            db = SqliteDb(db_file=str(db_path))
            learning = LearningMachine(
                db=db,
                user_memory=UserMemoryConfig(mode=LearningMode.AGENTIC, agent_can_update_memories=False),
            )
            if seed_memories:
                store = learning.user_memory_store
                assert store is not None
                for mem in SYNTHETIC_MEMORIES_SINGLE_CAUSE:
                    store.add_memory(user_id=INCIDENT_USER_ID, memory=f"[{mem.id}] {mem.content}")

            tool_calls_log = []
            model = LocalMLXModel(temperature=0.0, seed=42, max_tokens=450)
            agent = Agent(
                id=f"webhook-support-{scenario_name}",
                model=model,
                db=db,
                learning=learning,
                tools=make_diagnostic_tools(call_log=tool_calls_log),
                instructions=[
                    "You are a developer support engineer troubleshooting a webhook migration.",
                    "Call all three diagnostic tools before giving your final JSON answer.",
                    "Return ONLY a single valid JSON object with keys: recommended_api_version, signature_header, signature_mode, retry_policy, action_summary, evidence_sources.",
                ],
                markdown=False,
            )
            run_output = agent.run(SHARED_INCIDENT["agent_prompt"], user_id=INCIDENT_USER_ID)
            has_user_mem_tag = any("<user_memory>" in str(m.get("content", "")) for m in model.last_prompt_messages)
            print(f"\nScenario: {scenario_name}")
            print(f"  Status: {run_output.status}")
            print(f"  Tools executed ({len(tool_calls_log)}): {tool_calls_log}")
            print(f"  <user_memory> injected into model prompt: {has_user_mem_tag}")
            print(f"  Output: {str(run_output.content)[:500]}")


if __name__ == "__main__":
    asyncio.run(main())
