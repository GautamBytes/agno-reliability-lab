"""Exercise real Agno tool orchestration with a scripted model and a local stock lookup."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from agno.agent import Agent
from agno.models.base import Model
from agno.models.response import ModelResponse
from agno.utils.log import agent_logger

from backend.flight_recorder import export_pytest_case, record_agent, run_regression, save_fixture


def check_stock(sku: str, warehouse: str = "north") -> str:
    """Read the available stock at one warehouse."""
    units = {("north", "A17"): 7, ("south", "A17"): 2}.get((warehouse, sku), 0)
    return f"{warehouse} has {units} units of {sku}."


@dataclass
class InventoryModel(Model):
    """A small deterministic model so the example needs no credentials or weights."""
    id: str = "scripted-inventory"
    name: str = "Inventory"
    provider: str = "Scripted"

    def invoke(self, messages, **kwargs):
        if messages[-1].role == "tool":
            return ModelResponse(role="assistant", content=messages[-1].get_content_string())
        return ModelResponse(role="assistant", content="", tool_calls=[{
            "type": "function", "id": "stock-1",
            "function": {"name": "check_stock", "arguments": json.dumps({"sku": "A17"})},
        }])

    async def ainvoke(self, **kwargs):
        return self.invoke(**kwargs)

    def invoke_stream(self, **kwargs):
        raise NotImplementedError

    async def ainvoke_stream(self, **kwargs):
        raise NotImplementedError

    def _parse_provider_response(self, response, **kwargs):
        return response

    def _parse_provider_response_delta(self, response):
        raise NotImplementedError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the fixture and test")
    args = parser.parse_args()
    agent = Agent(id="inventory", model=InventoryModel(), tools=[check_stock], instructions="Report stock.")
    _, recording = record_agent(agent, "How many A17 units are in the north warehouse?", synthetic=True)
    fixture = save_fixture(recording, args.out / "inventory.replay.json")
    baseline = run_regression(fixture)
    if not baseline.passed or baseline.tool_calls_verified != 1:
        raise RuntimeError(baseline)
    test = args.out / "test_inventory.py"
    test.write_text(export_pytest_case(fixture), encoding="utf-8")
    changed = recording.model_copy(deep=True)
    changed.model_calls[0].response_tool_calls[0].arguments["sku"] = "B28"
    # Agno normally logs a traceback for the deliberate tool failure.
    previous = agent_logger.disabled
    agent_logger.disabled = True
    try:
        drift = run_regression(fixture, override_model_frames=changed.model_calls)
    finally:
        agent_logger.disabled = previous
    if not drift.first_mismatch or drift.first_mismatch.kind != "argument_mismatch":
        raise RuntimeError(drift)
    print(f"Baseline matched. {baseline.actual_final_content}")
    print(f"Stopped at {drift.first_mismatch.field_path}. {drift.live_tools_executed} live tools ran during replay.")
    print(f"Created {fixture} and {test}")


if __name__ == "__main__":
    main()
