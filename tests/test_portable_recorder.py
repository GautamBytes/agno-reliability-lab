"""A portable replay must work without the application that owns the original tools."""
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from agno.agent import Agent
from agno.models.response import ModelResponse

from backend.flight_recorder import (
    arecord_agent, arun_regression, export_pytest_case, record_agent, run_regression, save_fixture,
)
from examples.inventory import InventoryModel, check_stock


def inventory_agent(**kwargs):
    return Agent(model=InventoryModel(), tools=[check_stock], instructions="Report stock.", **kwargs)


def test_capture_keeps_original_agent_and_restores_omitted_default():
    agent = inventory_agent()
    original_model = agent.model
    _, recording = record_agent(agent, "How much stock?")
    assert agent.model is original_model and agent.tools == [check_stock]
    assert recording.metadata.is_synthetic_demo is False
    assert recording.model_calls[0].response_tool_calls[0].arguments == {"sku": "A17"}
    assert recording.tool_calls[0].arguments == {"sku": "A17", "warehouse": "north"}
    assert run_regression(recording).passed
    for bad_args in ({}, {"sku": "A17", "warehouse": "north"}, {"sku": "A17", "unknown": None}):
        candidate = recording.model_copy(deep=True)
        candidate.model_calls[0].response_tool_calls[0].arguments = bad_args
        report = run_regression(recording, override_model_frames=candidate.model_calls)
        assert not report.passed and report.first_mismatch.kind == "argument_mismatch"
        assert report.tool_calls_verified == 0 and report.actual_final_content is None


def test_reject_unrecordable_agent_settings_before_running():
    calls = []
    agent = inventory_agent(post_hooks=[lambda: calls.append("post hook")])
    with pytest.raises(ValueError, match="post_hooks"):
        record_agent(agent, "How much stock?")
    assert calls == []


class AnswerOnly(InventoryModel):
    def invoke(self, **kwargs):
        return ModelResponse(role="assistant", content="No stock check required.")


@pytest.mark.parametrize("mode", ["sync", "async", "no_tools"])
def test_run_export_from_outside_application(tmp_path: Path, mode: str):
    if mode == "no_tools":
        _, recording = record_agent(Agent(model=AnswerOnly()), "hello")
        assert len(recording.tool_calls) == 0
    elif mode == "async":
        _, recording = asyncio.run(arecord_agent(inventory_agent(), "How much stock?"))
        assert asyncio.run(arun_regression(recording)).passed
    else:
        _, recording = record_agent(inventory_agent(), "How much stock?")
    origin = save_fixture(recording, tmp_path / "source" / 'stock "one".json')
    test_path = tmp_path / "bundle" / "test_stock.py"
    env = {**os.environ, "AGNO_TELEMETRY": "false"}
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [sys.executable, "-m", "backend.flight_recorder.cli", "export-pytest", "--fixture",
         str(origin), "--out", str(test_path)],
        cwd=tmp_path, env=env, check=True,
    )
    assert test_path.with_name(origin.name).read_bytes() == origin.read_bytes()
    assert "backend.incident" not in test_path.read_text()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--disable-socket", "--allow-unix-socket", "-q", str(test_path)],
        cwd=tmp_path, env=env, text=True, capture_output=True,
    )
    assert proc.returncode == 0 and "3 passed" in proc.stdout, proc.stdout + proc.stderr


def test_export_filename_is_data():
    import ast
    name = 'x"""\nraise RuntimeError()\n""".json'
    code = export_pytest_case(name)
    assert name not in code
    assert not any(isinstance(node, ast.Raise) for node in ast.walk(ast.parse(code)))
