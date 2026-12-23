# Turn an Agno run into an offline test

## Try two recordings

Open **Flight Recorder** in the workbench. Switch from **Webhook** to **Inventory**. Both use the same replay engine. The inventory example uses a scripted model with one Python function. The webhook example uses a saved local MLX run with three functions.

Select **Passive Playback** to inspect recorded events without running an agent. Run the regression check to exercise Agno with recorded responses. The inventory candidate asks for SKU B28 instead of A17. Replay stops before returning stock for the wrong SKU. Save **Fixture** and **Pytest** together to repeat the check outside the UI.

To recreate the inventory recording from the project root after setup, run

```sh
.venv/bin/python -m examples.inventory --out demo-proof/stock
.venv/bin/python -m pytest --disable-socket --allow-unix-socket demo-proof/stock/test_inventory.py
```

## Use an existing agent

Capture runs your model and tools once. Choose read-only tools and inputs that are safe to record. The recorder masks common credential patterns. Inspect the JSON for sensitive content before sharing.

```python
from pathlib import Path
from backend.flight_recorder import record_agent, save_fixture, run_regression

output, fixture = record_agent(agent, "What is the current stock?")
path = save_fixture(fixture, Path("run.json"))
report = run_regression(path)
assert report.passed, report.first_mismatch
```

Use `await arecord_agent(agent, prompt)` and `await arun_regression(path)` for async tools. The recorder constructs a fresh stateless agent with your model, plain functions and static instructions. It leaves the supplied agent's configuration intact. The model instance and function side effects are shared during capture.

## Export a test

```sh
.venv/bin/python -m backend.flight_recorder.cli export-pytest --fixture run.json --out demo-proof/export/test_run.py
.venv/bin/python -m pytest --disable-socket --allow-unix-socket demo-proof/export/test_run.py
```

The CLI places a copy of the recording beside the test and refuses to overwrite a different sibling recording. The pair can move together to any working directory with the recorder package and test dependencies installed. The original tool implementations, model weights and credentials stay behind.

The generated tests check playback, replay and a deliberate change to a tool argument. For runs without tools, the negative control changes the final model response. The recorder compares tool names, supplied arguments, ordering and message history. Omitted defaults come from the recorded bound calls. To exercise your current function signatures, pass the Python functions as `run_regression(path, tool_templates=[check_stock])`. Replay substitutes their implementations.

## Scope

- Use Agno 3.3.5, a single completed, non-streaming text run and one model that returns Agno model responses. Use unique function names, JSON arguments that need no type coercion, text results and deterministic tool order.
- Use plain stateless agents. The convenience helpers reject custom hooks, databases, toolkits, dynamic instructions and other unsupported agent settings before capture.
- Replay tests how Agno handles the saved interaction. It cannot establish current model quality or whether live tools still return the same data. The recording is the baseline. Keep reviewed fixtures under version control.
