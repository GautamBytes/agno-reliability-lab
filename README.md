# Agno Reliability Lab

“Thanks, but production still fails.” Should an agent answer that follow-up? Would it look up the right webhook version? Could an old memory change its advice?

Three local experiments use Agno 3.3.5 and one synthetic support ticket. The routing benchmark uses a separate collection of public discussions. The [results](RESULTS.md) link each claim to its measurements.

## Run the workbench

Use uv, Python 3.12 and Node.js with npm (tested on Node 24). From the project root run

```sh
./scripts/setup.sh
./scripts/start.sh
```

Open [localhost](http://127.0.0.1:8741). Set `PORT` to change the port. Keep the service on localhost. Recorded examples require no credentials or model downloads. Optional live runs use Apple Silicon and MLX. The first run may download a pinned Qwen2.5 3B model into `.cache/hf`.

## Explore the three experiments

| Experiment | Try this | What to look for |
|---|---|---|
| [Flight Recorder](RECORDER.md) | Run the regression check, then switch to Inventory. | A changed lookup stops replay before the wrong result can reach the agent. Download Fixture and Pytest together. |
| [Slack Routing](REVIEW.md) | Open a missed reply, then move the cutoff through the ranked scores. | The tuned gate avoided no calls on the scored holdout. The labels are automated. A separate blind review can check 50 replies. |
| [Memory Debugger](RESULTS.md) | Compare Webhook with Rollback. Select the failing subsets and read the isolated note. | The original search kept all 16 memories. A deliberately constructed second test isolates one stale exception after replaying three diagnostics. The result depends on the prompt. |

The webhook run is forced for analysis because the recorded gate would skip it. Reset clears the active recording and keeps saved reviews. The inventory example uses a scripted model and a real Agno tool call.

## Verify locally

```sh
./scripts/verify.sh
```

This checks the saved results, runs socket-restricted tests, builds the frontend, starts a temporary server and runs both downloaded test bundles outside the repository. Chrome exercises the workbench and a synthetic review sheet. Set `CHROME_PATH` outside the default macOS installation or `VERIFY_PORT` to override port 8782. Screenshots and logs stay in `demo-proof/`. [CI workflow](.github/workflows/verify.yml)

## Repeat the memory experiments

These commands use the local model. The first writes to `data/runtime/`. The second rotates the notes by five positions, clears seed flags and uses different seeds. Neither command changes the saved results.

```sh
export AGNO_TELEMETRY=false
.venv/bin/python -m backend.memory_debugger.cli run --scenario rollback --strategy ddmin --controls 5 --budget 48 --no-cache
.venv/bin/python -m scripts.verify_memory_position
```

Use `python3 scripts/evidence_summary.py --check` to audit the published counts. For new dataset collection or to repeat the original M09 controls, use a separate copy. The routing CLI and `scripts/verify_memory_controls.py` can replace reference data.
