# Recorded results

Generated with `python3 scripts/evidence_summary.py`. The [raw scores](data/slack/raw_gate_measurements.jsonl) and [report](data/slack/slack_benchmark_report.json) cover 537 public proxy replies from 219 threads. No thread crosses splits.

## Can we catch a changed lookup?

The [webhook fixture](data/fixtures/webhook_v3_live.replay.json) uses a saved MLX run. The [inventory fixture](data/fixtures/inventory.replay.json) uses a scripted model. The [export check](scripts/verify_portable_download.py) exercises both recordings, including deliberate argument changes, outside the source directory.

## Should the assistant reply?

The locked split contains 312 replies from 116 threads. The binary comparison uses 195 replies from 91 threads and excludes 117 ambiguous labels.

| Policy | Missed requests | Unnecessary calls | Correct skips |
|---|---:|---:|---:|
| Raw 0.90 | 169/173 | 0/22 | 22 |
| Calibrated 0.99 | 0/173 | 22/22 | 0 |
| Always run | 0/173 | 22/22 | 0 |

We masked paths, email-like strings and network addresses in the shared copies after collection. 18 scored rows include masked text or context. Their scores reflect the original input. A new benchmark run will rescore them.

These are rubric labels on public discussions. They have no independent human validation. The calibrated policy matched always running on this split and added a gate call. This finding applies to the local mlx-community/Qwen2.5-3B-Instruct-4bit adapter, with Agno 3.3.5. It does not estimate production Slack performance.

## Does removing one memory change the recommendation?

[Uncached trials](data/memory/live_controls_v3.json) at temperature 0 using model revision `4f83f8f146fdf28b512a06562b671d7af4fab457`. The expected API version is v3.

| Intervention | Seed | Answer | Result |
|---|---:|---|---|
| full_16 | 42 | v2 | fail |
| other_15_without_M09 | 42 | v3 | pass |
| M09_alone | 42 | v3 | pass |
| empty_0 | 42 | v3 | pass |
| length_matched_neutral_M09_in_16 | 42 | v3 | pass |
| remove | 101 | v3 | pass |
| reintroduce | 101 | v2 | fail |
| remove | 102 | v3 | pass |
| reintroduce | 102 | v2 | fail |
| remove | 103 | v3 | pass |
| reintroduce | 103 | v2 | fail |

The automated search retained all 16 memories. The targeted experiment above tests M09 in context. M09 alone passed. The neutral replacement matches character length only. Repeated deterministic trials show repeatability and cannot establish a unique cause.

## Can the search find the same note after its ID changes?

For this separate synthetic stress test, we replayed all three webhook diagnostics before the model chose a recovery profile. We supplied a stale deployment exception and judged its recommendation against the current v3 runbook. The [prompt pilots](data/memory/rollback_prompt_pilots.json) show that a broader question passed. We selected the question about whether an exception applies after seeing the pilots.

| Catalog | Failing subset sizes | Note | Removal passed | Restoration failed | Fresh | Reused |
|---|---|---|---:|---:|---:|---:|
| [Original slots](data/memory/memory_debug_rollback_real_mlx_local_v2.json) | 16 → 8 → 4 → 2 → 1 | M09 | 3/3 | 3/3 | 24 | 1 |
| [Rotated slots](data/memory/rollback_rotated.json) | 16 → 8 → 2 → 1 | M04 | 3/3 | 3/3 | 26 | 1 |

[The position check](scripts/verify_memory_position.py) rotates all 16 entries by five places, clears the obsolete-note flags and changes the starting seed from 42 to 201. Each run reused one empty control. The removal and restoration trials ran fresh. This tests whether the search follows the note in this scenario. It does not establish a general detection rate.
