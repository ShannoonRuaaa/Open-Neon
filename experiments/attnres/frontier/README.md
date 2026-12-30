# Open-Neon and Qwen4 at 16K on the G740

Calibrated 7.5% led Qwen4-35B-A3B on all three sections of this
60-prompt holdout. The coding gap was four tasks. Both other gaps were
one question each. **The calibration itself showed no net accuracy gain**
over supervised 15%. Native Gemma 4 26B-A4B-IT had the best overall scores
and decoding speed in this run.

## First attempts

| Model | Reasoning /24 | Python /18 | Documents /18 | Context stops | GPU increase MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibrated 7.5% | 21 | 17 | 17 | 1 | 13,745 |
| Qwen4-35B-A3B | 20 | 13 | 16 | 0 | 13,381 |
| Supervised Adaptive 15% | 21 | 17 | 17 | 2 | 13,745 |
| Native Gemma | 22 | 17 | 18 | 0 | 13,661 |

All 240 responses were generated from scratch. Each model used greedy
non-thinking decoding, a 16,384-position context and no separate response
cap. There were no retries. One calibrated answer exhausted the remaining
16,311 positions. There were 1,152 functional tests across 18 programming
tasks. The document inputs contained 4,786–13,793 tokens for Gemma and
4,819–13,908 for Qwen. Only the final number was scored for reasoning
and document questions.

## Paired results

| Domain | Only 7.5% correct | Only Qwen correct | Difference in percentage points | Family bootstrap 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Reasoning | 2 | 1 | +4.2 | −8.3 to +16.7 |
| Python | 4 | 0 | +22.2 | +5.6 to +44.4 |
| Documents | 2 | 1 | +5.6 | −16.7 to +33.3 |

The two document wins came from the same ballot-tally family at different
lengths. The loss was a corrected-receipt task. With just six document
families and twelve reasoning families these results cannot establish a
general advantage. The coding interval also warrants caution given only
four discordant pairs. This set is retired from future independent tests.

## Median decode steps per second

| Model | Reasoning | Python | Documents | Document prefill, seconds |
| --- | ---: | ---: | ---: | ---: |
| Calibrated 7.5% | 72.91 | 73.46 | 67.77 | 6.80 |
| Qwen4 | 64.36 | 65.11 | 63.45 | 17.40 |
| Supervised Adaptive 15% | 72.58 | 73.37 | 67.72 | 6.80 |
| Native Gemma | 88.74 | 89.37 | 81.06 | 5.78 |

All models ran in UD-IQ4_XS on the same RTX 5060 Ti 16 GB. Qwen used
CPU offload. Tokenization and timing APIs differ. GPU figures show the
largest sampled increase from idle after a response. They exclude host
RAM and can miss transient peaks.

See [methods](METHODS.md), [per-item metrics](scores.jsonl) and
[summary and uncertainty](summary.json). The trial used commit
`850378e`. The PaperLib pilot was scheduled after this trial. Its
weights played no role in these scores.

## Reproducibility

Fresh processes reloaded both primary models and repeated all 60 prompts
for each. All 120 text outputs matched exactly. Per-item grades, token
counts and stop reasons matched as well. The replay verifies repeatability
on this hardware. It supplies no additional independent questions.
See [output digests](replay/comparison.json) and [replay scores](replay/scores.jsonl).

From the prepared G740 checkout run `bash experiments/attnres/frontier_replay.sh`
with the original generation directory present. Use an empty replay
subdirectory for fresh generation. The runner checks the pinned binary,
weights and sources. The original runtime is preserved under
`.local/experiment/frontier02/sm120.so` if a later build changes the
active binary. The replay never modifies the first-attempt scores.

## Try the measured candidate

From the prepared G740 workspace, run
`bash experiments/attnres/calibrated_chat.sh`. Use `--prompt` for a
single query or `--serve` for loopback chat. The original chat default
remains unchanged. The calibrated checkpoint is local to the G740 under
`.local/experiment/scale01/selected.pt`.
