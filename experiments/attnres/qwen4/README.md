# Qwen4 development benchmark on shann-G740

Fixed 15% leads Qwen4-35B-A3B UD-IQ4_XS on this previously inspected
suite under greedy, non-thinking decoding. This is a development result.
The [protocol](PROTOCOL.md) requires independent confirmation.

| Model | Direct /30 | Explained /10 | Python /22 | Inventory /15 | Paired /12 | Python steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 0 | 6 | 15 | 9 | 5 | 76.06 |
| Native Gemma | 1 | 7 | 20 | 9 | 10 | 89.33 |
| Fixed 5% | 2 | 8 | 20 | 9 | 11 | 73.43 |
| Fixed 15% | 2 | 8 | 21 | 11 | 11 | 73.50 |
| Fixed 25% | 2 | 7 | 19 | 11 | 11 | 73.43 |
| Adaptive 15% | 2 | 7 | 21 | 10 | 11 | 73.49 |
| Supervised Adaptive 15% | 1 | 7 | 21 | 10 | 11 | 73.48 |

First attempts only. The explanation subset repeats ten direct questions.
The table uses a post-hoc [format sensitivity check](numeric.json) applied
to every model. It accepts a single integer wrapped in bold Markdown or
inline code. Original strict Qwen scores were 0/15 inventory and 3/12
paired. No other scores changed. The short 32-token limit cut off
16 of 30 direct Qwen responses. Results here do not characterize Qwen
with thinking enabled or longer reasoning budgets.

Qwen passed 15 Python tasks after the five predetermined retries and
6 explained questions. One Python response failed syntax parsing.
Six other first-attempt programs failed functional tests. See [Qwen
scores](scores.jsonl) and [Gemma scores](../supervised/scores.jsonl).
The original Gemma results are archived. All 94 Qwen outputs were newly
generated. The largest sampled increase in total GPU memory was 13,385
MiB for Qwen with CPU offload. The sampling interval was one response.
The two tokenizers and runtimes differ, so decode steps per second
are descriptive. Comparable memory measurements for Open-Neon remain
part of the confirmation run.
