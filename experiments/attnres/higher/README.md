# G740 comparison of the 25%, 30% and 40% checkpoints

**Keep 15% as the default.** It passed more coding tasks on the first
attempt than any higher setting. The higher blends gave no gain on the
27 long-context prompts or the 30 direct numerical questions.

## First attempts

| Arm | Direct numbers /30 | Explanation allowed /10 | Python /22 | Long context /27 | Median code decode steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Gemma | 1 | 7 | 20 | 19 | 89.3 |
| 5% | 2 | 8 | 20 | 20 | 73.4 |
| **15% default** | **2** | **8** | **21** | **22** | **73.5** |
| 25% | 2 | 7 | 19 | 22 | 73.4 |
| 30% | 2 | 7 | 20 | 22 | 73.5 |
| 40% | 2 | 8 | 19 | 22 | 73.4 |

The ten explanation prompts repeat a subset of the 30 questions. Only the
final number is scored. Direct responses were capped at 32 tokens, explained
responses at 512 and code at 384. Keep the columns separate.

* The 15%, 25%, 30% and 40% arms all missed the same five long-context
  cases. These were revision priority near 1K, selecting the correct bin
  at all three lengths and a ledger calculation near 4K.
* Every model missed the shortest-subarray task with negative inputs.
  The 30% and 40% submissions also failed 13 of 48 weighted scheduling
  checks. At 25% and 40%, the digit-decoding function ran out of tokens.
* The short-answer condition was especially weak. Each adapter solved only
  the same two coin-distribution questions. Allowing explanation made a
  larger difference than increasing the blend.

## Longer response budget

Five tasks hit a limit for at least one arm. Repeating these tasks with
1,024 tokens for every arm gives the following replacement scores.

| Arm | Explanation allowed /10 | Python /22 |
| --- | ---: | ---: |
| Native Gemma | 8 | 20 |
| 5% | 9 | 20 |
| 15% | 9 | 21 |
| 25% | 8 | 21 |
| 30% | 8 | 20 |
| 40% | 8 | 20 |

The 25% adapter recovered grid traversal and digit decoding. Both 25% and
40% used 556 output tokens for digit decoding, compared with 164 for 15%.
The 40% model still ran out of space on the game problem at 1,024 tokens.

The trial uses the same custom prompts as the earlier evaluation. Baseline
outputs were verified by hash and five exact replay matches per arm, then
regraded with the new checkpoints. Each new arm ran the full challenge.
There are 564 score records including retries. Small gaps are insufficient
evidence of a general capability difference. The Gemma file, 5% and 15%
checkpoints and prior retained their original SHA-256 hashes. Direct CPU and
SM120 read comparisons passed at 15%, 25%, 30% and 40%, with relative L2
errors below 5.1e-8 on 10,813,440 values per configuration.

See [methods and launch commands](METHODS.md), [validation losses](prog03.jsonl)
and [per-prompt results](scores.jsonl).
