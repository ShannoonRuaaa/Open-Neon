# G740 test of the 15% residual adapter

The 15% checkpoint led the first-pass coding and inventory tests. It tied
5% on reasoning and on the length-controlled test. The small differences
and mixed outcomes near 4,000 tokens support keeping the existing default
while evaluating 15% on representative work.

| First attempt | Native Gemma | Calibrated 5% | Trained 15% |
| --- | ---: | ---: | ---: |
| Direct numeric reasoning | 1/30 | 2/30 | 2/30 |
| Same first ten, number only | 0/10 | 1/10 | 1/10 |
| Same first ten, explanation allowed | 7/10 | 8/10 | 8/10 |
| Python functions passing every test | 20/22 | 20/22 | 21/22 |
| Inventory tasks | 9/15 | 9/15 | 11/15 |
| Fixed records at three lengths | 10/12 | 11/12 | 11/12 |
| Median code decode steps/s | 89.3 | 73.4 | 73.5 |
| Median prompt evaluation near 4,000 tokens | 2.60 s | 3.06 s | 3.06 s |

These are overlapping diagnostics. The explanation condition scores the final
integer only. Producing an immediate number was much less reliable than
allowing room for a short explanation. Neither format proves the underlying
argument is valid.

## What changed

* All models missed the shortest-subarray task on two inputs with negative
  numbers. At 5%, the signed partition function also failed 16 of 48 tests.
  The native grid traversal was incomplete at the 384-token cap. The 15%
  model passed both of those tasks.
* Every model passed all direct inventory lookups. The 15% gain came from a
  dispatch join and a three-shipment sum at about 2,400 tokens. All three
  reported unit counts instead of bin IDs on the ready-stock filter.
* On the matched record test, only the ledger produced errors. Native Gemma
  missed it near 512 and 4,000 tokens, 5% missed it near 512 and 15% missed it
  near 4,000. The longest individual prompt was 3,999 tokens.

## Matched retries

All models repeated the obstacle-grid function, job ordering and circular
elimination questions with a 1,024-token cap. Substituting those responses
left coding scores unchanged. Numeric accuracy on the explanation subset
rose to 8/10 for Gemma and 9/10 for both adapters. All three solved the
ordering problem given more room. Gemma still exhausted the budget on
the grid traversal and elimination questions.

The four runs contain 276 generations including repeats. The 15% model
scored 22/27 across the two long-context sets, compared with 20/27 at
5% and 19/27 for native Gemma. These 27 prompts include repeated questions
at different lengths, so they should not be treated as independent samples.

The early coding score was corrected after one reference fixture was mutated
by a later test. The final report snapshots each input, independently verifies
rectangle areas and requires all 1,066 functional checks to be present.

See [methods and reproduction commands](METHODS.md) and [per-task metrics](scores.jsonl).
Raw outputs stay under the G740 checkout's ignored .local/experiment directory.
