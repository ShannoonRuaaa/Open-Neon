# Supervised Adaptive 15% on the G740

**Fixed 15% remains the general default.** Supervised Adaptive was the
only model to pass every Python task after the fixed longer retries.
It trailed fixed 15% on first-attempt reasoning and inventory questions.
This custom suite is small and reuses some tasks across conditions.

## First attempts

| Model | Direct /30 | Explained /10 | Python /22 | Inventory /15 | Paired /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Gemma | 1 | 7 | 20 | 9 | 10 |
| Fixed 5% | 2 | 8 | 20 | 9 | 11 |
| Fixed 15% | 2 | 8 | 21 | 11 | 11 |
| Fixed 25% | 2 | 7 | 19 | 11 | 11 |
| Adaptive 15% | 2 | 7 | 21 | 10 | 11 |
| Supervised Adaptive 15% | 1 | 7 | 21 | 10 | 11 |

Direct answers have 32 tokens. Explained reasoning repeats a subset with
512 tokens and scores the final number. The long-context prompts range
from 499 to 3,999 tokens. Relative to Adaptive, supervised training lost
the direct distribution question, recovered the 4,000-token ledger and
lost the 2,048-token ledger. The equal paired totals hide that swap.

## Five predetermined retries at 1,024 tokens

| Model | Explained /10 | Python /22 | Median Python steps/s on first attempts |
| --- | ---: | ---: | ---: |
| Native Gemma | 8 | 20 | 89.33 |
| Fixed 5% | 9 | 20 | 73.43 |
| Fixed 15% | 9 | 21 | 73.50 |
| Fixed 25% | 8 | 21 | 73.43 |
| Adaptive 15% | 8 | 21 | 73.49 |
| Supervised Adaptive 15% | 9 | 22 | 73.48 |

The retries replace two programming and three explanation responses.
Supervised Adaptive passed all 49 subarray tests on its first try, a task
every reference missed. Its decoder answer was cut off at 384 tokens.
At 561 tokens it passed all 50 tests, completing the 1,066-test suite.
Ordering and elimination succeeded at 900 and 662 tokens respectively.
Optimal play still hit the 1,024-token cap.

All 94 supervised generations ran on the RTX 5060 Ti. Each reference
matched five fresh probes exactly. We regraded the verified G740
archives and retained their original timings. [All 564 scores](scores.jsonl)
use gemma, baseline, candidate, trained25, adaptive and supervised in table order.

## Held-out single-digit answers

| Evaluation | Adaptive CE | Supervised CE | Adaptive correct | Supervised correct |
| --- | ---: | ---: | ---: | ---: |
| Cached branches | 1.1101 | 0.9494 | 151/192 | 150/192 |
| Live inference | 1.1028 | 0.9562 | 153/192 | 150/192 |

Live cross-entropy fell 13.3%. The highest-scoring token was correct
three fewer times. Arithmetic held at 47/64, Python dropped from 47 to
46 and records dropped from 59 to 57. The [methods](METHODS.md)
describe how the frozen branches approximate training gradients.
See the [training history](training.jsonl) and [checkpoint audit](audit.json).

![Average residual blend per layer](strengths.svg)

All 60 query vectors and 60 strengths changed. The strengths span 5.86%
to 23.75% with a 15% mean. On 10,813,440 values the Blackwell residual
implementation had relative L2 error 3.03e-8 against the CPU reference.
All reference hashes and the Gemma 4 26B-A4B-IT IQ4_XS hash were unchanged.

## Use on the prepared G740

```bash
bash experiments/attnres/chat.sh --supervised --limit 1024
```

The checkpoint stays in `.local/experiment/answer15/supervised.pt`.
Use `--adaptive` for the original Adaptive model or omit both flags
for fixed 15%.
