# Open-Neon Adaptive 15% on the G740

**Keep fixed 15% as the default.** Adaptive matched or exceeded native
Gemma's first-attempt score in all five columns.
Against fixed 15% it lost the 2,400-token inventory sum and the circular
elimination question with explanations. No item changed from fail to pass
relative to fixed 15%. Both losses ended normally, and elimination still
failed with a larger output budget.

## First attempts

| Model | Direct /30 | With explanation /10 | Python /22 | Inventory /15 | Paired /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Gemma | 1 | 7 | 20 | 9 | 10 |
| Fixed 5% | 2 | 8 | 20 | 9 | 11 |
| Fixed 15% | 2 | 8 | 21 | 11 | 11 |
| Fixed 25% | 2 | 7 | 19 | 11 | 11 |
| Adaptive 15% | 2 | 7 | 21 | 10 | 11 |

This custom suite reuses questions across conditions. The explanation
column scores the final number on a subset of the direct questions.
Python requires passing every test per task. Long-context prompts span
499 to 3,999 tokens. On the nine prompts over 3,500 tokens, fixed 5%
scored 8/9 and all others scored 7/9. Small differences here warrant
a larger independent evaluation before claiming general improvements.

## Longer output budgets and timing

Replacing five designated responses per model with 1,024-token retries
gives the following scores. Timings are median first-attempt Python decode
steps per second, measured separately for each model.

| Model | With explanation /10 | Python /22 | Steps/s |
| --- | ---: | ---: | ---: |
| Native Gemma | 8 | 20 | 89.33 |
| Fixed 5% | 9 | 20 | 73.43 |
| Fixed 15% | 9 | 21 | 73.50 |
| Fixed 25% | 8 | 21 | 73.43 |
| Adaptive 15% | 8 | 21 | 73.49 |

All 94 Adaptive generations ran on the RTX 5060 Ti 16 GB. For each
reference, five fresh generations exactly matched the archived G740
outputs. We reused the four verified archives, including their timings,
and rescored all 470 responses. The [scores](scores.jsonl) use the
identifiers gemma, baseline, candidate, trained25 and adaptive in table order.

## What changed during training

The frozen teacher was Gemma 4 26B-A4B-IT UD-IQ4_XS. The new adapter started
from trained 15% and updated 169,020 parameters over 625 batches. The
20,000 unique prompts included 8,000 Dolly instructions and 4,000 each of
numerical, Python and record tasks. The longest training prompt had 56
tokens. The loss used one hidden state position per prompt, without
answer labels. See the [methods](METHODS.md) and [training history](fit-adaptive.jsonl).

![Residual strength by layer, after attention and after the feed-forward network](strengths.svg)

The model assigned roughly 19% to early layers and 6–7% to layers 21–28,
then returned to about 19% in the final layer. The [60 strengths](strengths.csv)
are fixed at inference and average 15% across the model.

### Held-out hidden-state error

Four of 128 validation prompts appeared in earlier adapter training.
Removing them gives the following [audit results](audit.json) on 124
prompts. Lower normalized squared error means a closer match to native
Gemma's cached residual stream.

| Query vectors | Strengths | Error |
| --- | --- | ---: |
| Previous | Fixed | 1.193e-4 |
| Previous | Learned | 8.737e-5 |
| New | Fixed | 7.979e-6 |
| New | Learned | 4.151e-6 |

The full adapter cut error by 96.5% relative to fixed 15%. The middle
rows swap components after training. These diagnostics cannot isolate
the effect of the learned strengths on live task accuracy.

## Run on the prepared G740

```bash
bash experiments/attnres/chat.sh --adaptive
```

Omit `--adaptive` for the default fixed 15%. The checkpoint is local to
the experiment at `.local/experiment/adaptive15/adaptive.pt`. Its SHA-256
is `86de61256e9a34052fef5df1e7231ff11797f7de79c7c8c7fbd1db482b17618a`.
The frozen model and all reference checkpoints retained their original
hashes. On 10,813,440 values the SM120 residual implementation agreed
with the CPU reference to relative L2 error 3.14e-8.
