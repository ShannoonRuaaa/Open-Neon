# Independent comparison 02 on the G740

## Candidate

The first confirmation trial found that the native Gemma control was
competitive with the residual models. We reduced the contribution of
the supervised adapter to retain more native behavior. On a 16,384-token
compact context, [calibration](../scale_calibration.py) multiplied each of
the 60 supervised strengths by 0.25, 0.50, 0.75 or 1.0. Query vectors
and Gemma weights stayed fixed. Selection maximized first-token accuracy
on the previous 192 development prompts, breaking ties with lower
full-vocabulary cross-entropy. Native was a control only.

| Mean blend | Development correct | Cross-entropy |
| --- | ---: | ---: |
| Native | 151/192 | 1.1332 |
| 3.75% | 151/192 | 1.0626 |
| 7.50% | 154/192 | 1.0615 |
| 11.25% | 153/192 | 0.9713 |
| 15.00% | 150/192 | 0.9562 |

The [selection record](scale.json) predates generation of the new
holdout. Selection used accuracy, which favored a different scale than
cross-entropy. The new adapter is a scaled copy of the existing
supervised adapter. All original checkpoints are retained.

## Fresh holdout

The primary pair is calibrated 7.5% and Qwen4-35B-A3B UD-IQ4_XS. The
controls are the original supervised Adaptive 15% and native Gemma 4
26B-A4B-IT UD-IQ4_XS. Use all models on the same 60 user prompts, one
greedy attempt each with thinking disabled and no retries or separate
output limit. Both models have 16,384 total positions. Prompt lengths
can vary by tokenizer. Qwen uses CPU offload. Timing includes no model
load time. The GPU metric is the largest observed change in free MiB
from before loading to the end of an individual answer. Sampling can
miss transient peaks.

* [Reasoning](../frontier_reason.py) has 12 problem families and two
  variants each. Two calculations check every reference integer.
* [Python](../frontier_code.py) has 18 functions and 64 cases per function.
  Paired oracle implementations check the expected results. The same
  parser selects the last complete Python code block for every model
  or uses the whole answer if no block is found. No code edits,
  best-of selection or feedback from tests. Bubblewrap runs the
  existing functional grader. Every case must pass.
* [Documents](../frontier_docs.py) has six operations at roughly 4,800,
  8,900 and 13,800 Gemma prompt tokens. Separate audit logs cover
  transfers, parcel routing, ballot tallies, meter exclusions, price
  rules and corrected receipts. The reference is checked again using
  data read back from each shuffled document.
* The [task builder](../frontier_tasks.py) checks prompt uniqueness and
  exact overlap against the previous two benchmark manifests and both
  20,000-example training runs. Related skills can recur. The [grader](../frontier_report.py)
  uses the same final-integer rule as the previous confirmation and
  resamples whole families for paired accuracy intervals. A tie in any
  domain fails the three-domain goal. Never reuse inspected questions
  as fresh confirmation.

## Replay

The [source manifest](source.sha256) identifies the scripts at generation
time. The pinned G740 environment uses llama.cpp b13810, the SM120
runtime, Q8 KV and the [compact window](../window/README.md).
The [model pins](../frontier_run.py) and [Qwen shard hashes](../qwen_fetch.py)
are checked on the host. Use an unused frontier02 output directory and
the exact selected checkpoint for a new run. The original adapter and
score-only records can also be used to reconstruct the scaled strengths.

```bash
bash experiments/attnres/frontier.sh
```

The launcher verifies source hashes on resume and before grading. The
first preflight failed before generation because its consistency check
started indexing at 1 instead of 0. The corrected check covers all 61
query slots, including the embedding slot. The prompts and test manifests
were identical across these checks.
