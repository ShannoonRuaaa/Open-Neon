# Adaptive 15% on the G740

## Model and data

This experiment starts from the [trained 15% queries](../continuation/README.md)
and the prior fitted to Gemma's layer scales. It uses the same frozen
Gemma 4 26B-A4B-IT UD-IQ4_XS GGUF as the earlier G740 tests. CUDA handles
frozen teacher inference and live generation. CPU PyTorch fits 60 vectors
of width 2,816 and 60 scalar parameters, or 169,020 parameters total.

The [collector](../adaptive_collect.py) uses seed 150740 and the pinned
[Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
dataset by Databricks, licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
It deduplicates case-folded, whitespace-normalized prompts and keeps
context-free instructions and deterministic synthetic examples. These
are inputs for hidden-state distillation. There are no answer labels or
direct rewards for producing correct answers.

| Source | Training | Validation |
| --- | ---: | ---: |
| Dolly instructions | 8,000 | 32 |
| Generated numerical tasks | 4,000 | 32 |
| Generated Python expressions | 4,000 | 32 |
| Generated record questions | 4,000 | 32 |
| Total | 20,000 | 128 |

The 20,000 training prompts are distinct within this run. The older fixed
adapter had already seen 1,247 of them and four of the 128 validation
prompts. The [audit](../adaptive_audit.py) additionally reports the 124
validation prompts outside that prior training sample. No validation or
benchmark result is used for checkpoint selection.

Sequences have distinct cache IDs and positions reset at zero. For two
initial sequences, paired and individual encodings had a median per-site
cosine similarity of 0.99978. Across all prompts, one position per sequence
was recorded, either at the end of user content or at the generation
boundary. The training portion comprised 465,631 input tokens, 7–56 per
example. Long-context generalization is measured separately. The isolated
collector saves only the scaled embedding and 60 post-norm branch outputs
at that position in BF16. It uses about 6.5 GiB of storage.

## Fitting method

At initialization every read has a 15% blend. Let u be the vector of learned
scalar parameters after tanh. Each site gets 0.15 + 0.07 × (u_i − mean(u)).
This keeps the mean at 15%, prevents all sites shrinking toward zero and
bounds each strength between 1% and 29%. Strengths are fixed across prompts
after fitting. The attention distribution over the history remains sensitive
to each token's representation.

The [training loop](../adaptive_fit.py) reconstructs teacher states from
the cached branches and native scale prior. For each site, it blends the
scaled sum with a learned attention read, using a 0.1 query multiplier.
The loss propagates through all 60 residual updates with the branch outputs
held fixed. It uses a lower-triangular matrix for the recurrence and checks
against a sequential implementation at initialization and completion.
This approximation avoids backpropagation through the quantized backbone.
Live evaluation recomputes the actual branches at every token.

One epoch uses 625 batches of 32, Adam learning rates 0.00004 for queries
and 0.012 for strengths, and gradient clipping at norm 10. The objective is
10,000 times mean squared reconstruction error normalized by squared
teacher norm, plus 0.02 times mean squared gate deviation in units of 0.07.
The final checkpoint contains the queries and strengths after all updates.

## Repeat

Use a clean copy of the prepared G740 workspace with the pinned GGUF,
Dolly JSONL, headers, b13810 runtime, CUDA 13.5, Python environment and
reference checkpoints. Setup details are in the [earlier run](../progression/README.md).
Keep the native server idle while GPU jobs are active. Work files and
raw model output stay under .local/experiment/adaptive15. Run from the
repository root and avoid overwriting an existing run.

```bash
bash experiments/attnres/adaptive.sh collect
bash experiments/attnres/adaptive.sh fit
.local/experiment/py/bin/python experiments/attnres/adaptive_audit.py
bash experiments/attnres/blackwell.sh --adaptive --check-reads
bash experiments/attnres/blackwell.sh adaptive-bench
python3 experiments/attnres/adaptive_report.py
```

A fresh benchmark directory and the --fresh option after adaptive-bench
force regeneration of all references. Otherwise the runner checks the
archived output digests, repeats five representative prompts per arm and
requires exact text, token counts, termination and target matches. Missing
or mismatching archives trigger full regeneration. Each model sees the
same task order, prompt budget and greedy decoding with 4,096-token context
and Q8 KV.

The [challenge methods](../challenge/METHODS.md) describe the grading
rules. All code runs inside a Bubblewrap sandbox with 1,066 functional
tests across 22 tasks. Three original retries and two [additional
retries](../higher/METHODS.md) are fixed in advance for all five arms.
The explanation subset overlaps the 30 direct-answer questions. Long
context includes repeated facts at different lengths. No pooled total is
reported because the categories are not independent.
