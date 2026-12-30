# Supervised answer training on the G740

## Objective

Start with the [Adaptive 15% adapter](../adaptive/README.md). Freeze the
Gemma 4 26B-A4B-IT UD-IQ4_XS GGUF, output normalization, output projection,
layer scales and key normalization. Fit 60 query vectors of width 2,816
and 60 scalar offsets. Set each blend to its previous value plus 0.035
times the difference between its tanh offset and the mean tanh offset.
During this run the strengths stayed positive, with a fixed 15% mean.
They are shared across prompts at deployment.

The [collector](../answer_collect.py) uses seed 740151. Each answer
occupies exactly one token after the standard chat prompt. No prompt
tokens or end-of-turn tokens contribute to loss. All targets are digits.
The generator checks for duplicate prompt strings and token sequences.
The [audit](../answer_audit.py) independently recomputes answers and
checks checkpoint changes. The benchmark checks encoded prompt overlap
against the manifest, skipping prompts longer than the collector can encode.

| Family | Train | Validation | Examples of tasks |
| --- | ---: | ---: | --- |
| Arithmetic and position | 8,000 | 64 | Remainders, units digits, counts |
| Python evaluation | 6,000 | 64 | Indexing, sums, sorting, bitwise operations |
| Short record lookup | 6,000 | 64 | Latest value with possible revisions |

The 20,000 prompts contain 1,029,378 tokens. Inputs across both splits
have 32–72 tokens. These examples supervise short answers. Writing
functions, giving explanations and reading thousands of tokens are
transfer tests. The validation prompts use the training templates with
different values.

## Computation

The RTX 5060 Ti 16 GB runs llama.cpp b13810 in independent sequences.
For the last input token the collector saves the scaled embedding and
60 post-normalization branch outputs in BF16. The [trainer](../answer_fit.py)
runs on CPU using PyTorch, and [reads](../answer_head.cpp) the full
frozen output head from the same GGUF. It differentiates the residual
recurrence with the 60 branch outputs held constant. The gradient omits
how earlier residual changes would alter later Gemma branches. Live
evaluation recomputes those branches.

The trainer checks the vectorized final state against the sequential
recurrence. On the first two validation prompts, reconstructed native
logits matched both top tokens with cosine similarities above 0.99999.
Scores use RMS normalization with epsilon 1e-6, the model's final norm
weights, all 262,144 output rows and a tanh soft cap of 30.

One pass takes 625 Adam updates with batch size 32. Learning rates are
0.00003 for queries and 0.003 for offsets. The objective adds two penalties
to mean full-vocabulary answer cross-entropy. They are 0.005 times mean
squared query drift in units of 0.001 and 0.01 times mean squared raw
offset. Gradient norm is clipped at 1. The endpoint is fixed in advance
at 20,000 examples. No benchmark results select weights.

## Reproduction

Use the prepared G740 environment from the previous run with all five
reference models and an unused `.local/experiment/answer15` directory.
Reserve at least 8 GiB of free disk for traces and keep other GPU models
idle. Run from the repository root.

```bash
bash experiments/attnres/answer.sh collect
bash experiments/attnres/answer.sh audit --data
bash experiments/attnres/answer.sh fit
bash experiments/attnres/answer.sh audit
bash experiments/attnres/answer.sh bench
```

The CPU fit can overlap collection once the first 224 prompts are ready.
The benchmark uses the [same tasks and grading](../challenge/METHODS.md)
and [five fixed retries](../adaptive/METHODS.md). To generate every arm
afresh use `bench --fresh` with a new challenge directory. Otherwise only
digest-verified archives with five exact probe replays qualify for reuse.
The live validation check runs all 192 prompts for each Adaptive model,
scoring the first token over the entire vocabulary.
