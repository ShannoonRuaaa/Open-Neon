# Frozen Gemma distillation on the RTX 5060 Ti

Full-history attention at 0.3% recovered all 36 expected prefixes after training.
Native Gemma also got all 36. At 1%, the trained adapter got 16. The experiment
supports better compatibility at low strength. It gives no evidence of an
improvement over native Gemma.

| Strength | Original 12 before / after | Fresh 24 before / after |
| --- | --- | --- |
| Native or disabled | 12 / 12 | 24 / 24 |
| 0.1% | 12 / 12 | 23 / 24 |
| 0.3% | 4 / 12 | 2 / 24 |
| 1% | 0 / 8 | 0 / 8 |
| 100% | 0 / 0 | 0 / 0 |

The original set has 17 target tokens and the fresh set has 58. These are short,
teacher-forced prefix checks, with no penalty for trailing text. The fresh set
was written after the first evaluation and used without changing the checkpoint.
At 0.3% the trained mean token NLL on it was 0.001203 vs 0.0000205 for native.
On the separate ice prompt the trained 0.3% answer correctly described lower
density but joined “space” and “as”. The untrained 0.3% answer was incoherent.
See [original](eval01.jsonl) and [fresh](fresh01.jsonl) outputs.

## Method

The GPU runs the read-only IQ4_XS teacher. CPU PyTorch fits each of 60 queries
separately to the native post-add hidden state from the corresponding site.
Only the queries are optimizer parameters. No labels, Gemma gradients, layer
scale fitting or block-history training are used. Each prompt contributes six
evenly spaced positions. Fit uses 48 prompts, Adam at 0.0004, 48 updates per
site, batch size 12 and seed 740. Every eight steps, retain the best query on
eight validation prompts, including initialization as a candidate. Validation
error averages squared error divided by target squared norm over tokens and
sites. It fell from 1.67548 to 0.42653. This is a selection metric, not a test
score. [Per-site rows](validation.json) contain index, initial error, best error
and selected step. All 60 queries changed, totaling 168,960 elements.

## Repeat

Follow the [parent setup](../README.md) and let the server unload before running.
Use a new directory for each fit. The original checkpoint remains outside Git
in .local/experiment/fit01/queries.pt on the training host.

```bash
out=.local/experiment/repeat01
bash experiments/attnres/run.sh train "$out"
bash experiments/attnres/run.sh train "$out" --evaluate
bash experiments/attnres/run.sh train "$out" --fresh
bash experiments/attnres/run.sh --mode full --strength .003 --checkpoint "$out/queries.pt" --prompt "Why is the sky blue?"
```

The pretrained GGUF SHA-256 before and after was
`babd1e389d386352f71600765d37390f7dc993fbfad6725caccf996ffe34aecf`.
The saved adapter SHA-256 was
`28c19884b34a9f2d10c626f357ae6049a909b7a5d640e23f23e320143ebf569d`.
