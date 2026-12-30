# Progressive training from the calibrated 5% baseline

The G740 chat launcher and Blackwell CLI default to the original 5% calibration
(progress01/stage3.pt, progress01/prior.pt and query multiplier 0.1).
Native Gemma is the second reference. The three new checkpoints are optional.

| Configuration | Prefix /84 | Whole answer /40 | Prefix NLL per token | Median decode steps/s |
| --- | ---: | ---: | ---: | ---: |
| Native Gemma | 76 | 27 | 0.2148 | 91.8 |
| Calibrated 5% | 77 | 26 | 0.1695 | 74.8 |
| Old queries at 10% | 78 | 25 | 0.1655 | 74.4 |
| Trained 10% | 75 | 27 | 0.2380 | 74.8 |
| Old queries at 15% | 76 | 24 | 0.2124 | 74.8 |
| Trained 15% | 76 | 27 | 0.2227 | 74.8 |
| Old queries at 20% | 77 | 25 | 0.1950 | 74.8 |
| Trained 20% | 75 | 27 | 0.2339 | 74.9 |

The 15% stage matched the native pass/fail pattern on both sets. Compared with
5%, it lost one prefix and gained one whole answer. All variants missed all ten
Python slicing tasks. The small differences do not demonstrate a general gain.

## Method

The [previous experiment](../progression/README.md) supplied the frozen traces
of 1,536 training prompts and 64 validation prompts. This continuation applies
the fitted prior and 0.1 query multiplier during training and evaluation.
Each stage starts from the previous best validation checkpoint. Adam updates
only the 60 raw query vectors (168,960 parameters), using 48 batches of 32
prompts per stage and learning rates 0.0003, 0.0002 and 0.0001. Training
replays cached teacher branches on CPU and detaches the stream between reads.
The [validation log](prog02.jsonl) measures reconstruction error at each
stage's own strength. The Gemma, original query and prior hashes were unchanged.

The [live comparisons](eval02.jsonl) ran on the RTX 5060 Ti using 512-token
contexts. The original 84 prompts use teacher-forced prefix scoring. The
40 new prompts use greedy decoding with a 16-token limit and exact string
comparison after trimming outer whitespace. Each of arithmetic, median,
Python slice and time addition contributes ten prompts. Speed is the median
of three separate short prompts, excluding prefill. CUDA reads passed direct
PyTorch comparisons at all four strengths, with relative L2 errors below 4e-8.

## Run on the prepared G740

Allow the original server to idle and run only one GPU job at a time.
From the repository root, run the default or select an optional trained stage.

```bash
bash experiments/attnres/chat.sh
bash experiments/attnres/chat.sh --checkpoint .local/experiment/progress02/stage2.pt --strength .15
```

Stages 1, 2 and 3 correspond to .10, .15 and .20. Re-evaluate all eight
variants with `bash experiments/attnres/blackwell.sh continuation`. The data
and checkpoints live outside Git. On a fresh copy of the original G740
experiment with its pinned progress01 files, train once using
`bash experiments/attnres/run.sh progressive continue-fit`. The command
refuses to overwrite an existing progress02 directory. To reproduce the
earlier uncalibrated Blackwell CLI defaults, pass `--plain --strength .003`.
