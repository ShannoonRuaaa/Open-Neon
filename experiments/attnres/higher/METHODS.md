# G740 higher-blend protocol

## Checkpoints

Use the prepared G740 checkout of the fork. The calibrated 15% checkpoint is
the new Open-Neon default. It remains separate from the native Gemma server.
Only one loaded model fits on this GPU. Allow the native server to idle before
starting Open-Neon. Commands are relative to the repository root.

```bash
bash experiments/attnres/chat.sh
bash experiments/attnres/chat.sh --checkpoint .local/experiment/progress03/stage1.pt --strength .25
bash experiments/attnres/chat.sh --checkpoint .local/experiment/progress03/stage2.pt --strength .30
bash experiments/attnres/chat.sh --checkpoint .local/experiment/progress03/stage3.pt --strength .40
```

Paths below are under .local/experiment. Model files and hidden-state traces
stay outside Git.

| Arm | Adapter | SHA-256 |
| --- | --- | --- |
| 5% | progress01/stage3.pt | 936373887f82ec41d39f320c1468fb966b4a4b412a4c54d091f922116c908bb6 |
| 15% | progress02/stage2.pt | 5ce19d9a94f767efdef0bbce47f65f172c9bade1d793c803a39bab6625edf34d |
| 25% | progress03/stage1.pt | 2b78882f45db62b8b7a7a2ace605f835eacc478c5fe42418e8f856bfb1a6a2b2 |
| 30% | progress03/stage2.pt | 066bf9f8f0afccbf07963c69a1cdccc58d560861df53f482917d2a913e31aaaf |
| 40% | progress03/stage3.pt | d96801501443fbbdbce4928232c1a2ddcc93f579e4575f7299456c5d91ac320e |

## Training

The 25% fit starts directly from 15%, skipping the earlier 20% branch.
Each later stage loads the preceding best validation state. The layer
prior and query multiplier 0.1 stay fixed. The training loop replays
saved teacher branches on CPU, advancing the mixed stream at the current
strength and detaching between reads. Only the 60 query vectors are optimized
(168,960 values). All three checkpoints passed finite-value and parameter
change checks. No test score participates in checkpoint selection.

Reuse the [frozen traces](../progression/README.md) for 1,536 training and
64 validation prompts. Each stage takes 48 Adam updates with batch size 32,
drawing one cached position per prompt. Seed 740. Validation compares
normalized squared error of reconstructed hidden states after every 12
updates. The objective depends on strength. Compare before and after within
a stage only. All stages selected step 48.

| Stage | Learning rate | Initial validation error | Final validation error |
| --- | ---: | ---: | ---: |
| 25% | 0.00012 | 0.000170645 | 0.000086146 |
| 30% | 0.00008 | 0.000105641 | 0.000066189 |
| 40% | 0.00005 | 0.000088085 | 0.000069675 |

[Training records](prog03.jsonl) and [implementation](../progressive.py).
On a copy with the pinned inputs and no existing progress03 directory,
run `bash experiments/attnres/run.sh progressive higher-fit`. This command
refuses to replace existing stages.

## Comparison

Use the [challenge protocol](../challenge/METHODS.md), with the same GGUF,
SM120 bridge, Q8 KV, 4,096 positions, greedy decoding and prompt definitions.
A pass on a coding task requires every functional case to pass in Bubblewrap.
Scoring does not check asymptotic complexity or the validity of explanations.
The ten explained prompts are a subset of the thirty direct-answer questions.
Four document tasks repeat with different amounts of filler. The suite is a
regression check, not an independent estimate of general model accuracy.

The three reference arms use previously recorded G740 outputs. The runner
verifies all four log hashes and replays five inference probes per arm.
Rolling maximum, distribution counting, a 2,400-token join, grid routes
with explanation and a near-4K ledger matched exactly on text, both token
counts, stop reason and reference answer for all three. A mismatch triggers
a full rerun for that arm. Every new arm runs the full suite. The report
checks task IDs, order, prompt lengths and expected answers across arms
and grades all programs again. Baseline timing comes from the reference run.

In score records, gemma is native, baseline is 5%, candidate is 15%, and
trained25, trained30 and trained40 refer to this training sequence. The
first three runs per arm are the original attempts. Run 4 holds the three
previously selected retries. Run 5 repeats additional coding or explanation
tasks where any arm hit its budget. Retry scores replace the corresponding
attempt for all six arms, with 1,024 tokens available. They never add extra
questions to the denominator.

To repeat on a clean copy with checkpoints but no existing higher outputs,
use the following commands. Omit --fresh to use hash-verified archived
baselines. The runner skips completed arms when resuming.

```bash
bash experiments/attnres/blackwell.sh higher --fresh
bash experiments/attnres/blackwell.sh higher --extended
python3 experiments/attnres/higher_report.py --extended
```

If no extra tasks reach the cap, omit --extended from the report command.
