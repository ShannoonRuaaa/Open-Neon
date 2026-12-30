# Matched challenge on the G740

This is a custom diagnostic suite, with synthetic prompts, deterministic reference
answers and no retrieval tools. It is not a score on an external leaderboard.
Each arm runs the same prompts once with greedy decoding in a fresh KV cache.
The original 84 questions and 40 whole-answer questions are excluded.

## Frozen settings

* NVIDIA RTX 5060 Ti 16 GB, SM120, llama.cpp b13810, 4096 positions, Q8 KV.
* Native Gemma 4 26B-A4B-IT IQ4_XS, calibrated 5% (progress01/stage3.pt)
  and trained 15% (progress02/stage2.pt). Both adapters use progress01/prior.pt,
  query multiplier 0.1, full history and the same Blackwell implementation.
* The model order is native, 5%, 15% in each run. Prompt counts and encoded
  lengths are checked between arms. Timing includes token evaluation and
  excludes loading. Generated token counts depend on the model.
* No adapter fitting or changes to the default launcher during testing.

## Scoring

1. **Reasoning.** Three variants each of ten problems about arrangements,
   modular arithmetic, lattice paths, nonadjacent selection, distributions,
   partial orders, circular elimination, colored draws, inclusion-exclusion and
   optimal play. Direct responses require a single integer with 32 tokens available.
   The explanation condition repeats the first variant of each problem, with
   up to 512 tokens and a final answer line. Only the numeric answer on that
   line is scored. This condition was added after seeing low direct-answer
   scores. It is a paired subset and should not be added to the 30.
2. **Coding.** One Python function per prompt, 384 tokens. Six harder tasks
   supplement the initial 16. Every task must pass all its functional tests.
   Tests include randomized small cases from fixed seeds and chosen boundary
   conditions. A complete code fence can be stripped. No manual code edits.
   Bubblewrap isolates execution from the network and home directory using
   read-only system binaries, temporary storage, process and CPU limits. Tests
   do not certify asymptotic complexity. The grader snapshots inputs and
   cross-checks rectangle areas independently after a shared-matrix issue
   surfaced during preliminary scoring.
3. **Long context.** Five inventory questions per length band, measuring
   lookup, joins, revision priority, sum and conditional selection. Facts vary
   between lengths in this set. A second set holds the four target questions
   and answers fixed at three lengths, varying unrelated records only. This
   tests middle lookup, linked records, conditional selection and a ledger.
   All require the exact integer. Each question gets 32 output tokens.
4. **Cap diagnostic.** If any model hit the output limit in the added tasks,
   repeat that task for all models with 1,024 output tokens. Keep original
   results. Replacement scores count each repeated question once and measure
   sensitivity to truncation. A model can still exhaust the larger budget.

## Reproduce on the prepared machine

Run from the fork root after the baseline has released GPU memory. Keep the
original model and training checkpoints under .local. Use a fresh output
directory and run one model job at a time. The local logs contain untrusted
generated code. Use the sandbox grader on Linux with Bubblewrap and prlimit.

```bash
set -e
out=$(mktemp -d .local/experiment/benchmark.XXXXXX)
run=experiments/attnres/blackwell.sh
bash "$run" challenge > "$out/challenge01.jsonl"
bash "$run" challenge --extra > "$out/challenge02.jsonl"
bash "$run" challenge --paired > "$out/challenge03.jsonl"
bash "$run" challenge --retry "$out/challenge02.jsonl" > "$out/challenge04.jsonl"
python3 experiments/attnres/challenge_report.py "$out" 4 "$out/scores.jsonl"
```

For a fresh run with no truncation, skip the retry command and pass 3 to the
report. Sources include [prompts](../challenge.py), [functional tests](../grade_challenge.py)
and the [report generator](../challenge_report.py).
