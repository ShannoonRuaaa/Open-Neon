# PaperLib proof-completion pilot

This pilot is separate from the Qwen comparison. It trains a rank-eight
update to the final hidden state of the calibrated 7.5% Open-Neon model.
The Gemma GGUF, residual queries, strengths and vocabulary projection
remain unchanged. No pilot weights were used in the primary 16K trial or
its replay.

## Corpus

The [extractor](../paperlib_data.py) reads Google DeepMind's
[Euclidean geometry modules](https://github.com/google-deepmind/formal-papers/tree/829bf655c57354b315b04986a4be2a6d4e7388a4/PaperLib/Geometry/Euclidean)
under [Apache 2.0](https://github.com/google-deepmind/formal-papers/blob/829bf655c57354b315b04986a4be2a6d4e7388a4/LICENSE).
The original files, Google copyright notices and license stay with the
local corpus. The pipeline checks Git blob IDs, extracts short theorem
or lemma continuations after the tactic introducer and removes duplicate
proof bodies. It skips files matching explicit gap and axiom markers.
A text filter cannot exclude every transitive dependency or establish
that an extracted fragment compiles on its own.

The 166 files yielded [2,524 distinct fragments](data.json). After
tokenization, length and boundary checks, 1,103 training and 273
development examples qualified. A deterministic sample selected 512
training and 128 development examples with disjoint module families.
The model saw the declaration and the correct preceding proof tokens.
Cross-entropy covers only the continuation. Inputs use at most 128
positions, with the final next-token target stored separately.

## Measurements on shann-G740

| Configuration | Correct next tokens /4,509 | Accuracy | Cross-entropy |
| --- | ---: | ---: | ---: |
| Calibrated 7.5% | 2,226 | 49.37% | 3.8518 |
| Plus proof adapter | 2,606 | 57.80% | 2.2550 |

The [live evaluation](live.json) measures teacher-forced token prediction.
It cannot establish theorem-proving success or an improvement in general
reasoning. Lean 4.37.0 and Lake were installed on the G740. A separate
toolchain smoke test compiled an axiom-free natural-number theorem and
rejected a false equality. This experiment did not recompile PaperLib
or kernel-check model completions.

The [trainer](../proof_train.py) collects final states with the GPU.
On CPU it fits two 8 by 2,816 matrices for 45,056 parameters, using
one pass through 17,136 proof tokens, AdamW, learning rate 0.00035,
weight decay 0.01 and batches of up to 64 tokens. It projects the
updated state through the frozen GGUF output head. The [CUDA path](../proof_tail.cu)
matched the CPU update on the first development sequence with relative
error 2.17e-8. See the [training metrics](training.json) for the
checkpoint digest.

## Reproduction

Use a prepared G740 checkout, the calibrated checkpoint, the previously
built vocabulary and answer head libraries, and a fresh paperlib01 output
directory. The pilot uses an isolated library with NEON_PROOF enabled.
The measurement binaries for the primary trial have this feature disabled.

```bash
python3 experiments/attnres/paperlib_data.py
bash experiments/attnres/proof.sh build
bash experiments/attnres/proof.sh prepare
bash experiments/attnres/proof.sh trace
bash experiments/attnres/proof.sh train
bash experiments/attnres/proof.sh evaluate
```
