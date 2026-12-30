# Independent comparison 01

The development suite selected fixed 15% as the primary candidate before
generation. The comparator is [Qwen4-35B-A3B UD-IQ4_XS](../qwen4/PROTOCOL.md).
Native Gemma 4 26B-A4B-IT UD-IQ4_XS and supervised Adaptive 15% are controls.
All four arms use the same 64 user prompts and exactly one scored attempt.
The G740 uses llama.cpp b13810 on one RTX 5060 Ti 16 GB. No checkpoint is
updated during evaluation.

The [generator](../confirm_tasks.py) uses seed 740411. It cross-checks
reference answers by enumeration or alternative calculations and reconstructs
long-context answers from the serialized records. The [Python suite](../confirm_code.py)
uses two reference implementations per function and 1,149 test cases. Cases
include empty inputs where allowed, negative values and duplicates.
These are small functional tests. They cannot prove asymptotic complexity.
Programs must pass every case in the existing Bubblewrap sandbox.

| Domain | Count | Scoring |
| --- | ---: | --- |
| Reasoning | 24 | Eight families, three variants each. Correct final integer |
| Python | 16 | Sixteen different functions. All hidden cases must pass |
| Long context | 24 | Six families, two variants at each of two document sizes |

Long documents contain independent module, routing, probe, engine, panel and
class records. They target about 2,100 and 3,450 Gemma input tokens. Token
counts differ with Qwen's tokenizer. Reasoning and document prompts ask for
a brief justification and a final answer line. The integer grader accepts a
standalone number on the final line, optional Answer label, Markdown emphasis
and thousands separators. It does not grade the explanation.

## Output budget change

The initial fixed 15% run used per-task caps. The user requested removal
during generation. The original queue was stopped and outputs isolated in
`.local/experiment/confirm01`. No answers were graded or used for tuning.
All models ran from scratch for the comparison in
`.local/experiment/confirm_open01`. Only the limit field of the task
manifest changed. The user prompts, test cases and candidate stayed fixed.

Generation is greedy, with no tools, hidden thinking disabled, no per-task
output limit, no context shifting and 4,096 total positions per model.
Gemma generates until end-of-turn or context exhaustion. Qwen uses
`--predict -1` with no API max_tokens field. The remaining context after
tokenization is the physical generation boundary. A length stop counts as
an attempt and is reported. A new attempt is never substituted.

## Interpretation

Report accuracy, paired wins and losses, completion lengths, context stops,
median decode steps per second and maximum sampled device memory increase
above idle. Device memory is measured after each response and can miss
transient peaks. Qwen uses CPU offload. Different tokenizers, timing APIs
and execution backends limit rate comparisons.

The [grader](../confirm_report.py) resamples whole problem families 10,000
times for approximate percentile intervals for the difference in accuracy.
The small number of families limits certainty. A tie in any domain fails
the [three-domain target](../qwen4/PROTOCOL.md). Once inspected, this set
becomes development data and must never be reused as fresh confirmation.

## Reproduction

From the prepared G740 repository with the pinned Qwen files and original
Gemma checkpoints, run `bash experiments/attnres/confirm.sh`. Use an empty
confirm_open01 directory for independent regeneration. The runner checks
source hashes and resumes unfinished files when present. Keep the native
chat service idle during GPU use.

- Prompt manifest SHA-256 `65a35b13d88fed4d116f7d8817da48f377db16b6210b95f6d27e70e72f50de2d`
- Test manifest SHA-256 `bf88ee61925c41134527dd02f57c1cbdd69ffd35cb425d2fdbaf3edd0e9d2e0f`
