# Progressive full-history residuals on Blackwell SM120

Run from the repository root on the prepared Linux RTX 5060 Ti machine.

```bash
bash experiments/attnres/chat.sh --prompt "Why is the sky blue?"
bash experiments/attnres/chat.sh
bash experiments/attnres/chat.sh --serve
```

Choose one command at a time. The console accepts independent prompts.
The last command starts a single-user loopback API at 127.0.0.1:8095.
POST JSON to /v1/chat/completions with a messages list and temperature 0.
It accepts text history and greedy nonstreaming requests. No browser UI,
vision, audio, tools or speculative decoding are included in this adapter.
Use Ctrl+C to release the GPU. Let the original port 8094 server sleep first
and avoid sending it requests while this model is loaded. The two copies
do not fit together. The 4096-token chat preset uses Q8 KV and chunked prefill.
In testing the API returned 518 for 37 times 14, recalled Tulip in two turns,
and recovered apricot from a 3639-token prompt. Only 252 MiB VRAM remained.

## Results

The [paired evaluation](prog01.jsonl) scores exact teacher-forced answer
prefixes across 36 short prompts. Native IQ4_XS and the zero-strength control
matched at every scored logit. Each row below uses that stage's saved queries
at all three inference strengths.

| Query checkpoint | 0.3% | 1% | 5% |
| --- | ---: | ---: | ---: |
| Previous fit on 48 prompts | 36 | 16 | 0 |
| After 0.3% | 36 | 22 | 0 |
| After 1% | 36 | 25 | 0 |
| After 5% | 36 | 26 | 0 |

Training alone failed to recover 5%. A separate calibration uses the first
32 training examples to estimate the positive scalar applied by Gemma after
each residual addition. At read i, coefficient c for a contribution is the
product of the scalars from its insertion through i. With query multiplier t,
the read is sum(c) times the weighted average of the unscaled history using
softmax(log(c) + t * query dot RMSNorm(history)). At t=0 this algebraically
reconstructs the ordinary scaled sum. This early run used t=0.1 with a 5%
blend. This keeps the learned perturbation small. It is a different adapter
from plain full-history AttnRes at 5%.

[CUDA controls](control01.jsonl) include a fixed additional 48 questions.
Each category contains 12 generated cases of multiplication, modulo, string
reversal or rank selection. The same exact-prefix rule applies.

| Variant | Original 36 | Additional 48 |
| --- | ---: | ---: |
| Native | 36 | 40 |
| Plain 5%, t=1 | 0 | 0 |
| Plain 5%, t=0.1 | 0 | 0 |
| Calibrated 5%, t=1 | 34 | 23 |
| Calibrated 0.3%, t=0.1 | 36 | 40 |
| Calibrated 1%, t=0.1 | 36 | 40 |
| Calibrated 5%, t=0.1 | 36 | 41 |

The single additional success was a modulo question. This small targeted
test does not establish a general quality gain.

[Speed samples](bwfinal.jsonl) use a 512-token FP16 cache, greedy decoding,
three short prompts, at most 32 tokens, prefill excluded, graphs and fusion
disabled for comparability. The median was 91.85 decode steps/s for native,
45.76 for CPU reads and 74.81 for CUDA reads. These timings are specific to
this harness. CPU and GPU selected the same 75 scored tokens but the maximum
logit difference was 3.46. Isolated reads on the same validation states
had relative L2 error 1.995e-8 and max absolute difference 3.052e-5 across
10,813,440 values. Free generation can differ.

## Reproduce

Follow the parent setup and the earlier distillation to create
.local/experiment/fit01/queries.pt. Use the b13810 runtime and CUDA 13.5
nvcc on Linux SM120. Files in .local stay out of Git. Collecting requires
about 4.1 GiB beyond the existing runtime and weights. Use a fresh experiment
directory for a clean repeat. Collection reuses completed shards and fitting
writes stage1.pt to stage3.pt in .local/experiment/progress01.

```bash
base=https://huggingface.co/datasets/databricks/databricks-dolly-15k
rev=bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a
wget -O .local/experiment/dolly.jsonl "$base/resolve/$rev/databricks-dolly-15k.jsonl"
bash experiments/attnres/run.sh progressive
bash experiments/attnres/run.sh progressive fit
bash experiments/attnres/run.sh progressive test
bash experiments/attnres/run.sh progressive calibrate
bash experiments/attnres/blackwell.sh controls
opts=(--checkpoint .local/experiment/progress01/stage3.pt --strength .05 --prior .local/experiment/progress01/prior.pt --query-scale .1)
bash experiments/attnres/blackwell.sh "${opts[@]}" --check-reads
bash experiments/attnres/blackwell.sh "${opts[@]}" --bench
```

Data from [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
by Databricks, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Only deduplicated, context-free instructions are used. Seed 740 selects
1536 train and 64 validation prompts with two cached positions per example.
The CPU fits the 60 queries, one sampled position per prompt per stage,
48 updates each, batch 32, with Adam learning rates 0.00012, 0.00008 and
0.00005. Each stage starts at the preceding best validation state. The loss
uses a blended replay of fixed teacher branches and detached prior steps.
This avoids gradients through Gemma. Actual live evaluation recomputes branches.
Only queries changed and the GGUF SHA-256 remained
babd1e389d386352f71600765d37390f7dc993fbfad6725caccf996ffe34aecf.

The SM120 implementation adapts fixed-order warp reductions and inverse RMS
from [Basalt Gemma glue.cu](https://github.com/jesdga95/basalt/blob/cf348b6e5b7e2227c167affbb8c117ef9f261984/src/models/gemma4/kernels/glue.cu)
under the [MIT license](../BASALT-LICENSE). It caches inverse RMS and keeps
history, queries and softmax mixing on the device. The 4-bit backbone remains
llama.cpp. This integration does not load Basalt packs or use its NVFP4 MoE engine.
