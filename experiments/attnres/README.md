# Gemma 4 GGUF with Open-Neon attention residuals

This inference experiment keeps the pretrained UD-IQ4_XS attention, MoE, norms,
embedding and output head in llama.cpp b13810. A C++ evaluation callback passes
float32 activations to Open-Neon's PyTorch AttentionResidual and BlockAttnResState
on CPU. It writes back the mixed stream before the next operation. There is no
PyTorch state-dict conversion, backpropagation through GGUF or server modification.

The scaled embedding starts the history. Each of 60 post-norm sublayer outputs
updates it. The first read is the identity. At each subsequent read we interpolate
from Gemma's current post-add tensor (including its layer scale after the FFN)
toward the Open-Neon read. At strength 1 this bypasses Gemma's output scale.
The stock zero queries give uniform weights. Block mode sums ten sublayers
per block. Full mode retains all sublayers. The optional RMS control rescales
each read to the current stream's tokenwise L2 norm before interpolation.

## Run from the repository root

Use Linux x86-64, CUDA 13.5, Python 3.14 with venv, g++ and wget. Leave the GPU
free for one model. Avoid concurrent requests to a sleeping chat server.
Run each setup script once. The second installs CPU PyTorch into a local venv.

```bash
bash examples/setup-gemma4.sh
bash experiments/attnres/setup.sh
bash experiments/attnres/run.sh --smoke
bash experiments/attnres/run.sh > .local/experiment/repeat.jsonl
bash experiments/attnres/run.sh --mode full --strength .001 --prompt "In one short sentence, why does ice float on water?"
```

Use --mode native for unchanged Gemma. Generation greedily replays the prefix
for up to 32 new tokens, with 128 total tokens maximum. This diagnostic path
synchronizes CPU and GPU at each site. Do not use it for throughput estimates.

## Measured on RTX 5060 Ti 16 GB

The [raw results](results.jsonl) contain 18 settings on 12 short questions
(17 answer tokens). Each case counts if every teacher-forced expected answer
token is the top prediction. Extra text after the answer is unscored.
Mean NLL is in natural log units per answer token. First-token KL compares
the native distribution to the variant. Tiny negative KL values reflect rounding.

| Setting | Correct prefixes | Mean NLL |
| --- | ---: | ---: |
| Native and zero-strength control | 12/12 | <0.000001 |
| Full 0.1% | 12/12 | 0.0224 |
| Block 0.1% | 0/12 | 16.45 |
| Block and full at 1%, 5%, 10%, 100% | 0/12 each | 19.83–39.60 |
| RMS control at 1%, 10%, 100% in either mode | 0/12 each | 30.18–39.20 |

On the ice prompt above, native and full 0.1% explained lower density. Full
joined two words together. Block 0.1% produced incoherent text. No measured
improvement warrants changing the chat baseline. This small test measures
untrained compatibility only. It cannot predict performance after training.

Both arms used a 512-token context because a 4096-token benchmark allocation
exceeded available VRAM. Both disabled CUDA graphs and fusion. With fusion
enabled the observation boundaries alone shifted logits. The harness requires
exact equality at all scored logits with the adapter disabled. The original
4096-token chat server has different execution settings.
