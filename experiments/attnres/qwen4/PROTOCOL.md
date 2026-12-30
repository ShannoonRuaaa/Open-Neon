# Qwen4 comparison protocol

## Reference and runtime

Use the post-trained [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
and its [UD-IQ4_XS conversion](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ4_XS).
The [downloader](../qwen_fetch.py) pins both SHA-256 digests. The files
total 32,036,540,704 bytes. Use memory mapping and CPU offload on the
G740. Do not substitute a smaller model if the reference needs tuning to fit.

The existing Gemma 4 26B-A4B-IT UD-IQ4_XS and five Open-Neon configurations
use the [supervised comparison](../supervised/README.md) at revision
a4491e9. Keep Gemma weights frozen during all optimization. Use the same
RTX 5060 Ti 16 GB and llama.cpp b13810. The server SHA-256 is
`87c58b3e41d1fb8cb06cdbecf46631cf59029ff8da7380b9e832445b1a498ab1`.

## Development comparison

Run the existing 89 tasks and five predefined retries. Generate the same
user text with each model's own chat template and tokenizer. The [prompt
builder](../qwen_tasks.py) reproduces Gemma's lengths with only its
vocabulary loaded. Check all six archived sets for matching task order,
keys, targets and Gemma token counts. Different tokenizers can give
different input lengths for the same text. Never truncate a question
to make a model fit.

Use one sequence, greedy selection, thinking disabled, no tools, and
a 4,096-token Gemma context. The first 85 Qwen responses used 4,096 slots.
The remaining nine use 4,608 slots to accommodate tokenizer overhead
after a 4,070-token prompt left insufficient space for 32 output tokens.
New Qwen runs reserve 4,608 slots throughout. Allow 32 output tokens on integer-only reasoning
and retrieval, 384 on Python functions and 512 on explained reasoning.
Report 1,024-token diagnostic retries separately. Score Python tasks
with the existing sandbox and require every functional case to pass.
Record observed device memory above idle and median Python decode rate.
Host memory offload and different tokenizers affect throughput.

## Independent confirmation

The existing challenge has been repeatedly inspected. Treat it as
development data and keep all its prompts out of training. Never use
its results alone to declare a win.

Before generating confirmation answers, freeze the candidate checkpoint,
runtime, inference settings, task generator, tests and prompt manifest.
Reserve distinct problem families and fresh examples for reasoning, code
and long-context evaluation. Use the same inputs, per-task limits and
attempt count across models. Verify reference answers independently.
Report paired wins and losses, category scores and uncertainty. Require
a strict first-attempt accuracy advantage in each domain on unseen items
before claiming the three-domain goal. Retire any inspected holdout from
future confirmation use.

## Prepared G740 workspace

Run from the repository root with the native server idle.

```bash
python3 -u experiments/attnres/qwen_fetch.py
bash experiments/attnres/qwen_tasks.sh
python3 -u experiments/attnres/qwen_eval.py
python3 experiments/attnres/qwen_score.py
```

Raw responses, model files and logs remain under the ignored .local tree.
The development prompt manifest SHA-256 is
`a9cb9aec6c9551db1555a283c1598ff9bea914aff963d007e0b573cd440ec0cb`.
The six-model scores SHA-256 is
`03d3e90911fbee77611e055663578a4583dd7baa2e222ee52a839956430f357a`.
