# Compact sliding-window cache on SM120

The G740 launcher uses 16,384 positions and Q8_0 keys and values. Gemma 4
uses local attention in 25 layers and full attention in five. With
`swa_full=false` llama.cpp b13810 retains 1,280 cache cells per local
layer, including space for processing batches. The five global layers
retain all positions. There is no change to the GGUF or the adapter.

| Configuration | Global KV MiB | Local KV MiB | Total KV MiB | Device free MiB |
| --- | ---: | ---: | ---: | ---: |
| [4,096 full](probe-4096-0.json) | 42.50 | 425.00 | 467.50 | 136 |
| [16,384 compact](probe-16384-1.json) | 170.00 | 132.81 | 302.81 | 302 |

The top predicted token agreed on four shared inputs. Logit cosine
similarity was at least 0.99995. Cache layouts can still change generated
text. Both runs retrieved a single room number at 5%, 50% and 94% of the
document. The longer run used 15,884 input tokens per check. This is a
smoke test, separate from the independent four-model comparison.

## Commands

```bash
bash experiments/attnres/chat.sh
bash experiments/attnres/chat.sh --supervised
bash experiments/attnres/chat.sh --serve
```

CLI and API generation stop on the model's end token or the remaining
context boundary. Optional caller limits are available through CLI
`--limit` and API `max_tokens` or `max_completion_tokens`. An API smoke
test generated 540 tokens with no explicit limit and stopped naturally.
Both explicit five-token checks stopped at five. Use `--long-context`
for the original full 4K cache or `--compact-window 8192` for compact 8K.

To reproduce the checks on the prepared G740 run
`bash experiments/attnres/window_probe.sh` and then
`python3 experiments/attnres/window_api_test.py`. Keep port 8095 free.
The test server binds only to loopback and closes after testing.
