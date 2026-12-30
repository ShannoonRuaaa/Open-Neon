# Independent G740 test with no response caps

**The three-domain goal remains open.** Fixed 15% won on reasoning and
functional Python in this sample and trailed Qwen on long context.
Supervised Adaptive was the best Open-Neon control. It tied Qwen on long
context and did not improve on native Gemma. The set is now retired from
independent confirmation.

| Model | Reasoning /24 | Python /16 | Long /24 | Context stops | Sampled GPU increase MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 15% (primary) | 22 | 13 | 23 | 1 | 13,911 |
| Qwen4-35B-A3B | 21 | 11 | 24 | 1 | 13,363 |
| Native Gemma 4 26B-A4B-IT | 24 | 14 | 24 | 0 | 13,827 |
| Supervised Adaptive 15% | 23 | 14 | 24 | 0 | 13,911 |

All four used UD-IQ4_XS on the RTX 5060 Ti 16 GB, greedy non-thinking
decoding and a 4,096-token context. All 256 scored responses were generated
fresh. No retries. The fixed 15% answer on a release record used all 654
remaining tokens. Qwen used all 4,007 remaining tokens on a shelf-ordering
problem. Both were marked incorrect. The coding grader requires an executable
Python response and passes a task only if all its tests pass.

## Paired differences for the preselected candidate

| Domain | Fixed only | Qwen only | Difference | Approximate 95% family bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| Reasoning | 2 | 1 | +4.2 pp | 0 to +12.5 pp |
| Python | 3 | 1 | +12.5 pp | −12.5 to +37.5 pp |
| Long context | 0 | 1 | −4.2 pp | −12.5 to 0 pp |

No interval excludes zero. Six long-context families produced perfect
scores for three models. The next confirmation needs more demanding
documents to distinguish them.

## Speed

Median decode steps per second within each domain. Qwen uses CPU offload.
Tokenizers and timing APIs differ between model families.

| Model | Reasoning | Python | Long context |
| --- | ---: | ---: | ---: |
| Fixed 15% | 73.16 | 73.61 | 68.44 |
| Qwen4 | 65.28 | 66.17 | 64.62 |
| Native Gemma | 88.65 | 89.65 | 81.95 |
| Supervised Adaptive | 73.05 | 73.58 | 68.37 |

See the [protocol](PROTOCOL.md), [task metrics](scores.jsonl),
[summary](summary.json) and [source checksums](source.sha256).
Use revision `77ebc09` with the pinned original SM120 binary for this run.
The later compact-window tests are separate engineering diagnostics.
