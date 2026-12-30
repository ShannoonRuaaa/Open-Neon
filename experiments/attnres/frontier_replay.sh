#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
w="$PWD/.local/experiment"
src=experiments/attnres
out="$w/frontier02"
exec 9>"$out/run.lock"
flock -n 9
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" NEON_SM120=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
sha256sum --check "$out/source.sha256"
python3 -u "$src/frontier_run.py" verify
for arm in scaled qwen; do
    if [[ ! -f "$out/replay/$arm.jsonl" ]]; then
        "$w/py/bin/python" -u "$src/frontier_replay.py" "$arm"
    fi
done
sha256sum --check "$out/source.sha256"
python3 "$src/frontier_replay.py" compare
