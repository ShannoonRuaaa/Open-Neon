#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
w="$PWD/.local/experiment"
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" NEON_SM120=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
bash experiments/attnres/blackwell.sh build
for size in 4096 16384; do
    compact=0
    if [[ "$size" == 16384 ]]; then compact=1; fi
    "$w/py/bin/python" -u experiments/attnres/window_probe.py "$size" "$compact"
done
