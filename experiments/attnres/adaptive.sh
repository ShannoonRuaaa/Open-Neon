#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
work="$PWD/.local/experiment"
src=experiments/attnres
if [[ -e "$work/adaptive15/adaptive.pt" ]]; then
    echo "Existing Adaptive 15% checkpoint found. Use a separate experiment directory for a new run." >&2
    exit 1
fi
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
if [[ "$1" == collect ]]; then
    g++ -std=c++17 -O2 -shared -fPIC -DNEON_COLLECT -I"$work/include" "$src/bridge.cpp" \
        -L"$rt" -lllama -lggml -lggml-base -o "$work/teacher.so"
    export NEON_COLLECT=1
    exec "$work/py/bin/python" -u "$src/adaptive_collect.py"
elif [[ "$1" == fit ]]; then
    exec "$work/py/bin/python" -u "$src/adaptive_fit.py"
else
    exit 2
fi
