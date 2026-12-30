#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
work="$PWD/.local/experiment"
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" NEON_SM120=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
src=experiments/attnres
if [[ ! -f "$work/sm120.so" || "$src/bridge.cpp" -nt "$work/sm120.so" || "$src/blackwell.cu" -nt "$work/sm120.so" ]]; then
    nvcc -arch=sm_120 -std=c++17 -O3 -Xcompiler=-fPIC -shared -DNEON_SM120 -I"$work/include" \
        "$src/bridge.cpp" "$src/blackwell.cu" -L"$rt" -lllama -lggml -lggml-base -o "$work/sm120-$$.so"
    mv "$work/sm120-$$.so" "$work/sm120.so"
fi
if [[ ${1:-} == build ]]; then exit 0; fi
if [[ ${1:-} == adaptive-bench ]]; then shift; exec "$work/py/bin/python" -u "$src/adaptive_bench.py" "$@"; fi
if [[ ${1:-} == controls ]]; then exec "$work/py/bin/python" -u "$src/controls.py"; fi
if [[ ${1:-} == continuation ]]; then exec "$work/py/bin/python" -u "$src/continuation.py"; fi
if [[ ${1:-} == higher ]]; then shift; exec "$work/py/bin/python" -u "$src/higher_bench.py" "$@"; fi
if [[ ${1:-} == challenge ]]; then shift; exec "$work/py/bin/python" -u "$src/challenge.py" "$@"; fi
exec "$work/py/bin/python" -u "$src/blackwell.py" "$@"
