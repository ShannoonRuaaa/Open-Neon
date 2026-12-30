#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
w="$PWD/.local/experiment"
src=experiments/attnres
dir="$w/paperlib01"
mkdir -p "$dir"
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" NEON_SM120=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
exec 8>"$dir/worker.lock"
flock -n 8
if [[ "$1" == build ]]; then
    nvcc -arch=sm_120 -std=c++17 -O3 -Xcompiler=-fPIC -shared -DNEON_SM120 -DNEON_PROOF -I"$w/include" \
        "$src/bridge.cpp" "$src/blackwell.cu" "$src/proof_tail.cu" -L"$rt" -lllama -lggml -lggml-base -o "$dir/proof-$$.so"
    mv "$dir/proof-$$.so" "$dir/proof.so"
    sha256sum "$dir/proof.so"
    exit
fi
exec "$w/py/bin/python" -u "$src/proof_train.py" "$@"
