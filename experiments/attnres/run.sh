#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
work="$PWD/.local/experiment"
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
g++ -std=c++17 -O2 -shared -fPIC -I"$work/include" experiments/attnres/bridge.cpp \
    -L"$rt" -lllama -lggml -lggml-base -o "$work/bridge.so"
entry=compare
if [[ ${1:-} == train ]]; then entry=train; shift; fi
if [[ ${1:-} == progressive ]]; then entry=progressive; shift; fi
exec "$work/py/bin/python" -u "experiments/attnres/$entry.py" "$@"
