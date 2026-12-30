#!/usr/bin/env bash
# Requires a Python installation with venv and pip, g++, wget and the demo runtime.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=.local/experiment
mkdir -p "$work/include"
python3 -m venv "$work/py"
"$work/py/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.16.0+cpu' 'numpy==2.5.5'
for file in include/llama.h ggml/include/{ggml,ggml-cpu,ggml-backend,ggml-alloc,ggml-opt,gguf}.h; do
    wget -O "$work/include/${file##*/}" "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13810/$file"
done
