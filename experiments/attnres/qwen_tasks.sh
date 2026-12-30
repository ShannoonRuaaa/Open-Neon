#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
w="$PWD/.local/experiment"
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
g++ -O2 -std=c++17 -shared -fPIC -I"$w/include" experiments/attnres/qwen_vocab.cpp -L"$rt" -lllama -o "$w/qwen_vocab.so"
python3 experiments/attnres/qwen_tasks.py
