#!/usr/bin/env bash
# Run pretrained Gemma using llama.cpp's native GGUF graph, separate from OpenNeon.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/.local"
model="$root/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"
server=$(find "$root/runtime" -type f -name llama-server -print -quit)
[[ -x "$server" && -f "$model" ]] || { echo 'Missing llama-server or Gemma GGUF' >&2; exit 1; }
export LD_LIBRARY_PATH="$(dirname "$server"):$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$server" -m "$model" --alias gemma-4-26b-a4b-it --host 127.0.0.1 \
    --port 8094 --cors-origins localhost --sleep-idle-seconds 300 \
    -c 4096 -np 1 -b 256 -ub 128 -ngl 99 -fa on "$@"
