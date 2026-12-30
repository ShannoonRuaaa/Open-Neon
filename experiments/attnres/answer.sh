#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
work="$PWD/.local/experiment"
src=experiments/attnres
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
if [[ "$1" == audit ]]; then
    shift
    export NEON_COLLECT=answer
    exec "$work/py/bin/python" "$src/answer_audit.py" "$@"
fi
if [[ "$1" == fit ]]; then
    exec 8>"$work/answer-fit.lock"
    flock -n 8
    g++ -std=c++17 -O3 -shared -fPIC -I"$work/include" "$src/answer_head.cpp" \
        -L"$rt" -lggml-base -o "$work/answer_head.so"
    exec "$work/py/bin/python" -u "$src/answer_fit.py"
fi
[[ $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) -ge 13900 ]]
exec 9>"$work/answer.lock"
flock -n 9
if [[ "$1" == collect ]]; then
    g++ -std=c++17 -O2 -shared -fPIC -DNEON_COLLECT -I"$work/include" "$src/answer.cpp" \
        -L"$rt" -lllama -lggml -lggml-base -o "$work/answer.so"
    export NEON_COLLECT=answer
    exec "$work/py/bin/python" -u "$src/answer_collect.py"
fi
if [[ "$1" == bench ]]; then
    shift
    bash "$src/blackwell.sh" --supervised --check-reads
    bash "$src/blackwell.sh" adaptive-bench --supervised "$@"
    exec python3 "$src/adaptive_report.py" --supervised
fi
exit 2
