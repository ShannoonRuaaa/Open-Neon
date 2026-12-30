#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
w="$PWD/.local/experiment"
src=experiments/attnres
out="$w/confirm_open01"
mkdir -p "$out"
exec 9>"$out/eval.lock"
flock -n 9
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1 NEON_SM120=1
bash "$src/qwen_tasks.sh"
python3 "$src/confirm_tasks.py"
files=("$src"/confirm*py "$src"/{confirm.sh,qwen_eval.py,qwen_fetch.py,qwen_tasks.py,blackwell.py,compare.py,grade_challenge.py} open_neon/gguf_residuals.py)
if [[ ! -e "$out/source.sha256" ]]; then
    sha256sum "${files[@]}" > "$out/source.sha256"
fi
sha256sum --check "$out/source.sha256"
python3 -u "$src/confirm_run.py" verify
for arm in fixed15 qwen native supervised; do
    if [[ ! -f "$out/$arm.jsonl" ]]; then
        echo "begin $arm"
        "$w/py/bin/python" -u "$src/confirm_run.py" "$arm"
    fi
done
sha256sum --check "$out/source.sha256"
python3 "$src/confirm_report.py"
