#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rt="$PWD/.local/runtime/llama-b13810"
w="$PWD/.local/experiment"
src=experiments/attnres
out="$w/frontier02"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
export LD_LIBRARY_PATH="$rt:$HOME/.local/cuda-13.5/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD" NEON_SM120=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1
python3 "$src/frontier_tasks.py"
files=("$src"/frontier*.py "$src"/{frontier.sh,qwen_eval.py,qwen_fetch.py,qwen_tasks.py,scale_calibration.py,blackwell.py,compare.py,grade_challenge.py,confirm_report.py,confirm_run.py} open_neon/gguf_residuals.py)
if [[ ! -e "$out/source.sha256" ]]; then
    sha256sum "${files[@]}" > "$out/source.sha256"
fi
sha256sum --check "$out/source.sha256"
python3 -u "$src/frontier_run.py" verify
for arm in scaled qwen supervised native; do
    if [[ ! -f "$out/$arm.jsonl" ]]; then
        echo "begin $arm"
        "$w/py/bin/python" -u "$src/frontier_run.py" "$arm"
    fi
done
sha256sum --check "$out/source.sha256"
python3 "$src/frontier_report.py"
