#!/usr/bin/env bash
# Linux x86_64 with CUDA 13.5, wget and Python 3.12+
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local/models
cd .local
fetch() {
    local dest=$1 digest=$2 url=$3
    if [[ ! -f "$dest" ]]; then
        wget -c -O "$dest.part" "$url"
        printf '%s  %s\n' "$digest" "$dest.part" | sha256sum -c -
        mv "$dest.part" "$dest"
    else
        printf '%s  %s\n' "$digest" "$dest" | sha256sum -c -
    fi
}
file=gemma-4-26B-A4B-it-UD-IQ4_XS.gguf
fetch "models/$file" babd1e389d386352f71600765d37390f7dc993fbfad6725caccf996ffe34aecf \
    "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/$file"
fetch runtime.tar.gz ae37ea1cc1e2cc9aeb242153aca3c4229e1f97c4c42b6e513cbe3016f14c51dd \
    https://github.com/ggml-org/llama.cpp/releases/download/b13810/llama-b13810-bin-ubuntu-cuda-13.5-x64.tar.gz
if [[ ! -d runtime ]]; then
    python3 -c 'import tarfile; tarfile.open("runtime.tar.gz").extractall("runtime", filter="data")'
fi
