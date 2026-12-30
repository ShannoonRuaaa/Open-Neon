#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 13900 )); then
    echo "Insufficient free VRAM ($free MiB). Allow the baseline to idle for five minutes first." >&2
    exit 1
fi
exec bash experiments/attnres/blackwell.sh --long-context --strength .05 \
    --prior .local/experiment/progress01/prior.pt --query-scale .1 "$@"
