#!/usr/bin/env bash
# [WIN / Git Bash] Only deploy board artifacts, not source ONNX files or datasets.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "${PROJECT_ROOT}"
shopt -s nullglob
files=(scripts/board/run_*.sh build/out/bin/* models/*.rknn)
echo "[WIN -> BOARD] ${BOARD_DIR}"
printf '  %s\n' "${files[@]}"
tar -czf - --transform='s|^build/out/bin/|bin/|' --transform='s|^scripts/board/|scripts/|' -- "${files[@]}" |
    ssh -o BatchMode=yes "${BOARD_SSH}" \
        "mkdir -p '${BOARD_DIR}' && cd '${BOARD_DIR}' && mkdir -p bin models scripts data results logs &&
         tar --no-same-owner -xzf - && find bin scripts -type f -exec chmod +x {} +"
