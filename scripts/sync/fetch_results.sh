#!/usr/bin/env bash
# ============================================================================
# scripts/sync/fetch_results.sh   [WIN 执行]
# 把开发板上的实测结果拉回 Windows 的 results/ 目录。
# ============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

mkdir -p "${PROJECT_ROOT}/results"
echo "[BOARD] 打包 results/ logs/ ..."
ssh -o BatchMode=yes "${BOARD_SSH}" \
    "cd '${BOARD_DIR}' && mkdir -p results logs && tar -czf - results logs 2>/dev/null" \
  | tar -xzf - -C "${PROJECT_ROOT}"

echo "[WIN ] 结果已落地: ${PROJECT_ROOT}/results"
find "${PROJECT_ROOT}/results" -type f -newermt '-1 day' | head -20
