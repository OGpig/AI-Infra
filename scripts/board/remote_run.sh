#!/usr/bin/env bash
# ============================================================================
# scripts/board/remote_run.sh   [WIN 执行]
# 从 Windows 直接在开发板上执行命令（免登录交互）。
#
# 用法:
#   bash scripts/board/remote_run.sh "sh /userdata/ai-infra/scripts/run_smoke.sh"
#   bash scripts/board/remote_run.sh "cat /sys/kernel/debug/rknpu/version"
# ============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

CMD="${*:?用法: remote_run.sh \"<board 上要执行的命令>\"}"
echo "[WIN ] -> [BOARD] ${CMD}"
ssh -o BatchMode=yes -o LogLevel=ERROR "${BOARD_SSH}" "${CMD}"
