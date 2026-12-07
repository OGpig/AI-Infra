#!/usr/bin/env bash
# ============================================================================
# scripts/sync/push_to_vm.sh   [WIN 执行]
# 把 Windows 上的源码与脚本同步到 Linux 虚拟机的项目目录。
# 使用 tar-over-ssh，避免 Windows 端无 rsync 的问题。
# ============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

echo "[WIN ] push  src/ scripts/  ->  [VM] ${VM_DIR}"

tar -czf - -C "${PROJECT_ROOT}" src scripts tools/ttft_phase.hpp \
  | ssh -o BatchMode=yes "${VM_SSH}" \
      "mkdir -p '${VM_DIR}' && tar -xzf - -C '${VM_DIR}' && echo '[VM  ] 已解包到 ${VM_DIR}'"

echo "[WIN ] done. 校验:"
ssh -o BatchMode=yes "${VM_SSH}" "ls -1 '${VM_DIR}'"
