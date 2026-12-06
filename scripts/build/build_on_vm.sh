#!/usr/bin/env bash
# ============================================================================
# scripts/build/build_on_vm.sh   [WIN 执行]
# 一条命令完成: 同步源码到 VM -> 在 VM 交叉编译 -> 取回产物到 Windows。
# 这是日常最常用的构建入口。
# ============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

echo "=========== 1/3 同步源码到 VM ==========="
bash "${PROJECT_ROOT}/scripts/sync/push_to_vm.sh"

echo "=========== 2/3 VM 交叉编译 ============"
ssh -o BatchMode=yes "${VM_SSH}" \
    "cd '${VM_DIR}' && bash scripts/build/build_aarch64.sh"

echo "=========== 3/3 产物取回 Windows ==========="
mkdir -p "${PROJECT_ROOT}/build/out/bin"
ssh -o BatchMode=yes "${VM_SSH}" \
    "cd '${VM_DIR}' && tar -czf - build/out/bin" \
  | tar -xzf - -C "${PROJECT_ROOT}"

echo "[WIN ] 产物已落地: ${PROJECT_ROOT}/build/out/bin"
ls -1 "${PROJECT_ROOT}/build/out/bin"
