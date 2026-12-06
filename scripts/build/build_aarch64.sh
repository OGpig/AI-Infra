#!/usr/bin/env bash
# ============================================================================
# scripts/build/build_aarch64.sh   [VM 执行]
# 在 Linux 虚拟机上用 aarch64-linux-gnu-gcc 交叉编译 src/c/*.c 为板端可执行文件。
# 产物: build/out/bin/<name>
#
# 用法:
#   bash scripts/build/build_aarch64.sh              # 交叉编译（板端用）
#   NATIVE=1 bash scripts/build/build_aarch64.sh     # 用本机 gcc 编译（仅逻辑自测）
# ============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
OUT_DIR="${PROJECT_ROOT}/build/out/bin"
mkdir -p "${OUT_DIR}"

if [[ "${NATIVE:-0}" == "1" ]]; then
    CC="gcc"
    CFLAGS="-O2 -Wall -Wextra"
    OUT_DIR="${PROJECT_ROOT}/build/out/bin-native"
    mkdir -p "${OUT_DIR}"
    echo "[VM  ] NATIVE 模式: 用 gcc 编译（产物仅能在 VM 上跑）"
else
    CC="${VM_CROSS_CC}"
    CFLAGS="-O2 -static -Wall -Wextra"
    echo "[VM  ] 交叉编译: ${CC} -> aarch64"
fi

shopt -s nullglob
srcs=("${PROJECT_ROOT}"/src/c/*.c)
if (( ${#srcs[@]} == 0 )); then
    echo "[VM  ] src/c 下没有 .c 源文件，跳过"
    exit 0
fi

for s in "${srcs[@]}"; do
    name="$(basename "${s}" .c)"
    echo "[VM  ] CC ${name}.c"
    # shellcheck disable=SC2086
    ${CC} ${CFLAGS} "${s}" -o "${OUT_DIR}/${name}" -lm
    echo "[VM  ] -> ${OUT_DIR}/${name}  ($(du -h "${OUT_DIR}/${name}" | cut -f1))"
done

if [[ "${NATIVE:-0}" != "1" ]]; then
    echo "[VM  ] 产物架构校验:"
    file "${OUT_DIR}"/* | sed 's/^/       /'
fi
