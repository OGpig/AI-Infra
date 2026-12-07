#!/usr/bin/env bash
# ============================================================================
# scripts/sync/sync_direct_npu.sh —— 直连 NPU 主线：仓库 ↔ VM ↔ 板端
#
# 源码唯一事实源：<repo>/research/direct-matmul-dec06/cpp
# VM 工作目录：  ${VM_DIR}/research/direct-matmul-dec06/cpp   （同相对路径）
# 权重包：       ${VM_DIR}/research/direct-matmul-dec06/{pkg,pkg75}
# 板端：         ${BOARD_DIR}/research/direct-matmul-dec06/{cpp,pkg,pkg75}
#
# 用法:
#   bash scripts/sync/sync_direct_npu.sh push      # 仓库 → VM（源码）
#   bash scripts/sync/sync_direct_npu.sh build     # VM 上 make
#   bash scripts/sync/sync_direct_npu.sh deploy    # VM → 板端（二进制 + 包）
#   bash scripts/sync/sync_direct_npu.sh check     # 板端数值自检 + 一次生成
#   bash scripts/sync/sync_direct_npu.sh all       # 以上全部
# ============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

REL="research/direct-matmul-dec06"
SRC="${PROJECT_ROOT}/${REL}/cpp"
VM_CPP="${VM_DIR}/${REL}/cpp"
BOARD_DST="${BOARD_DIR}/${REL}"
ACTION="${1:-all}"

push_src() {
    echo "[WIN → VM] 源码: ${SRC}  ->  ${VM_CPP}"
    ssh "${VM_SSH}" "mkdir -p '${VM_CPP}' '${VM_DIR}/tools'"
    scp -q "${PROJECT_ROOT}/tools/ttft_phase.hpp" "${VM_SSH}:${VM_DIR}/tools/"
    scp -q "${SRC}"/*.cpp "${SRC}"/*.hpp "${SRC}"/Makefile "${SRC}"/README.md "${SRC}"/commands.md \
        "${VM_SSH}:${VM_CPP}/"
    echo "[WIN → VM] 已同步 $(ls "${SRC}"/*.cpp "${SRC}"/*.hpp | wc -l) 个源文件"
    ssh "${VM_SSH}" "cd '${VM_CPP}' && ls -la | head -3"
}

build_vm() {
    echo "[VM] make -j2 all qwen-board-cpu"
    ssh "${VM_SSH}" "cd '${VM_CPP}' && make -j2 all qwen-board-cpu 2>&1 | tail -5"
    ssh "${VM_SSH}" "cd '${VM_CPP}' && ls -la qwen-run qwen-cpu qwen-board-cpu qwen-export 2>/dev/null | awk '{print \$5, \$9}'"
}

deploy_board() {
    echo "[VM → BOARD] 二进制 + 权重包（首次较慢，包各约 380 MB）"
    ssh "${VM_SSH}" "mkdir -p '${VM_DIR}/${REL}/staging' && \
        cp '${VM_CPP}'/qwen-run '${VM_CPP}'/qwen-board-cpu '${VM_DIR}/${REL}/staging/' && \
        du -sh '${VM_DIR}/${REL}/staging' '${VM_DIR}/${REL}/pkg' '${VM_DIR}/${REL}/pkg75' 2>/dev/null"
    ssh "${BOARD_SSH}" "mkdir -p '${BOARD_DST}/cpp'"
    scp -q "${VM_SSH}:${VM_DIR}/${REL}/staging/qwen-run" \
        "${VM_SSH}:${VM_DIR}/${REL}/staging/qwen-board-cpu" "${BOARD_SSH}:${BOARD_DST}/cpp/"
    for p in pkg pkg75 pkg8n pkg9; do
        if ssh "${VM_SSH}" "test -d '${VM_DIR}/${REL}/${p}'"; then
            echo "  - 同步 ${p}"
            if [ "${FORCE:-0}" != "1" ] && ssh "${BOARD_SSH}" "test -f '${BOARD_DST}/${p}/manifest.json'"; then
                echo "  - ${p} 已存在，跳过（FORCE=1 可强制重传）"
            else
                ssh "${VM_SSH}" "tar -C '${VM_DIR}/${REL}' -cf - '${p}'" | \
                    ssh "${BOARD_SSH}" "tar -C '${BOARD_DST}' -xf -"
            fi
        fi
    done
    ssh "${BOARD_SSH}" "chmod +x '${BOARD_DST}/cpp/qwen-run' '${BOARD_DST}/cpp/qwen-board-cpu'; du -sh '${BOARD_DST}'"
}

run_check() {
    echo "[BOARD] 数值自检"
    ssh "${BOARD_SSH}" "cd '${BOARD_DST}/cpp' && ./qwen-run check pkg 2>&1 | tail -6"
    echo "[BOARD] 一次生成"
    ssh "${BOARD_SSH}" "cd '${BOARD_DST}/cpp' && ./qwen-run generate pkg --prompt 你好 --kv fp32 --steps 6 2>&1 | tail -4"
}

case "${ACTION}" in
    push)   push_src ;;
    build)  build_vm ;;
    deploy) deploy_board ;;
    check)  run_check ;;
    all)    push_src; build_vm; deploy_board; run_check ;;
    *) echo "unknown action: ${ACTION}"; exit 2 ;;
esac
