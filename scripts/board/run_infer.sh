#!/bin/sh
# ============================================================================
# scripts/board/run_infer.sh   [BOARD 执行]
# 板端 RKNN 推理入口（模板，随具体模型改动）。
# 用法: sh /userdata/ai-infra/scripts/run_infer.sh <model.rknn> [输入数据]
# ============================================================================
set -e
BOARD_DIR=/userdata/ai-infra
MODEL="${1:-${BOARD_DIR}/models/model.rknn}"
INPUT="${2:-}"

[ -f "${MODEL}" ] || { echo "模型不存在: ${MODEL}" >&2; exit 1; }

echo "[BOARD] model = ${MODEL}"
echo "[BOARD] input = ${INPUT:-<none>}"
echo "[BOARD] RKNPU driver: $(cat /sys/kernel/debug/rknpu/version 2>/dev/null || echo unknown)"
echo "[BOARD] librknnrt: $(ls -l /usr/lib/librknnrt.so 2>/dev/null | awk '{print $5" bytes"}')"

# 实际推理按项目替换（C demo 或 python rknnlite）
if [ -x "${BOARD_DIR}/bin/rknn_demo" ]; then
    "${BOARD_DIR}/bin/rknn_demo" "${MODEL}" ${INPUT:+"${INPUT}"}
else
    echo "[BOARD] 尚未部署推理程序，bin/ 下只有: $(ls -1 "${BOARD_DIR}/bin" 2>/dev/null | tr '\n' ' ')"
fi
