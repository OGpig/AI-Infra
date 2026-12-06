#!/usr/bin/env bash
# ============================================================================
# scripts/convert/convert_on_vm.sh   [WIN 执行]
# 在虚拟机的 RKNN-Toolkit2 conda 环境里执行模型转换。
# 先把 onnx 与脚本推到 VM，转换后再把 .rknn 取回 Windows。
#
# 用法: bash scripts/convert/convert_on_vm.sh models/xxx.onnx [额外参数...]
# ============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

ONNX_REL="${1:?用法: convert_on_vm.sh models/xxx.onnx [--no-quant ...]}"
shift || true
ONNX_LOCAL="${PROJECT_ROOT}/${ONNX_REL}"
OUT_NAME="$(basename "${ONNX_LOCAL}" .onnx).rknn"

[ -f "${ONNX_LOCAL}" ] || { echo "[WIN ] 找不到 ${ONNX_LOCAL}"; exit 1; }

echo "[WIN ] 上传 onnx + 转换脚本 -> VM"
ssh -o BatchMode=yes "${VM_SSH}" "mkdir -p '${VM_DIR}/models' '${VM_DIR}/scripts/convert' '${VM_DIR}/datasets'"
scp -q "${ONNX_LOCAL}" "${VM_SSH}:'${VM_DIR}/models/'"
scp -q "${PROJECT_ROOT}/scripts/convert/onnx2rknn.py" "${VM_SSH}:'${VM_DIR}/scripts/convert/'"

echo "[VM  ] 转换中（conda: ${VM_RKNN_ENV}）..."
ssh -o BatchMode=yes "${VM_SSH}" \
    "cd '${VM_DIR}' && source '${VM_CONDA_ROOT}/etc/profile.d/conda.sh' && conda activate '${VM_RKNN_ENV}' \
     && python scripts/convert/onnx2rknn.py --onnx 'models/$(basename "${ONNX_LOCAL}")' --out 'models/${OUT_NAME}' $*"

echo "[WIN ] 取回模型"
mkdir -p "${PROJECT_ROOT}/models"
scp -q "${VM_SSH}:'${VM_DIR}/models/${OUT_NAME}'" "${PROJECT_ROOT}/models/"
echo "[WIN ] 完成: models/${OUT_NAME}"
