#!/usr/bin/env bash
# ============================================================================
# scripts/convert/convert_rkllm_all.sh   [VM 执行]
# 一次性把 HF 模型转成三档 RKLLM：fp16 / w8a8 / w4a16(int4)，并汇总体积与耗时。
#
# 用法（VM 上）:
#   bash scripts/convert/convert_rkllm_all.sh [模型目录] [输出目录] [tag] [dtypes]
# 默认: models/Qwen2.5-0.5B-Instruct -> build/rkllm/，三档全跑
# 只跑某几档: DTYPES="w8a8 w4a16" bash scripts/convert/convert_rkllm_all.sh
# ============================================================================
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${1:-${PROJ}/models/Qwen2.5-0.5B-Instruct}"
OUTDIR="${2:-${PROJ}/build/rkllm}"
TAG="${3:-qwen2.5-0.5b}"
DTYPES="${4:-${DTYPES:-fp16 w8a8 w4a16}}"
mkdir -p "${OUTDIR}"

source /home/tronlong/miniforge3/etc/profile.d/conda.sh
conda activate RKLLM-Toolkit

echo "=== 源模型 ==="
du -sh "${MODEL}"
echo "=== 目标目录: ${OUTDIR} ==="

for dtype in ${DTYPES}; do
    echo
    echo "########## ${dtype} ##########"
    python "${PROJ}/scripts/convert/hf2rkllm.py" \
        --model "${MODEL}" \
        --out   "${OUTDIR}/${TAG}_${dtype}.rkllm" \
        --dtype "${dtype}" \
        --target rk3576 \
        --npu-core 1 \
        2>&1 | tee "${OUTDIR}/${TAG}_${dtype}.convert.log" | grep -E "RESULT_JSON|完成|ERROR|dtype|build"
done

echo
echo "=== 汇总 ==="
ls -la "${OUTDIR}"/*.rkllm
echo
for f in "${OUTDIR}"/*.rkllm; do
    printf "%-46s %8.1f MiB\n" "$(basename "$f")" "$(echo "scale=1; $(stat -c %s "$f")/1048576" | bc)"
done
