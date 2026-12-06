#!/usr/bin/env bash
# ============================================================================
# run_pipeline.sh —— 一条命令：HF → 量化 → .rkllm（+ 自检 + 尺寸/SHA + 可选 PPL）
#
# 用法（在 VM 上跑，conda 环境需带 numpy/pyarrow）：
#   ./run_pipeline.sh <hf_dir> <plan.zip> <out.rkllm> [policy.json] [stats.npz]
#
# 例：
#   ./run_pipeline.sh models/Qwen2.5-0.5B-Instruct plan_w4a16.zip out.rkllm \
#       policy_all_mse.json stats.npz
# ============================================================================
set -euo pipefail
HF="${1:?hf_dir}"; PLAN="${2:?plan.zip}"; OUT="${3:?out.rkllm}"
POLICY="${4:-}"; STATS="${5:-}"
PY="${PY:-python}"

echo "=== 1/4 量化器自检（编解码 + INT8 补偿项）==="
"$PY" quantize.py

echo "=== 2/4 生成 .rkllm ==="
ARGS=(--policy "$POLICY")
[ -n "$STATS" ] && ARGS+=(--stats "$STATS")
[ -n "$POLICY" ] || ARGS=()
"$PY" convert_tunable.py "$HF" "$PLAN" "$OUT" "${ARGS[@]}"

echo "=== 3/4 结构校验 ==="
"$PY" - "$OUT" <<'PY'
import sys, hashlib
p = sys.argv[1]
h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
print("bytes =", __import__('os').path.getsize(p))
print("sha256 =", h[:32])
PY

echo "=== 4/4 质量评估（有 stats 时跑 PPL，不需要上板）==="
if [ -n "$POLICY" ] && [ -n "$STATS" ]; then
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} "$PY" sim_eval.py \
        --hf "$HF" --policy "$POLICY" --stats "$STATS" | tail -3
else
    echo "跳过：未提供 policy/stats"
fi

echo
echo "下一步（在 WIN 上）："
echo "  scp '$OUT' rk3576:/userdata/ai-infra/models/\$(basename '$OUT')"
echo "  ssh rk3576 '/userdata/ai-infra/bin/llm_bench --model /userdata/ai-infra/models/$(basename "$OUT") \\"
echo "      --prompt \"请用一句话解释注意力机制。\" --prompt-tokens 32 --max-new-tokens 32'"
