#!/bin/sh
# ============================================================================
# scripts/board/run_qwen_bench.sh   [BOARD 执行]
# 三档模型 × 三组 prompt 的批量基准，产出 JSON/CSV 到 results/。
#
# 用法: sh /userdata/ai-infra/scripts/run_qwen_bench.sh [max_new_tokens]
# ============================================================================
set -e
BIN=/userdata/ai-infra/bin/llm_bench
RES=/userdata/ai-infra/results
DAT=/userdata/ai-infra/data/prompts
NEW_TOKENS="${1:-64}"
mkdir -p "$RES"

# prompt 名:token 数（token 数由 HF tokenizer 按 chat template 预先算好）
PROMPTS="p1_short:30 p2_part:44 p3_long:1164"

for m in w4a16 w8a8 fp16; do
    MODEL="/userdata/ai-infra/models/qwen2.5-0.5b_${m}.rkllm"
    [ -f "$MODEL" ] || { echo "[BOARD] 跳过（无模型）: $MODEL"; continue; }
    for p in $PROMPTS; do
        name="${p%%:*}"
        tok="${p##*:}"
        echo "=========== $m / $name (prompt ${tok} tok) ==========="
        "$BIN" \
            --model "$MODEL" \
            --prompt "$(cat "$DAT/$name.txt")" \
            --prompt-tokens "$tok" \
            --max-new-tokens "$NEW_TOKENS" \
            --max-context-len 2048 \
            --tag "${m}_${name}" \
            --out "$RES/qwen05b_${m}_${name}.json" \
            --csv "$RES/qwen05b_${m}_${name}_tokens.csv" \
            2>&1 | grep -vE '^(I |W |rkllm)' || true
        echo
    done
done

echo "[BOARD] 全部完成，结果在 $RES"
ls -la "$RES"/*.json 2>/dev/null
