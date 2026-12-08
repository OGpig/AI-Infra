#!/bin/sh
# ============================================================================
# scripts/board/run_qwen_cpu.sh   [BOARD 执行]
# 纯 CPU Qwen2.5-0.5B 参考实现入口：文本进 / 文本出，不调度 NPU、不量化。
#
# 用法:
#   sh /userdata/ai-infra/scripts/run_qwen_cpu.sh "你好，请介绍一下你自己" 32
#   sh /userdata/ai-infra/scripts/run_qwen_cpu.sh "你好" 8 --raw
# ============================================================================
set -e

BIN=/userdata/ai-infra/bin/qwen_cpu
MODEL=/userdata/ai-infra/models/Qwen2.5-0.5B-Instruct
PROMPT="${1:?用法: run_qwen_cpu.sh <prompt> [steps] [--raw]}"
STEPS="${2:-32}"
EXTRA="${3:-}"

exec "$BIN" "$MODEL" --prompt "$PROMPT" --steps "$STEPS" $EXTRA
