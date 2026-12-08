#!/bin/sh
# ============================================================================
# scripts/board/debug_qwen_cpu.sh   [BOARD 执行]
# 用 gdb 调试纯 CPU 参考实现，按数据流设置断点。
#
# 前置：板端已有 /userdata/ai-infra/bin/qwen_cpu_debug（-O0 -g 静态链接）
#       源码在 /userdata/ai-infra/src/cpp/qwen_cpu.cpp（供 gdb 显示行内容）
#
# 用法:
#   sh /userdata/ai-infra/scripts/debug_qwen_cpu.sh            # 交互调试
#   sh scripts/board/debug_qwen_cpu.sh                          # 从 WIN 远程调用
# ============================================================================
set -e

cd /userdata/ai-infra
BIN=./bin/qwen_cpu_debug
MODEL=/userdata/ai-infra/models/Qwen2.5-0.5B-Instruct

gdb -q "$BIN" \
  -ex "set pagination off" \
  -ex "break qwen_cpu.cpp:887" \
  -ex "break qwen_cpu.cpp:891" \
  -ex "break qwen_cpu.cpp:900" \
  -ex "break qwen_cpu.cpp:739" \
  -ex "break qwen_cpu.cpp:752" \
  -ex "break qwen_cpu.cpp:765" \
  -ex "break qwen_cpu.cpp:792" \
  -ex "break qwen_cpu.cpp:805" \
  -ex "break qwen_cpu.cpp:809" \
  -ex "break qwen_cpu.cpp:910" \
  -ex "run $MODEL --prompt \"你好\" --steps 4" \
  -ex "echo \"\\n=== 断点1: 分词完成，看 ids ===\\n\"" \
  -ex "print ids.size()" \
  -ex "print ids[24]" \
  -ex "continue" \
  -ex "echo \"\\n=== 断点2: 权重加载完成，看张量数 ===\\n\"" \
  -ex "print st.tensors_.size()" \
  -ex "continue" \
  -ex "echo \"\\n=== 断点3: prefill 首个 token 进入 step ===\\n\"" \
  -ex "print pos" \
  -ex "continue" \
  -ex "echo \"\\n=== 断点4: step 内 RMSNorm 入口 (l=0) ===\\n\"" \
  -ex "print l" \
  -ex "print hidden.size()" \
  -ex "print hidden[0]" \
  -ex "continue" \
  -ex "echo \"\\n=== 断点5: attention 前，Q 向量 ===\\n\"" \
  -ex "print q[0]@4" \
  -ex "continue" \
  -ex "echo \"\\n=== 断点6: o_proj 后 ===\\n\"" \
  -ex "print x[0]" \
  -ex "continue" \
  -ex "echo \"\\n=== 断点7: final norm 后 hidden ===\\n\"" \
  -ex "print hidden[0]" \
  -ex "continue" \
  -ex "echo \"\\n=== 断点8: greedy 输出 ===\\n\"" \
  -ex "print best_id" \
  -ex "continue" \
  -ex "quit"
