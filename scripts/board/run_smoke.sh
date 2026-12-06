#!/bin/sh
# ============================================================================
# scripts/board/run_smoke.sh   [BOARD 执行]
# 运行环境冒烟测试程序，确认部署链路可用。
# 用法: sh /userdata/ai-infra/scripts/run_smoke.sh
# ============================================================================
set -e
BOARD_DIR=/userdata/ai-infra
BIN="${BOARD_DIR}/bin/hello_env"

if [ ! -x "${BIN}" ]; then
    echo "缺少可执行文件: ${BIN}" >&2
    exit 1
fi

echo "--- uname ---"
uname -a
echo "--- run ---"
"${BIN}"
