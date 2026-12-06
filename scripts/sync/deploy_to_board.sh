#!/usr/bin/env bash
# ============================================================================
# scripts/sync/deploy_to_board.sh   [WIN 执行]
# 把编译产物 + 板端脚本 + 模型 推送到开发板固定目录。
#
# 开发板固定布局:
#   /userdata/ai-infra/bin       可执行文件
#   /userdata/ai-infra/models    .rknn 模型
#   /userdata/ai-infra/scripts   板端运行脚本
#   /userdata/ai-infra/data      输入数据 / 校准集
#   /userdata/ai-infra/results   实测日志与指标
#   /userdata/ai-infra/logs      运行日志
#
# 用 tar --transform 做路径重写，不需要本地临时暂存目录。
# ============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

echo "[WIN ] 检查待部署内容 ..."
if ! compgen -G "${PROJECT_ROOT}/build/out/bin/*" > /dev/null; then
    echo "[WIN ] 警告: build/out/bin 为空，请先运行 scripts/build/build_on_vm.sh"
fi
echo "[WIN ] 可执行文件: $(ls -1 "${PROJECT_ROOT}/build/out/bin" 2>/dev/null | tr '\n' ' ')"
echo "[WIN ] 模型: $(ls -1 "${PROJECT_ROOT}/models"/*.rknn 2>/dev/null | sed 's|.*/||' | tr '\n' ' ')"

echo "[WIN ] 推送 -> [BOARD] ${BOARD_DIR}"
tar -czf - \
    --transform 's|^build/out/bin/|bin/|' \
    --transform 's|^scripts/board/|scripts/|' \
    --transform 's|^src/prompts/|data/prompts/|' \
    --exclude='remote_run.sh' \
    -C "${PROJECT_ROOT}" build/out/bin scripts/board src/prompts models 2>/dev/null \
  | ssh -o BatchMode=yes "${BOARD_SSH}" \
      "mkdir -p '${BOARD_DIR}''/bin' '${BOARD_DIR}'/models '${BOARD_DIR}'/scripts \
                 '${BOARD_DIR}'/data '${BOARD_DIR}'/results '${BOARD_DIR}'/logs \
       && tar -xzf - -C '${BOARD_DIR}' \
       && chmod +x '${BOARD_DIR}'/bin/* '${BOARD_DIR}'/scripts/*.sh 2>/dev/null \
       && echo '[BOARD] 部署结果:' \
       && find '${BOARD_DIR}' -maxdepth 2 -type f | sed 's|${BOARD_DIR}|  /userdata/ai-infra|' | head -40"

echo "[WIN ] 部署完成"
