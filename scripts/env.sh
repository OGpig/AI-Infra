#!/usr/bin/env bash
# ============================================================================
# scripts/env.sh —— 三端环境的唯一事实源（Single Source of Truth）
# 所有脚本 source 此文件，不要在别处硬编码 IP / 路径。
# 修改环境时只改这里，并同步更新 docs/environment.md。
# ============================================================================

# ---- 本机 Windows（代码与文档仓库）----------------------------------------
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---- Linux 虚拟机（编译 / 模型转换）---------------------------------------
export VM_USER="tronlong"
export VM_HOST="192.168.31.17"
export VM_SSH="${VM_USER}@${VM_HOST}"
export VM_DIR="/home/tronlong/Desktop/AI Infra"     # 注意：路径含空格，始终加引号
export VM_CONDA_ROOT="/home/tronlong/miniforge3"
export VM_RKNN_ENV="RKNN-Toolkit2"                   # CNN 转换环境
export VM_RKLLM_ENV="RKLLM-Toolkit"                  # LLM 转换环境
export VM_CROSS_CC="aarch64-linux-gnu-gcc"
export VM_CROSS_CXX="aarch64-linux-gnu-g++"   # 2026-12-07 核验已安装，交叉 C++17 可用

# ---- RK3576 开发板（部署 / 实测 / debug）---------------------------------
export BOARD_USER="root"
export BOARD_HOST="192.168.31.153"
export BOARD_SSH="${BOARD_USER}@${BOARD_HOST}"
export BOARD_DIR="/userdata/ai-infra"                # 固定路径，勿随意更改

# ---- 常用远端路径（与文档保持一致）--------------------------------------
export VM_BUILD_DIR="${VM_DIR}/build/out"
export BOARD_BIN_DIR="${BOARD_DIR}/bin"
export BOARD_MODEL_DIR="${BOARD_DIR}/models"
export BOARD_RESULT_DIR="${BOARD_DIR}/results"
