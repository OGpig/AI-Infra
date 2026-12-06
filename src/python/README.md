# src/python/

板端 Python 侧代码（推理封装、精度评测、指标采集）。

## 运行环境

**BOARD** 上的 `/usr/bin/python3`（3.11.8，已带 numpy 1.26.4）。

板端不自带 `rknn-toolkit-lite2`，接入 NPU 推理时二选一：

1. **推荐**：C 侧用 `librknnrt.so`（`src/c/`），Python 只做前后处理与指标；
2. 需要纯 Python 时，在 VM 上下载对应 aarch64 wheel 推到板上安装
   （板内已有 `/userdata/rknn_toolkit2-2.3.0-cp311-cp311-manylinux…aarch64.whl`）。

## 约定

- 脚本可执行入口统一 `if __name__ == "__main__":`，参数走 `argparse`，不写死路径；
- 输出指标一律 JSON 到 `/userdata/ai-infra/results/`，文件名 `<exp-id>_<metric>.json`；
- 依赖只用板上已装库，新增依赖要写进 `docs/environment.md` §3.3。
