# AI-Infra

瑞芯微 RK3576（创龙 TL3576-MiniEVM）端侧 AI 实验仓库。Windows 维护源码与 Git，Ubuntu VM 负责编译和模型转换，开发板负责部署验证、实测和调试。

## 目录结构

```text
src/c/             板端 C 源码（在 Windows 编辑，VM 交叉编译）
src/python/        Python 推理与评测源码
scripts/env.sh     两台远端的地址、账号、工作目录和工具配置
scripts/build/     WIN 构建入口、VM 交叉编译脚本
scripts/convert/   ONNX → RKNN 转换脚本及 WIN 调用入口
scripts/sync/      推送源码、部署产物、拉回结果
scripts/board/     板端运行脚本及 WIN 远程调用入口
scripts/record.sh  从 WIN 执行并登记一条实验命令
build/out/bin/     VM 编译后取回 Windows 的 ARM64 程序（生成，不入 Git）
models/            Windows 保留 ONNX 与 RKNN；Git 仅记录来源和校验和
results/           从板端回收的小型指标、报告；原始日志回到 logs/
assets/            演示素材
docs/              环境说明、实验流程、命令台账
```

## 三端分工

| 执行端 | 地址 | 固定项目目录 | 负责什么 |
|---|---|---|---|
| WIN | 本机 | `F:\ToolsForFuture\AI Infra` | 唯一源码工作区；用 SSH 控制另外两端；保留源码、转换脚本、二进制和模型；提交并推送 Git |
| VM | `tronlong@192.168.31.17` | `/home/tronlong/Desktop/AI Infra` | 用 GCC 交叉编译 ARM64 程序，用 RKNN-Toolkit2 转换模型 |
| BOARD | `root@192.168.31.153` | `/userdata/ai-infra` | 从 `bin/`、`models/`、`scripts/` 运行；输入放 `data/`，指标写 `results/`，日志写 `logs/` |

VM 和 BOARD 不各自维护 Git 副本。所有传输由 Windows 发起：源码到 VM，编译及转换产物先回 Windows，再部署上板。

## 演示：从源码到板端

在本机 **Git Bash** 的仓库根目录执行。两台设备须在同一可达网络，且已通过 [SSH 自检](docs/environment.md)。将示例实验 ID 换成本次实验的 ID。

```bash
bash scripts/record.sh exp-demo WIN 'bash scripts/build/build_on_vm.sh'
bash scripts/record.sh exp-demo WIN 'bash scripts/sync/deploy_to_board.sh'
bash scripts/record.sh exp-demo BOARD 'sh scripts/run_smoke.sh'
bash scripts/record.sh exp-demo WIN 'bash scripts/sync/fetch_results.sh'
```

2026-12-06 实机输出节选：

```text
hostname    : RK3576-Tronlong
arch        : aarch64 (ARM64)  <- 交叉编译目标正确
compiler    : 11.4.0
loop        : 20000000 iters in 173.7 ms (acc=99999995000000)
=== smoke test OK ===
```

这是一次 **CPU 链路冒烟测试**，不是 NPU 推理延迟。另用 VM 已有的 MobileNetV2 样例验证了 ONNX → RKNN（FP16）→ 回传 → 部署。Windows、VM、BOARD 上的程序和 RKNN 文件分别具有相同 SHA-256；详见[模型台账](models/README.md)和[验证记录](docs/commands.md#exp-20261206-env-contract)。尚未测该模型的精度、吞吐或推理时延。

复现模型转换（样例 ONNX 的 VM 来源见模型台账）：

```bash
bash scripts/record.sh exp-demo WIN 'bash scripts/convert/convert_on_vm.sh models/mobilenetv2-12.onnx --no-quant'
```

## 项目约定

- [环境说明](docs/environment.md)：SSH、工具绝对路径与版本、板端布局。
- [工作流程](docs/workflow.md)：任务分配、数据流、Git 提交和结果归档。
- [命令台账](docs/commands.md)：按实验逐条记命令、实际执行端、结果和失败重试，不记录凭据。
- [GitHub 仓库](https://github.com/OGpig/AI-Infra)：源码、脚本及可复核的实验结果以 Git 提交为准；大模型和编译产物留在 Windows。
