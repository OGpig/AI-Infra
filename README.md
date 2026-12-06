# AI-Infra

![board](https://img.shields.io/badge/board-RK3576%20%7C%20TL3576--MiniEVM-blue)
![toolchain](https://img.shields.io/badge/toolchain-aarch64--linux--gnu--gcc%2011.4.0-informational)
![runtime](https://img.shields.io/badge/RKNPU%20driver-v0.9.8%20%7C%20RKNN--Toolkit2%202.3.2-success)
![workflow](https://img.shields.io/badge/workflow-WIN%20%E2%86%92%20VM%20%E2%86%92%20BOARD-orange)

面向 RK3576 边缘端的 AI 推理工程：**三端分离**的开发环境（Windows 编码 / Linux 虚拟机编译与模型转换 / 开发板部署实测），
所有代码经 Git 版本管理，同步托管于 <https://github.com/OGpig/AI-Infra>。

本仓库的第一职责不是"跑某个模型"，而是**把三端环境的口径钉死**：谁负责什么、文件放哪里、
工具在哪个绝对路径、每条命令在哪个环境执行。后续所有实验都在这个地基上进行。

---

## 1. 三端架构

```
┌──────────────────────────┐        tar over ssh        ┌──────────────────────────┐
│  WIN  本机 Windows        │  ───────────────────────▶  │  VM  Ubuntu 22.04 虚拟机  │
│  F:\ToolsForFuture\AI Infra│  src/ scripts/             │  /home/tronlong/Desktop/  │
│                          │                            │      AI Infra             │
│  · 编码 / 文档 / Git 仓库  │  ◀───────────────────────  │  · aarch64 交叉编译       │
│  · 发起全部远程操作        │      build/out/bin         │  · RKNN 模型转换(conda)   │
└──────────────────────────┘                            └──────────────────────────┘
             │                                                        │
             │ scp / ssh (免密)                          编译产物 + 模型 │
             ▼                                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  BOARD  RK3576 (TL3576-MiniEVM, 8×A-core, 2 GB, Buildroot)                     │
│  /userdata/ai-infra/{bin,models,scripts,data,results,logs}                     │
│  · 最终部署 / 指标实测 / 性能剖析 / debug                                       │
└──────────────────────────────────────────────────────────────────────────────┘
```

| 角色 | 环境代号 | 地址 | 账号 / 认证 | 主目录 | 职责 |
|---|---|---|---|---|---|
| 编码与控制端 | **WIN** | 本机 | — | `F:\ToolsForFuture\AI Infra` | 写代码、写文档、Git、发起所有远程命令 |
| 编译与转换端 | **VM** | `192.168.31.17` | `tronlong` / 已配置 SSH 公钥免密（原密码 `tronlong`） | `/home/tronlong/Desktop/AI Infra` | 交叉编译、ONNX→RKNN 转换、本地 x86 自测 |
| 部署与实测端 | **BOARD** | `192.168.31.153` | `root` / 免密（密钥） | `/userdata/ai-infra` | 部署、跑指标、profile、debug |

> 完整环境口径（含每个工具的绝对路径与版本）见 **[docs/environment.md](docs/environment.md)**。

---

## 2. 目录结构

```
AI-Infra/
├── README.md                    # 本文件：总览 + 目录 + 演示
├── .gitignore                   # 忽略产物/大模型
├── docs/
│   ├── environment.md           # 三端环境口径：地址、账号、路径、工具版本（唯一事实源）
│   ├── workflow.md              # 任务分配、数据流、命名与 Git 规范
│   └── commands.md              # 命令台账：每条命令 + 所在环境 + 结果
├── src/
│   ├── c/                       # 板端 C/C++ 源码 → 在 VM 交叉编译
│   └── python/                  # 板端 Python 推理/评测脚本
├── scripts/
│   ├── env.sh                   # 三端地址与路径的唯一事实源（所有脚本 source 它）
│   ├── sync/
│   │   ├── push_to_vm.sh        # [WIN] 源码 → VM
│   │   ├── deploy_to_board.sh   # [WIN] 产物+脚本+模型 → 板
│   │   └── fetch_results.sh     # [WIN] 板 results/logs → 本机
│   ├── build/
│   │   ├── build_aarch64.sh     # [VM] aarch64 交叉编译
│   │   └── build_on_vm.sh       # [WIN] 同步→编译→取回（一键）
│   ├── convert/
│   │   ├── onnx2rknn.py         # [VM] ONNX→RKNN（FP16/INT8）
│   │   └── convert_on_vm.sh     # [WIN] 远端转换 + 取回
│   └── board/
│       ├── remote_run.sh        # [WIN] 在板上执行任意命令
│       ├── run_smoke.sh         # [BOARD] 冒烟测试
│       └── run_infer.sh         # [BOARD] 推理入口（模板）
├── models/                      # .onnx / .rknn（大文件不入库，见 .gitignore）
├── build/out/bin/               # 编译产物（VM 交叉编译 → 取回 WIN）
├── results/                     # 实测指标与日志（从 BOARD 拉回）
└── assets/                      # README 配图/截图
```

**三端同名映射**：`src/` `scripts/` `models/` 在三端保持同名目录，产物统一落 `build/out/bin`，
因此任何一份代码在任一端都能靠 `scripts/env.sh` 找到自己的位置。

---

## 3. 快速开始

```bash
# 0) 环境自检（三端连通性 + 工具版本）
ssh tronlong@192.168.31.17 "uname -a"
ssh rk3576 "uname -a"

# 1) 写代码到 src/c/，然后一键构建：WIN 同步 → VM 交叉编译 → 产物取回
bash scripts/build/build_on_vm.sh

# 2) 部署到开发板（产物 + 板端脚本 + 模型）
bash scripts/sync/deploy_to_board.sh

# 3) 板上运行 / 实测
bash scripts/board/remote_run.sh "sh /userdata/ai-infra/scripts/run_smoke.sh"

# 4) 结果拉回
bash scripts/sync/fetch_results.sh
```

模型转换：

```bash
bash scripts/convert/convert_on_vm.sh models/xxx.onnx            # INT8（需 --dataset）
bash scripts/convert/convert_on_vm.sh models/xxx.onnx --no-quant  # FP16
```

---

## 4. 演示：环境冒烟测试（已验证通过）

`src/c/hello_env.c` 是一个最小的端到端探针：Windows 写 → 虚拟机交叉编译 → 开发板执行。

```
[WIN ] push  src/ scripts/  ->  [VM] /home/tronlong/Desktop/AI Infra
[VM  ] 交叉编译: aarch64-linux-gnu-gcc -> aarch64
[VM  ] -> /home/tronlong/Desktop/AI Infra/build/out/bin/hello_env  (720K)
[VM  ] 产物架构校验:
       hello_env: ELF 64-bit LSB executable, ARM aarch64, statically linked, for GNU/Linux 3.7.0
[WIN ] 产物已落地: build/out/bin

[WIN ] -> [BOARD] sh /userdata/ai-infra/scripts/run_smoke.sh
=== AI-Infra environment smoke test ===
hostname    : RK3576-Tronlong
time        : 2026-12-06 08:58:12
arch        : aarch64 (ARM64)  <- 交叉编译目标正确
pointer size: 8 bytes
compiler    : 11.4.0
loop        : 20000000 iters in 179.5 ms (acc=99999995000000)
=== smoke test OK ===
```

这一条输出同时证明了四件事：① 三端网络与免密可用；② 交叉编译目标正确（ELF aarch64）；
③ 静态链接在 Buildroot 上可直接跑；④ 板端 NPU 侧运行环境齐备（RKNPU driver v0.9.8 + `librknnrt.so`）。

---

## 5. 已验证的软件栈

| 层 | 组件 | 版本 / 路径 |
|---|---|---|
| BOARD 硬件 | RK3576 / TL3576-MiniEVM | 8 核，2 GB，`/userdata` 可用 14 GB |
| BOARD OS | Buildroot（Linux 6.1.115-rt16） | RKNPU driver **v0.9.8** |
| BOARD 运行时 | `librknnrt.so` | `/usr/lib/librknnrt.so`（7.2 MB） |
| BOARD Python | Python 3.11.8 + numpy 1.26.4 | 板端评测脚本用 |
| VM 交叉编译器 | `aarch64-linux-gnu-gcc` | **11.4.0**，`/usr/bin/` |
| VM 转换环境 | conda `RKNN-Toolkit2` | Python 3.8.20，**rknn-toolkit2 2.3.2** |
| VM 依赖 | torch 2.4.0 / onnx 1.17.0 / onnxruntime 1.19.2 / opencv 4.13.0 | 同环境 |
| VM 参考工程 | `rknn_model_zoo` | `/home/tronlong/rknn_model_zoo`（含 `rknpu2` 头文件与 `librknnrt.so`） |
| WIN 工具 | Git 2.55.0 / Python 3.12.10(paramiko) | `ssh`/`scp`/`tar` 走 Git Bash |

---

## 6. 文档索引

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [docs/environment.md](docs/environment.md) | 三端 IP/账号/路径/工具绝对路径与版本、连通性自检命令 | 换机器、换人接手、路径记不清 |
| [docs/workflow.md](docs/workflow.md) | 任务分配、数据流方向、"谁能写哪里"、命名与 Git 提交规范 | 开始一个新实验前 |
| [docs/commands.md](docs/commands.md) | **命令台账**：每条命令 + 运行环境 + 结果，按时间追加 | 复现某个结果、查"当时怎么跑的" |

## 7. 约定速查

- 三端路径**只改** `scripts/env.sh` 与 `docs/environment.md`，其他地方不得硬编码；
- 编译**只在 VM 做**，Windows 不放编译器产物之外的中间文件；
- 板端**只读部署目录**，不在板子上改代码，改完从 WIN 重新部署；
- 大文件（`.onnx` / `.rknn` / 数据集）不进 Git，用 `models/`、`data/` 本地保留并在 commit 说明里记录校验和；
- 每次实验结束：`commands.md` 追加命令 → `results/` 落指标 → 一次 commit。
