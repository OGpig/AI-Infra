# AI-Infra

![board](https://img.shields.io/badge/board-RK3576%20%7C%20TL3576--MiniEVM-blue)
![toolchain](https://img.shields.io/badge/toolchain-aarch64--linux--gnu--gcc%2011.4.0-informational)
![runtime](https://img.shields.io/badge/RKNPU%20driver-v0.9.8%20%7C%20RKNN--Toolkit2%202.3.2-success)
![workflow](https://img.shields.io/badge/workflow-WIN%20%E2%86%92%20VM%20%E2%86%92%20BOARD-orange)

面向 RK3576 边缘端的 AI 推理工程：**三端分离**的开发环境（Windows 编码 / Linux 虚拟机编译与模型转换 / 开发板部署实测），
所有代码经 Git 版本管理，同步托管于 <https://github.com/OGpig/AI-Infra>。

本仓库的第一职责不是"跑某个模型"，而是**把三端环境的口径钉死**：谁负责什么、文件放哪里、
工具在哪个绝对路径、每条命令在哪个环境执行。后续所有实验都在这个地基上进行。

**[从权重到首个 Token · RK3576 端侧推理实验手册](docs/rk3576-lab/)** 用 10 章 41 个问答，从一行真实权重讲到双核调度、KV 复用和 Linux 性能诊断。[下载单文件 HTML](docs/rk3576-lab.html) 后可离线检索、逐步观察 KV 扩容，或切换自研与 RKLLM 的 CPU、NPU 和内存时间线。附[板端采样与复算工具](tools/fieldbook/)和[终端记录](docs/rk3576-lab-commands.md)。

**[AI Infra 岗位面经 · C++ / 嵌入式 / Linux / 模型推理](docs/ai-infra-interview-v2-README.md)** 按问题、清晰回答、项目联系和追问整理，适合围绕当前 RK3576 项目准备面试。

**[从 RKLLM 约束到自定义端侧推理框架](docs/project-deep-dive.md)** 是当前项目的主叙事文档。它从为什么做这个项目开始，沿着 Qwen2.5-0.5B 的结构、HF 权重到 QWPK Pack、数据分块、CPU/NPU 调度、KV Cache 和板端实测逐层展开，并记录每项工程取舍的原因、效果和代价。

需要快速复述时可先看[项目工作摘要](docs/project-story.md)，再回到深度说明查看源码和实验细节。

**[面试现场可运行命令卡](docs/ai-infra-interview-v2-runnable-commands.md)** 覆盖三端环境确认、模型和 Pack 检查、交叉编译、推理采集、proc、NPU debugfs 与 strace。另有[板端专用命令卡](docs/ai-infra-interview-v2-runnable-board.md)。

**[Linux 调试指令与项目实践](docs/linux-debug-commands-project.md)** 按系统、进程、CPU、内存、系统调用、NPU、I/O、二进制和网络整理常用命令，并给出当前 RK3576 项目的具体观察方法。

**[端侧大模型推理 · 算子实战手册（PDF）](output/pdf/operator-handbook.pdf)** · [交互版 HTML](docs/operator-handbook.html) · [制作与检查记录](docs/operator-handbook-commands.md)。用一条请求串起张量形状、量化、双核调度、KV 常驻和多请求消融。下载后用浏览器打开 HTML，即可检索 10 章讲解、勾选 46 项检查并练习 22 道自测。

**[自研原生 KV 常驻版与 RKLLM W8A8 同板对照](docs/resident-vs-rk8.md)** 在 37 至 4071 个输入 token 下比较进程启动、首词延迟、逐词间隔、CPU、双核 NPU 和内存占用，另附中英文困惑度与输出片段。

**[RK3576 原生 KV 常驻与增量更新](docs/resident-kv.md)** 让 NPU 复用打包好的 K 和 V。999 token 输入下，生成间隔从 85.15 降至 72.81 ms，另测 4K 完整模型、16K 算子和扩容延迟。

**[把 QKᵀ 和 PV 交给 RK3576 双核 NPU](docs/attention-npu.md)** 对照 CPU、全程 NPU 矩阵乘与分阶段调度。999 token 输入下，Prefill 的 Attention 耗时从 5.48 秒降至 1.83 秒。附[实测数据](results/attention-npu/summary.csv)。

**[长上下文与访存瓶颈](docs/long-context-memory.md)** 从 8K 完整模型到 32K 注意力内核，结合 A72 硬件事件、相同计算的冷热页对照和频率实验，分析 GQA 如何缓解重复读取。附[实测图](results/long-context/memory.svg)。

**[RK3576 连续合批与调度实验](docs/serving-lab.md)** 对照 M1/M2/M4 解码、错峰请求、预填充分块、固定页池、写时复制和淘汰策略，附[错峰输出时间线](results/serving-lab/timeline.svg)。

**[多请求分页 KV 与前缀共享实验](docs/paged-lab.md)** 在 RK3576 上对照四个请求的内存、首次响应、流式输出间隔和总吞吐，附[实测时间线](results/paged-lab/timeline.svg)。

**[RK3576 KV Cache 与注意力消融](docs/kv-ablation.md)** 对比 GQA 分组复用、NEON、存储布局、FP16 / INT8 KV、在线 softmax 和分页。含 103 至 999 token 的板测、分阶段计时与十段中英文困惑度。

**[Qwen 端侧推理与 C++ 调度详解](docs/qwen-cpp-scheduling.html)** 以 w60 的 103 个输入和 24 个输出为例，分 41 讲对照 11 份源码。可以切换首块、尾块和单行解码，查看分段提交、线程同步和三轮原始日志。附 [构建与验证记录](docs/qwen-cpp-scheduling-commands.md)。

**[AI Infra 算子面试手册](docs/ai-infra-interview.html)** 收录 14 章导读、270 道主问题和 270 道追问。「端侧面试串讲」的 30 道题附详细推导。把两个 HTML 文件下载到同一目录即可离线互相跳转。附 [初版构建与验证记录](docs/ai-infra-interview-commands.md)。

**[GPTQ 与 AWQ 思路迁移到 W8A8](docs/w8-transfer.md)** 在 RK3576 上对照四种方案，解释为什么局部误差下降后，中文困惑度仍可能上升。附[逐段评分](results/w8-transfer/quality.json)和[三轮生成测速](results/w8-transfer/timing.json)。

**[分层混合 INT8 板测](docs/int8-mixed.md)** 比较三种分配策略和统一量化，附 [24 层投影选择图](results/int8-mixed/policies.png)。

**[INT8 对称与非对称量化板测](docs/int8-affine.md)**。分开比较权重和激活的零点策略，包含十段中英文困惑度与 RK3576 延迟、内存、CPU 和 NPU 采样。

**从源码读起：[纯 CPU 读取 HF 到 INT8 端侧推理的完整复盘](docs/hf-cpu-to-int8-retrospective.md)**。按瓶颈梳理调试工具、有效和无效的改动，并用一条板端请求手算指标。

**2026-12-14 · [W8A8 调度实测与完整推理流程](docs/int8-eval-dec14.md)**：
自研 C++ 的 Prefill / Decode 分档共享权重，对照 RKLLM W8A8、FP16 与原始 HF 质量参考。
[资源时间线](results/int8-dec14/timeline.png) · [实验命令](docs/int8-eval-dec14-commands.md)

> **当前主线（2026-12-06 起）：C++ 直连 NPU，不再依赖 `.rkllm`。**
> HF 权重 → 自己的 INT4/INT8 量化 → `rknn_matmul`（`INT8×INT4`，即 W4A8）→ 自己的 KV/attention/解码。
> 已完成：24 层数值正确（168 投影 / 304,128 个 int32 精确），板端可生成；
> 权重常驻 + 批量 prefill（M=64）+ 词表头上 NPU，当前 **TTFT 601–620 ms / decode 14.5–16.4 tok/s /
> RSS 626 MiB**（对照 rkllm：193 ms / 15.2 tok/s / 741 MiB）。
> 工作重心是**调度与性能优化**；rkllm 路线降级为对照基线（格式逆向见 §7 文档）。
> 代码在 [`research/direct-matmul-dec06/cpp`](research/direct-matmul-dec06/cpp)，
> 路线图见 [docs/roadmap-direct-npu.md](docs/roadmap-direct-npu.md)，
> 首轮实测见 [docs/exp-direct-matmul-review.md](docs/exp-direct-matmul-review.md)。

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
| 编译与转换端 | **VM** | `192.168.31.17` | `tronlong` / 已配置 SSH 公钥免密 | `/home/tronlong/Desktop/AI Infra` | 交叉编译、ONNX→RKNN 转换、本地 x86 自测 |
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
│   ├── c/                       # 板端 C 源码 → 在 VM 交叉编译
│   ├── cpp/                     # 板端 C++ 源码（RKLLM 推理 + 硬件遥测）
│   ├── python/                  # 板端 Python 推理/评测脚本
│   └── prompts/                 # 基准测试输入（可复现）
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
├── tools/                       # 容器格式工具（3 个；其余已合并或迁至 research/）
│   ├── rkllm_fmt.py             # 解析头部/元数据/291 条目录（XOR 解名、类型号、dims）
│   ├── rkllm_map.py             # 内容检索定位权重偏移；layout 打印区段划分
│   └── rkllm_write.py           # 从 HF 写出完整 fp16 .rkllm（SHA 与厂商一致）
├── research/rkllm-codec/        # 可插拔量化：HF → .rkllm，量化算法可替换
│   ├── quantize.py              # baseline|mse|awq|gptq（量化与打包分离）
│   ├── calib.py                 # 逐通道 |x| 与分组 X^T X（AWQ/GPTQ 用）
│   ├── convert_tunable.py       # 主程序：按 policy 逐张量选策略写整文件
│   ├── sim_eval.py              # 不上板先看 PPL
│   └── run_pipeline.sh          # 一键：自检 → 生成 → 校验 → PPL
├── third_party/rkllm/           # RKLLM C API 头文件 + aarch64 运行库（.so 不入库）
├── models/                      # .onnx / .rknn / .rkllm（大文件不入库，见 .gitignore）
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

LLM（Qwen）路径：

```bash
bash scripts/convert/convert_rkllm_all.sh     # [VM] 三档 .rkllm（需 conda RKLLM-Toolkit）
bash scripts/build/build_cpp_aarch64.sh       # [VM] 交叉编译 llm_bench（链接 librkllmrt）
bash scripts/sync/deploy_to_board.sh          # [WIN] 部署模型 + 二进制
bash scripts/board/remote_run.sh "sh /userdata/ai-infra/scripts/run_qwen_bench.sh 64"
```

CNN 模型转换：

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

## 5. 演示二：Qwen2.5-0.5B 三档量化实测（当前主线）

把 0.5B 级 LLM 压到 2 GB 内存的板子上，量化档位的选择直接决定"能不能用"。
三档全部实测（贪心解码，`max_new_tokens=64`，先预热一轮）：

| 档位 | 文件体积 | 进程 RSS | 峰值 HWM | decode tok/s | TTFT(30 tok) | 系统剩余内存 |
|---|---|---|---|---|---|---|
| FP16 | 1214.8 MiB | 1366.5 MiB | 1609.0 MiB | 8.7 | 192 ms | **39.8 MiB**（贴 OOM 边缘） |
| W8A8 | 747.1 MiB | 901.0 MiB | 1141.8 MiB | 14.7 | 175 ms | 516 MiB |
| **W4A16** | **587.2 MiB** | **740.9 MiB** | **981.7 MiB** | **17.3** | 168 ms | **660 MiB** |

三条可量化结论：

1. **decode 是带宽墙**：三档的有效带宽都落在 `10.6–11.5 GB/s`（体积 × tok/s），
   4bit 相对 FP16 的 `2.0×` 提速 ≈ 体积比 `2.07×`——省下的字节直接变成速度；
2. **NPU 利用率 <5%**：6 TOPS 的板子跑 0.5B 只有 ~0.09 TFLOPS 有效算力，瓶颈是访存不是算力；
3. **长上下文坍塌**：prompt 从 30 → 1164 token，prefill 从 178 → 93 tok/s，TTFT 从 168 ms → 12.5 s。

推理程序是自写的 C++（`src/cpp/llm_bench.cpp`，60 KB 二进制），内置 20 ms 采样线程，
按 LOAD / PREFILL / DECODE 分阶段采集 RSS、HWM、CPU%、NPU 频率与负载、温度，输出 JSON 到 `results/`。

完整实验过程、指标定义、9 组数据与工程建议见 **[docs/exp-qwen05b.md](docs/exp-qwen05b.md)**；
量化数学原理（仿射量化、分组、GPTQ/GDQ、为什么 4bit 权重仍可用）见 **[docs/quantization.md](docs/quantization.md)**。

## 6. 已验证的软件栈

| 层 | 组件 | 版本 / 路径 |
|---|---|---|
| BOARD 硬件 | RK3576 / TL3576-MiniEVM | 8 核，2 GB，`/userdata` 可用 14 GB |
| BOARD OS | Buildroot（Linux 6.1.115-rt16） | RKNPU driver **v0.9.8** |
| BOARD 运行时 | `librknnrt.so`（CNN） / `librkllmrt.so`（LLM） | `/usr/lib/`，前者 7.2 MB、后者 6.2 MB（**RKLLM 1.1.4**） |
| BOARD Python | Python 3.11.8 + numpy 1.26.4 | 板端评测脚本用 |
| VM 交叉编译器 | `aarch64-linux-gnu-gcc` / `g++` | **11.4.0**，`/usr/bin/`（g++ 于 2026-12-06 补装） |
| VM 转换环境 | conda `RKNN-Toolkit2` | Python 3.8.20，**rknn-toolkit2 2.3.2**（CNN） |
| VM LLM 转换环境 | conda `RKLLM-Toolkit` | Python 3.8.20，**rkllm-toolkit 1.1.4**（LLM，配 transformers 4.45） |
| VM 依赖 | torch 2.4.0 / onnx 1.17.0 / onnxruntime 1.19.2 / opencv 4.13.0 | 同环境 |
| VM 参考工程 | `rknn_model_zoo` | `/home/tronlong/rknn_model_zoo`（含 `rknpu2` 头文件与 `librknnrt.so`） |
| WIN 工具 | Git 2.55.0 / Python 3.12.10(paramiko) | `ssh`/`scp`/`tar` 走 Git Bash |

---

## 7. 文档索引

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [docs/environment.md](docs/environment.md) | 三端 IP/账号/路径/工具绝对路径与版本、连通性自检命令 | 换机器、换人接手、路径记不清 |
| [docs/workflow.md](docs/workflow.md) | 任务分配、数据流方向、"谁能写哪里"、命名与 Git 提交规范 | 开始一个新实验前 |
| [docs/commands.md](docs/commands.md) | **命令台账**：每条命令 + 运行环境 + 结果，按时间追加 | 复现某个结果、查"当时怎么跑的" |
| [docs/exp-qwen05b.md](docs/exp-qwen05b.md) | Qwen2.5-0.5B 实验：体积评估、三档量化、C++ 推理、9 组指标与结论 | 看端侧 LLM 的真实水平 |
| [docs/quantization.md](docs/quantization.md) | 量化数学原理：仿射量化、分组、GPTQ/GDQ、位宽核算 | 想搞清"为什么 587 MiB" |
| [docs/rkllm-internals.md](docs/rkllm-internals.md) | RKLLM 内部：可读源码边界、量化器还原、ggml 血缘、优化空间 | 想调量化参数/换校准集/读懂运行时 |
| [docs/rkllm-format.md](docs/rkllm-format.md) | **.rkllm 字节格式规格**：目录/类型号/数据区布局/16×32 分块重排/FP16 全量复现验证 | 想自己打包模型、核对词表与权重落位 |
| [docs/exp-own-quant.md](docs/exp-own-quant.md) | 自研转换与量化：fp16 写出器 SHA 一致、自研 int4 + PPL 评估、平滑变换证据 | 想自己改权重/换量化算法 |
| [research/rkllm-codec/TUNING.md](research/rkllm-codec/TUNING.md) | **可插拔量化**：五层可改点、policy 用法、PPL 消融、硬限制 | 想换量化算法并出可上板模型 |
| [docs/exp-quant-methods.md](docs/exp-quant-methods.md) | **控制变量实验**：7 种 weight-only INT4 方法的 PPL 与板端指标（含非线性上界） | 判断"换量化方法值不值" |
| [docs/npu-matmul-api.md](docs/npu-matmul-api.md) | **直接驱动 NPU**：rknn_matmul 的 11 种 dtype 组合（含 W4A8）、对齐/布局/量化约束、自建 runtime 路径 | 想绕开 rkllm 自己定义格式 |
| [docs/exp-direct-matmul-review.md](docs/exp-direct-matmul-review.md) | **审阅+实测**：C++17 直连 NPU 的流程正确性、板端指标、瓶颈分解与修法 | 判断自建 runtime 现在能不能用 |
| [docs/roadmap-direct-npu.md](docs/roadmap-direct-npu.md) | **主线路线图**：P1–P6 优化项、验收口径、代码与同步约定 | 接手优化工作时先看 |
| [docs/debugging-methodology.md](docs/debugging-methodology.md) | **调试方法论**：TTFT 慢 5 倍的定位全过程（斜率→相位→微基准→证伪→strace） | 遇到"为什么慢"时按这套走 |
| [results/README.md](results/README.md) | **实验索引**：每个 JSON 的主题与关键数字（含被否决的方案） | 想知道"某个改动值不值" |
| [docs/walkthrough-hf-to-npu.md](docs/walkthrough-hf-to-npu.md) | **端到端走查（Markdown）**：HF 结构 → 拆解分块 → CPU+NPU 分工 → 一句 prompt 逐函数逐维走完 | 想读懂实现细节 |
| [docs/walkthrough-hf-to-npu.html](docs/walkthrough-hf-to-npu.html) | **同上，单页 HTML**：公式用 LaTeX（MathJax 渲染），变量出现处就地解释，无大表格 | 浏览器直接阅读/打印 |

## 8. 约定速查

- 三端路径**只改** `scripts/env.sh` 与 `docs/environment.md`，其他地方不得硬编码；
- 编译**只在 VM 做**，Windows 不放编译器产物之外的中间文件；
- 板端**只读部署目录**，不在板子上改代码，改完从 WIN 重新部署；
- 大文件（`.onnx` / `.rknn` / 数据集）不进 Git，用 `models/`、`data/` 本地保留并在 commit 说明里记录校验和；
- 每次实验结束：`commands.md` 追加命令 → `results/` 落指标 → 一次 commit。
