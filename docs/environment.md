# 三端环境口径（Environment Contract）

> **本文档是环境的唯一事实源**，所有路径、地址、版本以此为准。
> 任何脚本里的硬编码都必须能在这里找到出处；变更环境时同时改 `scripts/env.sh` 和本文件。
> 最后核验：2026-12-06（所有条目均为实测输出，非推断）。

---

## 1. 总表

| 项 | **WIN**（本机 Windows） | **VM**（Linux 虚拟机） | **BOARD**（RK3576 开发板） |
|---|---|---|---|
| 定位 | 编码 / 文档 / Git / 远程控制端 | 编译 / 模型转换端 | 部署 / 实测 / debug 端 |
| 地址 | 本机 | `192.168.31.17` | `192.168.31.153` |
| SSH 别名 | — | `vm-ai` | `rk3576` |
| 账号 | — | `tronlong`（已装公钥，日常免密） | `root`（免密） |
| 系统 | Windows | Ubuntu 22.04.5 LTS / kernel 6.8.0-149 / x86_64 | Buildroot / kernel 6.1.115-rt16 / aarch64 |
| 算力 | — | 8 vCPU / 7.7 GB / 196 GB（已用 89%，剩 22 GB） | 8 核 / 1.9 GB / `/userdata` 剩 14 GB |
| 项目根 | `F:\ToolsForFuture\AI Infra` | `/home/tronlong/Desktop/AI Infra` | `/userdata/ai-infra` |
| 可写 | 全部 | 用户目录（`sudo` 需密码） | 全 root，但 `/` 分区仅剩 4.4 GB → **大文件一律放 `/userdata`** |

> VM 路径含空格，所有命令必须加引号；已在 `scripts/env.sh` 中用 `VM_DIR` 统一处理。

---

## 2. 网络与登录

### 2.1 连通性

```bash
ping -n 2 192.168.31.17      # [WIN]
ping -n 2 192.168.31.153     # [WIN]
```

两台均为 0% 丢包、<1 ms（同一局域网 / 宿主桥接）。

### 2.2 SSH 免密（已配置，无需重复执行）

`~/.ssh/config`（WIN）已包含两个别名：

```sshconfig
Host vm-ai          # VM
    HostName 192.168.31.17
    User tronlong

Host rk3576         # BOARD
    HostName 192.168.31.153
    User root
```

VM 的公钥安装过程（仅首次，已执行完毕，记录在命令台账 C-01）：

```bash
# [WIN] 通过 paramiko 用密码登录一次，把 id_ed25519.pub 追加到 ~/.ssh/authorized_keys
"C:/Users/ADMIN/AppData/Local/Programs/Python/Python312/python.exe" vm_setup_key.py
```

- WIN 端 `ssh` / `scp` / `tar` 来自 Git Bash（`/usr/bin`，未装 rsync）。
- VM 端有 `rsync 3.x`（`/usr/bin/rsync`），但**同步统一走 tar-over-ssh**，保证两端脚本一致。

### 2.3 自检一行命令

```bash
ssh vm-ai "uname -m; aarch64-linux-gnu-gcc --version | head -1"
ssh rk3576 "uname -m; cat /sys/kernel/debug/rknpu/version; ls -l /usr/lib/librknnrt.so"
```

预期：

```
x86_64
aarch64-linux-gnu-gcc (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0
---
aarch64
RKNPU driver: v0.9.8
-rw-r--r-- 1 root root 7258952 /usr/lib/librknnrt.so
```

---

## 3. 工具清单（绝对路径 + 实测版本）

### 3.1 VM —— 交叉编译（板端 C/C++）

| 工具 | 绝对路径 | 版本 | 说明 |
|---|---|---|---|
| 交叉 C 编译器 | `/usr/bin/aarch64-linux-gnu-gcc` | **11.4.0** | 产出 ELF aarch64，已验证在板上运行 |
| 交叉 binutils | `/usr/bin/aarch64-linux-gnu-{ar,ld,objdump,strip,readelf,…}` | 2.38 | 完整可用 |
| 本机 gcc / g++ | `/usr/bin/gcc` `/usr/bin/g++` | 11.4.0 | 仅用于 VM 上逻辑自测（`NATIVE=1`） |
| make / cmake | `/usr/bin/make` `/usr/bin/cmake` | 4.3 / 3.22.1 | — |
| 交叉 C++ 编译器 | `/usr/bin/aarch64-linux-gnu-g++` | **11.4.0** | 2026-12-07 核验已安装（旧记录"缺失"已过时）；静态链接 C++17 实测可在板上运行（见 `exp-20261207-pure-cpu-ref`） |

**编译规范**：默认 `-O2 -static`，静态链接规避 Buildroot 的 glibc 版本差异（实测直接可跑）。
需要动态链接 NPU 库（`-lrknnrt`）时改为动态，并确保板上 `/usr/lib/librknnrt.so` 版本匹配。

### 3.2 VM —— 模型转换（conda）

| 工具 | 绝对路径 / 环境 | 版本 | 说明 |
|---|---|---|---|
| conda 安装根 | `/home/tronlong/miniforge3` | miniforge | 未进 PATH，脚本用 `etc/profile.d/conda.sh` 显式激活 |
| **RKNN 转换环境** | `conda activate RKNN-Toolkit2`<br>`/home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python` | Python **3.8.20** | **本项目唯一转换环境** |
| rknn-toolkit2 | 同上 | **2.3.2** | `RKNN().config(target_platform="rk3576")` 实测通过 |
| 依赖库 | 同上 | torch 2.4.0 / torchvision 0.19.0 / onnx 1.17.0 / onnxruntime 1.19.2 / opencv-python 4.13.0.92 / numpy 1.24.4 / scipy 1.10.1 / tqdm 4.67.3 | ONNX 加载、量化校准、精度分析齐备 |
| 参考工程 | `/home/tronlong/rknn_model_zoo` | — | 含 `examples/`、`datasets/`、`3rdparty/rknpu2/` |
| NPU 头文件 | `/home/tronlong/rknn_model_zoo/3rdparty/rknpu2/include/rknn_api.h` | — | C 侧推理必用 |
| 板端运行库（aarch64） | `/home/tronlong/rknn_model_zoo/3rdparty/rknpu2/Linux/aarch64/librknnrt.so` | 2.3.x | 编译 `rknn_demo` 时链接，板端同版本 |

其他 conda 环境（**与本项目无关，勿混用**）：`base`、`RKLLM-Toolkit`、`fvs`、`gateway-py311`、`gpt-sovits-zh`、`rvc`。

### 3.3 BOARD —— 运行与实测

| 工具 | 绝对路径 | 版本 | 说明 |
|---|---|---|---|
| NPU 驱动 | `/sys/kernel/debug/rknpu/version` | **v0.9.8** | 读文件即版本 |
| NPU 运行库 | `/usr/lib/librknnrt.so` | 7 258 952 B（≈ 2.3.x） | 系统自带，与 VM 转换版本对齐 |
| Python | `/usr/bin/python3` | **3.11.8** | 板端 Python 评测 |
| numpy | 同上 | 1.26.4 | 已预装 |
| tar / scp | `/usr/bin/tar` `/usr/bin/scp` | GNU tar 1.35 | 支撑 tar-over-ssh 部署 |
| C 编译器 | **无** | — | 板上不编译，一律 VM 交叉编译 |

板端已存在的历史工程（**不属本仓库，仅记录以免误删**）：`/root/rk3576_cnn_transformer`、`/userdata/rknn_mobilenet_demo`、`/userdata/pulseppg_npu`、`/userdata/yolo`。

### 3.4 WIN —— 编码与编排

| 工具 | 路径 | 版本 |
|---|---|---|
| Git | Git Bash 内 `git` | 2.55.0.windows.3 |
| ssh / scp / tar | `/usr/bin/` | OpenSSH / GNU tar |
| Python（含 paramiko） | `C:/Users/ADMIN/AppData/Local/Programs/Python/Python312/python.exe` | 3.12.10，paramiko 5.1.0（仅用于首次密码登录） |
| 缺失 | `rsync` | — 故同步用 tar-over-ssh |
| Git 远端 | `git@github.com:OGpig/AI-Infra.git` | 走 **SSH 443**：`~/.ssh/config` 中 `Host github.com → ssh.github.com:443`。**HTTPS 推送被代理 502，勿改回** |

---

## 4. 目录映射（同仓库 → 三端）

| 仓库内 | WIN | VM | BOARD |
|---|---|---|---|
| `src/c/` | 源码编写处 | 同步过来的源码 | 不落地（只落二进制） |
| `src/python/` | 源码编写处 | 同步 | 随部署进 `scripts/` 或直接跑 |
| `scripts/` | 编排脚本 | 同步后由 `build_aarch64.sh` 使用 | 仅 `scripts/board/*.sh` 落到 `scripts/` |
| `build/out/bin/` | 产物留存（编译后取回） | 交叉编译输出 | 部署到 `/userdata/ai-infra/bin/` |
| `models/` | onnx 源 + rknn 成品 | 转换工作区 | `/userdata/ai-infra/models/` |
| `results/` | 归档实测指标 | — | `/userdata/ai-infra/{results,logs}/` |
| `docs/` | 唯一存放地 | 不同步（避免双份文档） | — |

板端完整布局：

```
/userdata/ai-infra/
├── bin/         # 可执行文件（hello_env、rknn_demo …）
├── models/      # *.rknn
├── scripts/     # run_smoke.sh / run_infer.sh
├── data/        # 输入样本、校准集
├── results/     # 指标 JSON / CSV
└── logs/        # 运行日志、perf 输出
```

---

## 5. 已知限制（不是坑，是约束）

1. **VM 磁盘 89%**（剩 22 GB）：模型与数据集放 `/data` 或及时清理 `build/`，别在 VM 上留多份 rknn。
2. **板端只有 1.9 GB 内存、`/` 分区剩 4.4 GB**：部署只走 `/userdata`；大校准集不要推到板上。
3. **交叉 C++ 不可用**：需要 C++ 时先装 `g++-aarch64-linux-gnu`（要联网 + sudo 密码），否则用 C。
4. **VM 的 conda 不在默认 PATH**：非交互式 `ssh` 不会加载 `.bashrc`，脚本必须显式 `source conda.sh`。
5. **VM 路径含空格**：`/home/tronlong/Desktop/AI Infra`，任何脚本、scp、tar 都要引号包裹，已由 `scripts/env.sh` 收口。
6. **板端时钟**：`date` 随 RTC 起，可能滞后；`results/` 里的时间戳以 WIN 侧记录为准。

---

## 6. 变更流程

1. 改 `scripts/env.sh`（地址 / 路径）；
2. 改本文件对应表格（含版本号）；
3. 在 `docs/commands.md` 追加一条"环境变更"记录（时间、原因、前后值）；
4. 跑一次冒烟测试，确认 `hello_env` 仍输出 `smoke test OK`；
5. commit：`chore(env): ...`。
