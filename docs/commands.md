# 命令台账（Command Log）

> **规则**：每条在终端执行过的命令都要登记，注明**运行环境**（WIN / VM / BOARD）、目的和关键结果。
> 目的不是"留痕"，而是让任何一次实验都能被逐条复现——报错时也能快速定位"上一版是怎么跑通的"。
>
> - 环境代号：`WIN` 本机 Windows（Git Bash）｜`VM` 192.168.31.17｜`BOARD` 192.168.31.153
> - 每条命令行首标注执行环境；`$` 表示 WIN，`vm$` 表示 VM，`board#` 表示 BOARD。
> - **只追加，不修改历史条目**。纠错用新条目说明，保留错误现场。
> - 新增条目格式：`| ID | 时间 | 环境 | 命令 | 目的 | 结果 |`，ID 按周递增（T01…）。

---

## 0. 本次会话总览（2026-12-06）

| 阶段 | 条目 | 结论 |
|---|---|---|
| A 环境打通 | T01–T09 | 三端网络、SSH 免密全部可用 |
| B 工具盘点 | T10–T20 | 交叉编译器、conda/RKNN、板端运行时全部定位 |
| C 链路验证 | T21–T26 | WIN→VM→BOARD 全链路跑通，aarch64 静态二进制在板上执行成功 |
| D 仓库初始化 | T27–T30 | Git 仓库建立并推送 GitHub |

---

## A. 环境打通

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T01 | 08:55 | WIN | `ping -n 2 192.168.31.17` | 测 VM 连通性 | 2/2 收到，0 ms |
| T02 | 08:55 | WIN | `ping -n 2 192.168.31.153` | 测板连通性 | 2/2 收到，0 ms |
| T03 | 08:55 | WIN | `grep -E "192\.168\.31\.(17\|153)" ~/.ssh/known_hosts` | 确认主机指纹已记录 | 两 IP 各有 ed25519/rsa/ecdsa 三条 |
| T04 | 08:56 | WIN | `ssh -o BatchMode=yes rk3576 "uname -a; cat /etc/os-release; nproc; free -m"` | 板端免密验证 | 通过；`Linux RK3576-Tronlong 6.1.115-rt16 aarch64`，Buildroot，8 核，1954 MB |
| T05 | 08:56 | WIN | `ssh -o BatchMode=yes tronlong@192.168.31.17 "uname -a"` | VM 免密验证 | **失败** `Permission denied (publickey,password)` → 需先装公钥 |
| T06 | 08:57 | WIN | `python -m pip install paramiko` | 找可用的密码登录工具 | 失败：index 无可用版本（无外网源） |
| T07 | 08:57 | WIN | `C:/…/Python312/python.exe -c "import paramiko"` | 找已带 paramiko 的解释器 | 成功，paramiko 5.1.0 |
| T08 | 08:57 | WIN | `Python312/python.exe vm_setup_key.py` | 用密码登录一次，写入 `~/.ssh/authorized_keys` | `INSTALLED`，返回 `tronlong-virtual-machine`、Ubuntu 22.04.5 |
| T09 | 08:58 | WIN | `ssh -o BatchMode=yes tronlong@192.168.31.17 "echo KEYAUTH_OK; ls -la ~/Desktop"` | 复验免密 + 看项目目录 | `KEYAUTH_OK`；`Desktop/AI Infra` 存在（空） |

> T05 的失败是本次唯一一次认证失败，处理方式：不安装 sshpass，改走「paramiko 一次性密码登录 → 安装公钥 → 永久免密」，
> 后续所有命令零密码。

---

## B. 工具盘点

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T10 | 08:58 | VM | `ls -d ~/miniforge3 ~/anaconda3 /opt/conda; grep -n conda ~/.bashrc` | 定位 conda | `/home/tronlong/miniforge3`，由 `.bashrc` 初始化（非交互 ssh 不加载） |
| T11 | 08:59 | VM | `conda env list` | 列环境 | base / **RKNN-Toolkit2** / RKLLM-Toolkit / fvs / gateway-py311 / gpt-sovits-zh / rvc |
| T12 | 08:59 | VM | `envs/RKNN-Toolkit2/bin/python -m pip list \| grep -iE "rknn\|onnx\|torch\|numpy\|opencv"` | 确认转换依赖 | rknn-toolkit2 **2.3.2**、onnx 1.17.0、onnxruntime 1.19.2、torch 2.4.0、opencv 4.13.0.92、numpy 1.24.4 |
| T13 | 08:59 | VM | `envs/RKNN-Toolkit2/bin/python -V` | 环境 Python 版本 | **3.8.20** |
| T14 | 09:00 | VM | `for t in aarch64-linux-gnu-gcc gcc g++ make cmake; do command -v $t; done` | 交叉工具链 | `aarch64-linux-gnu-gcc` 有；**`aarch64-linux-gnu-g++` 缺失** |
| T15 | 09:00 | VM | `aarch64-linux-gnu-gcc -v` | 编译器版本 | gcc 11.4.0 (Ubuntu 11.4.0-1ubuntu1~22.04.3) |
| T16 | 09:00 | VM | `ls /home/tronlong/rknn_model_zoo; find … -name rknn_api.h -o -name librknnrt.so` | 找头文件与 aarch64 运行库 | `3rdparty/rknpu2/include/rknn_api.h`、`3rdparty/rknpu2/Linux/aarch64/librknnrt.so` |
| T17 | 09:01 | VM | `python -c "from rknn.api import RKNN; RKNN().config(target_platform='rk3576')"` | 验证 RK3576 转换可用 | `rknn-toolkit2 version: 2.3.2`，`RKNN init + config(rk3576) OK`；VM 为 x86_64 |
| T18 | 09:01 | VM | `make -v; cmake --version; aarch64-linux-gnu-ld -v; rsync -v; git -v` | 补全版本号 | make 4.3 / cmake 3.22.1 / binutils 2.38 / rsync 3.2.7 / git 2.34.1 |
| T19 | 09:02 | BOARD | `uname -a; python3 -V; python3 -c "import numpy"; ls /usr/bin/*gcc*; ls -l /usr/lib/librknnrt.so` | 板端运行时盘点 | Buildroot 6.1.115；Python 3.11.8 + numpy 1.26.4；**无 gcc**；`librknnrt.so` 7 258 952 B |
| T20 | 09:02 | BOARD | `cat /sys/kernel/debug/rknpu/version; cat /proc/device-tree/model; nproc; df -h /userdata` | NPU 与容量 | `RKNPU driver: v0.9.8`；`TL3576-MiniEVM`；8 核；`/userdata` 19 G，剩 14 G |

---

## C. 链路验证（冒烟测试）

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T21 | 09:03 | WIN | `bash scripts/build/build_on_vm.sh` | 一键：同步→交叉编译→取回 | 3 步全通；VM 产出 `build/out/bin/hello_env` 720 K |
| T22 | 09:03 | VM | `file build/out/bin/hello_env` | 校验产物架构 | `ELF 64-bit LSB executable, ARM aarch64, statically linked, for GNU/Linux 3.7.0` |
| T23 | 09:04 | WIN | `bash scripts/sync/deploy_to_board.sh`（首版，含临时暂存目录） | 部署 | 部署成功，但把 WIN 侧脚本 `remote_run.sh` 误推到板上，且清理时触发 safe-delete 拦截 |
| T24 | 09:04 | BOARD | `rm -f /userdata/ai-infra/scripts/remote_run.sh` | 清理误推送文件 | 已删除 |
| T25 | 09:04 | WIN | 改 `deploy_to_board.sh` 用 `tar --transform` 重写路径 + `--exclude` | 消除暂存目录与误推送 | 再部署后板上仅 `bin/hello_env`、`scripts/run_smoke.sh`、`run_infer.sh` |
| T26 | 09:05 | BOARD | `sh /userdata/ai-infra/scripts/run_smoke.sh` | 板端执行验证 | `arch: aarch64`、`smoke test OK`、`20 M iters in 179.5 ms` |

T26 完整输出：

```
--- uname ---
Linux RK3576-Tronlong 6.1.115-rt16-03139-g916039f24146 #1 SMP Tue Oct 28 19:55:40 CST 2025 aarch64 GNU/Linux
--- run ---
=== AI-Infra environment smoke test ===
hostname    : RK3576-Tronlong
time        : 2026-12-06 08:58:12
arch        : aarch64 (ARM64)  <- 交叉编译目标正确
pointer size: 8 bytes
compiler    : 11.4.0
loop        : 20000000 iters in 179.5 ms (acc=99999995000000)
=== smoke test OK ===
```

---

## D. SSH 别名与仓库初始化

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T27 | 09:02 | WIN | 编辑 `~/.ssh/config`，新增 `Host vm-ai` | 统一 VM 登录别名 | `ssh vm-ai` 可用（`vm-ai-ok`） |
| T28 | 09:03 | WIN | `ssh -o BatchMode=yes vm-ai "hostname"; ssh -o BatchMode=yes rk3576 "hostname"` | 双别名复验 | `tronlong-virtual-machine` / `RK3576-Tronlong` |
| T29 | 09:06 | WIN | `git init; git config core.autocrlf false; git add -A; git commit -m "chore(env): …"` | 建仓库 + 首次提交 | commit `ccbfb1c`，21 个文件；`.gitattributes` 强制 LF |
| T30 | 09:08 | WIN | `git push -u origin main`（origin=https://github.com/…） | HTTPS 推送 | **失败** `CONNECT tunnel failed, response 502`（代理拦截 github.com:443） |
| T31 | 09:09 | WIN | `ssh -T -p 443 git@ssh.github.com` | 验证 SSH 443 通道 | `Hi OGpig! You've successfully authenticated` |
| T32 | 09:09 | WIN | `~/.ssh/config` 增加 `Host github.com → ssh.github.com:443`；`git remote set-url origin git@github.com:OGpig/AI-Infra.git` | 改走 SSH | `ssh -T git@github.com` 通过 |
| T33 | 09:10 | WIN | `git push -u origin main` | 推送 | `* [new branch] main -> main`，已跟踪 |
| T34 | 09:10 | WIN | `curl https://api.github.com/repos/OGpig/AI-Infra/commits?per_page=1` | 远端核对 | commit `ccbfb1ca54e…`，根目录 `.gitattributes/.gitignore/README.md/assets/docs/models/results/scripts/src` 全部就位 |

---

## 复现提示

按 A → B → C 顺序执行即可复现"三端打通"；**C 段依赖 B 段结论**（编译器路径、conda 环境名），
换机器时先跑 A/B 再跑 C，不要跳过。

单条复现：

```bash
# 只验证板端能否执行现有二进制
ssh rk3576 "sh /userdata/ai-infra/scripts/run_smoke.sh"

# 只验证 VM 交叉编译器
ssh vm-ai "echo 'int main(){return 0;}' > /tmp/t.c && aarch64-linux-gnu-gcc /tmp/t.c -o /tmp/t && file /tmp/t"
```

## exp-20261206-env-contract

2026-12-06 复核，新实验从 WIN 发起。下表中的 VM / BOARD 表示 SSH 远端实际运行 shell 的位置；WIN 的 `bash` 指 Git Bash，不是 WSL。环境初查的一条 PowerShell SSH 命令误展开了本机的 `$HOME`，其 HOME/OS 输出作废，重新以远端引号及绝对路径验证。历史 T29 中列出的构建脚本当时并未被 Git 跟踪：本次已修正忽略规则，使干净克隆也含两个脚本。

| 执行端 | 实际实验命令（从各端项目根执行，除非写明绝对路径） | 结果 |
|---|---|---|
| VM | `/home/tronlong/miniforge3/bin/conda env list` | 找到 RKNN-Toolkit2 |
| VM | `command -v aarch64-linux-gnu-gcc; aarch64-linux-gnu-gcc --version; command -v aarch64-linux-gnu-g++` | C 为 /usr/bin/aarch64-linux-gnu-gcc 11.4.0；交叉 g++ 不在 PATH |
| VM | `cat /etc/os-release; /home/tronlong/miniforge3/bin/conda --version; /home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python -V` | Ubuntu 22.04.5、conda 26.3.2、Python 3.8.20 |
| VM | `/home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python -c 'from rknn.api import RKNN; import inspect; r=RKNN(); print(inspect.signature(r.load_onnx)); print(r.config(target_platform="rk3576")); r.release()'` | 2.3.2，配置返回 0；load_onnx 的参数名是 inputs |
| VM | `ls -l /home/tronlong/rknn_model_zoo/3rdparty/rknpu2/include/rknn_api.h /home/tronlong/rknn_model_zoo/3rdparty/rknpu2/Linux/aarch64/librknnrt.so` | 头文件及交叉链接库存在 |
| BOARD | `tar --version; cat /proc/device-tree/model; find /userdata/ai-infra -maxdepth 2 -print` | GNU tar 1.35、TL3576-MiniEVM、固定部署目录存在 |
| WIN → VM → WIN | `bash scripts/build/build_on_vm.sh` | 同步 src、scripts；VM 执行 bash scripts/build/build_aarch64.sh；ARM64 静态程序已回到 Windows |
| WIN | `scp -o BatchMode=yes vm-ai:/home/tronlong/rknn_model_zoo/examples/mobilenet/model/mobilenetv2-12.onnx models/mobilenetv2-12.onnx` | 取回已有的测试模型，没有下载外部模型 |
| WIN → VM → WIN | `bash scripts/convert/convert_on_vm.sh models/mobilenetv2-12.onnx --no-quant` | VM 用环境内 Python 执行 scripts/convert/onnx2rknn.py，导出 FP16 并回传；未做精度评测 |
| WIN → BOARD | `bash scripts/sync/deploy_to_board.sh` | 仅部署 hello_env、两份板端脚本和 FP16 RKNN |
| BOARD | `cd /userdata/ai-infra && sh scripts/run_smoke.sh && sha256sum bin/hello_env models/mobilenetv2-12_fp16.rknn` | ARM64，编译器 11.4.0，2000 万次 CPU 循环 173.7 ms，smoke test OK |
| WIN (PowerShell) | `Get-FileHash -Algorithm SHA256 -Path build/out/bin/hello_env,models/mobilenetv2-12.onnx,models/mobilenetv2-12_fp16.rknn \| Format-List Path,Hash` | 两份部署产物均与板端一致 |
| VM | `cd "/home/tronlong/Desktop/AI Infra" && sha256sum build/out/bin/hello_env models/mobilenetv2-12* && wc -c models/mobilenetv2-12*` | 三端程序 SHA-256 为 `317560cfc49b949b220d710c2267d6ca88008ad5b51ecc98d08f7845575e6928`，模型哈希及字节数见[模型台账](../models/README.md) |

后续命令可由 `scripts/record.sh` 自动追加（用 WIN 的 UTC 时钟）。每个实验补记目的、关键输出及源码版本；涉及认证时只写非敏感命令，不保留秘密或密钥内容。

### 2026-12-06T01:08:22Z | exp-20261206-env-contract | VM

```sh
pwd && uname -m
```

Exit: `0`

### 2026-12-06T01:08:26Z | exp-20261206-env-contract | BOARD

```sh
pwd && cat /sys/kernel/debug/rknpu/version
```

Exit: `0`

### 2026-12-06T01:08:32Z | exp-20261206-env-contract | WIN

```sh
bash scripts/sync/fetch_results.sh
```

Exit: `0`

### 2026-12-06T01:08:51Z | exp-20261206-env-contract | VM

```sh
exit 7
```

Exit: `7`

这是故意触发的失败，用于验证记录器保留远端非零退出码，不是部署故障。前三条记录分别验证了 VM/BOARD 的起始目录、NPU 驱动版本及 WIN 取回板端结果的入口。
