# 任务分配与工作流（Workflow）

> 读这一页的目的：**任何一次改动，都能回答三个问题——在哪个环境做？文件放哪里？怎么验证？**

---

## 1. 职责矩阵

| 环节 | 执行环境 | 谁做 | 产物 | 验证方式 |
|---|---|---|---|---|
| 需求拆解 / 方案设计 | WIN | 人 + AI | `docs/` 下的设计说明 | 自洽可执行 |
| 编码（C/C++/Python） | **WIN** | AI 编辑 `src/` | 源码 | 语法 + 交叉编译通过 |
| 版本管理 | **WIN** | Git | commit / tag | 远端可拉取 |
| 交叉编译 | **VM** | `scripts/build/build_aarch64.sh` | `build/out/bin/*` | `file` 显示 ELF aarch64 |
| 逻辑自测（快速） | **VM** | `NATIVE=1` 同脚本 | `build/out/bin-native/*` | VM 上直接跑，避免反复上板 |
| 模型转换 / 量化 | **VM** | `scripts/convert/onnx2rknn.py`（conda `RKNN-Toolkit2`） | `models/*.rknn` | 转换无 error + 精度分析 |
| 部署 | **WIN** | `scripts/sync/deploy_to_board.sh` | 板上 `/userdata/ai-infra` | 板上 `find` 可见 |
| 运行 / 指标实测 | **BOARD** | `scripts/board/*.sh` | `results/`、`logs/` | 数值落表，可复现 |
| 性能剖析 / debug | **BOARD** | 人 + AI 远程 | perf 输出 | 与基线对比 |
| 结果归档 | **WIN** | `scripts/sync/fetch_results.sh` + commit | `results/` | 与 commit 对应 |

### 一句话口径

- **WIN 不编译**（Windows 上的 gcc 产物不能上板，易产生"本地能跑、板上跑不了"的错觉）；
- **VM 不部署**（VM 不直接连板，避免两端各留一份二进制导致版本漂移）；
- **BOARD 不写代码**（板上只读部署目录，改代码必须回 WIN 再走一遍链路）。

> 这样任何时刻，**唯一的源码真相在 WIN 的 Git 仓库**，**唯一的二进制真相在 `build/out/bin`**。

---

## 2. 数据流

```
      ┌──────────── 编码 ────────────┐
      │  WIN: src/ scripts/ models/  │
      └──────────┬───────────────────┘
                 │ ① push_to_vm.sh (tar over ssh)
                 ▼
      ┌──────────── 编译/转换 ───────┐
      │  VM: build/out/bin/*.bin     │
      │      models/*.rknn           │
      └──────────┬───────────────────┘
                 │ ② build_on_vm.sh 自动取回
                 ▼
      ┌──────────── 归集 ────────────┐
      │  WIN: build/out/bin  models/ │
      └──────────┬───────────────────┘
                 │ ③ deploy_to_board.sh (scp/tar)
                 ▼
      ┌──────────── 实测 ────────────┐
      │  BOARD: /userdata/ai-infra   │
      │         results/ logs/       │
      └──────────┬───────────────────┘
                 │ ④ fetch_results.sh
                 ▼
      ┌──────────── 归档 ────────────┐
      │  WIN: results/ → commit      │
      └──────────────────────────────┘
```

---

## 3. 标准操作（SOP）

### 3.1 新增一个 C 程序

```bash
# [WIN] 1. 写 src/c/foo.c
bash scripts/build/build_on_vm.sh                  # 同步 + 交叉编译 + 取回
bash scripts/sync/deploy_to_board.sh               # 部署
bash scripts/board/remote_run.sh "/userdata/ai-infra/bin/foo"
```

### 3.2 新增一个模型（转换 → 上板）

```bash
# [WIN] 把 xxx.onnx 放到 models/ 下
bash scripts/convert/convert_on_vm.sh models/xxx.onnx --no-quant      # 先 FP16 打底
bash scripts/convert/convert_on_vm.sh models/xxx.onnx --dataset datasets/calib.txt  # INT8
bash scripts/sync/deploy_to_board.sh
# 仅当已接入对应的 bin/rknn_demo 后，才进行实际推理
bash scripts/board/remote_run.sh "sh /userdata/ai-infra/scripts/run_infer.sh /userdata/ai-infra/models/xxx_int8.rknn"
```

### 3.3 只看一眼板端状态

```bash
bash scripts/board/remote_run.sh "cat /sys/kernel/debug/rknpu/version; df -h /userdata"
```

### 3.4 每完成一次实验

1. 从 WIN 的 Git Bash 用 `bash scripts/record.sh EXP_ID WIN|VM|BOARD '命令'` 逐条执行并追加到 `docs/commands.md`（第二个参数三选一）。它在目标项目根目录运行，记录 UTC、命令、执行端和退出码；实验结论、SSH 交互中的内层命令及未经过入口的 PowerShell 操作须手工补记，失败和重试也保留。密码、Token 不进入命令行或台账；
2. `results/` 落指标文件（命名见 §4）；
3. commit（信息模板见 §5）；
4. 若指标是新的基线，更新 README 演示输出。记录对应的源码提交、板端参数、产物 SHA-256；不要用 CPU 冒烟耗时充当推理指标。

---

## 4. 命名规范

| 对象 | 规则 | 示例 |
|---|---|---|
| 实验 ID | `exp-YYYYMMDD-<slug>` | `exp-20261206-smoke` |
| 二进制 | 小写下划线，无版本号（版本交给 Git） | `rknn_demo`、`yolo_infer` |
| 模型 | `<网络>_<输入尺寸>_<精度>.rknn` | `yolov8n_640_int8.rknn` |
| 结果文件 | `<exp-id>_<metric>.json` | `exp-20261206-smoke_latency.json` |
| 分支 | `feat/`、`fix/`、`exp/`、`chore/` | `exp/rknn-yolov8n` |

---

## 5. Git 与 GitHub

- 远端：`git@github.com:OGpig/AI-Infra.git`（**SSH**，不是 HTTPS）
- 主分支：`main`
- 身份：`OGpig <3170756265@qq.com>`（已全局配置）
- commit 信息：`<type>(<scope>): <subject>`

> **网络说明**：本机对 `github.com:443` 的 HTTPS CONNECT 被代理返回 `502`，HTTPS 推送不可用。
> 已在 `~/.ssh/config` 配置 GitHub 官方 SSH 443 通道，`git` 走 SSH 即可正常 fetch/push：
>
> ```
> Host github.com
>     HostName ssh.github.com
>     Port 443
>     User git
> ```
>
> 校验：`ssh -T git@github.com` → `Hi OGpig! You've successfully authenticated...`


| type | 用途 |
|---|---|
| `feat` | 新增能力（脚本、源码、模型流程） |
| `fix` | 修 bug |
| `exp` | 一次实验：代码 + 参数 + 结果 |
| `docs` | 文档 / 台账 |
| `chore` | 环境、依赖、目录调整 |

例：

```
feat(build): 新增 aarch64 交叉编译脚本与 tar 同步链路
exp(rknn): yolov8n INT8 首轮实测 12.4 ms/img（详见 results/）
docs(env): 固化三端工具路径与版本
```

**不入库**：`build/`、`*.rknn`、`*.onnx`、`*.bin`、数据集、日志。
**必须入库**：脚本、源码、`docs/`、`results/*.json|md`、`models/README.md`。

---

## 6. 新实验 Checklist

- [ ] 分支：`exp/<name>`
- [ ] 源码进 `src/`，参数不硬编码（走命令行参数或 `configs/`）
- [ ] `build_on_vm.sh` 通过，`file` 为 aarch64
- [ ] 上板跑通，`results/<exp-id>_*.json` 落盘
- [ ] `docs/commands.md` 追加命令
- [ ] README 演示区更新（若为里程碑）
- [ ] commit + push，PR 描述写清"基线 / 结论 / 下一步"
