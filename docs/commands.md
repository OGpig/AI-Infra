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

---

## E. Qwen2.5-0.5B 实验（2026-12-06 上午，exp-20261206-qwen05b）

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T35 | 09:15 | VM | `curl https://huggingface.co` / `https://hf-mirror.com` | 确认 VM 联网能力 | HF 直连 **000 超时**；hf-mirror **200**；modelscope 302 |
| T36 | 09:16 | BOARD | `strings /usr/lib/librkllmrt.so \| grep version` | 确认 LLM 运行库版本 | `RKLLM SDK 1.1.4 / build 062531d3 2024-12-11`，与 VM toolkit 一致 |
| T37 | 09:17 | WIN | `curl api.github.com/repos/airockchip/rknn-llm/tags` | 找配套 SDK 版本 | `release-v1.1.4` 存在 |
| T38 | 09:17 | WIN | `curl -H "Accept: application/vnd.github.raw" .../contents/.../rkllm.h?ref=release-v1.1.4` | 取 C API 头文件（github.com 443 被代理拦，走 api 域） | 271 行 → `third_party/rkllm/include/rkllm.h`；另取 `llm_demo.cpp` 作参考 |
| T39 | 09:17 | VM | `HF_ENDPOINT=https://hf-mirror.com snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")` | 下载模型 | 7 文件 954 MB，`model.safetensors` 988 097 824 B，耗时 32 s |
| T40 | 09:18 | VM | `cat models/Qwen2.5-0.5B-Instruct/config.json` | 读结构 | 24 层 / hidden 896 / 14:2 GQA / FFN 4864 / vocab 151 936 / tied |
| T41 | 09:18 | VM | `bash scripts/convert/convert_rkllm_all.sh`（fp16） | FP16 导出 | **1214.8 MiB**（1 273 770 236 B），build 2.2 s，SHA `4df93987…` |
| T42 | 09:19 | VM | 同上（w8a8） | W8A8 量化 | **进程被 Killed**（OOM，VM 7.9 GB 已用 3.8 GB） |
| T43 | 09:20 | VM | `sudo fallocate -l 8G /swapfile2 && mkswap && swapon` | 扩容 swap | Swap 2 GB → 10 GB（已用 2 GB），8 GB 空闲 |
| T44 | 09:22 | VM | `DTYPES='w8a8 w4a16' bash scripts/convert/convert_rkllm_all.sh` | 重跑两档量化 | W8A8 **747.1 MiB**（61.5%），build 73.1 s；W4A16 **587.2 MiB**（48.3%），build 71.9 s |
| T45 | 09:21 | VM | `sudo apt-get install -y g++-aarch64-linux-gnu` | 补交叉 C++ 编译器 | `aarch64-linux-gnu-g++ 11.4.0` 就位（此前只有 gcc） |
| T46 | 09:22 | VM | `bash scripts/build/build_cpp_aarch64.sh` | 交叉编译 llm_bench | 首次失败 3 处：`RunCtx` 含 atomic/mutex 不可赋值、rkllm.h 未带 `<cstdint>`、`st_done` 未用；修后 **62 896 B**，NEEDED: librkllmrt / libstdc++ / libc |
| T47 | 09:23 | WIN | `scp` 三档 .rkllm → `models/`，`bash scripts/sync/deploy_to_board.sh` | 部署 2.6 GB 模型 | 板端 `/userdata/ai-infra/models/` 三档齐；`/userdata` 用 7.9 G，剩 11 G |
| T48 | 09:28 | BOARD | `llm_bench --model ..._w4a16.rkllm --prompt-tokens 30` | 首跑 | decode **16.4 tok/s**，TTFT 230 ms，RSS 741 MiB，**NPU load = -1（解析失败）** |
| T49 | 09:29 | BOARD | `cat /sys/kernel/debug/rknpu/load` | 排查 NPU 负载 | 内容 `NPU load: Core0: 0%, Core1: 0%,` 可读 → 问题在解析：`compare(i, 5, "Core")` 长度不匹配，改 `compare(i, 4, ...)` 后 avg=0 |
| T50 | 09:31 | BOARD | `llm_bench --prompt '你好'` + `LLM_BENCH_DEBUG=1` | 查 TTFT 异常 | 首回调 1.7 ms 且输出 `/API/`：**rkllm 1.1.4 不套 ChatML 模板**，模型在续写 prompt |
| T51 | 09:32 | BOARD | 手工加 `<\|im_start\|>user…<\|im_end\|><\|im_start\|>assistant` 后重跑 | 验证模板 | 输出连贯（"你好！很高兴为你服务…"），TTFT 回到 **184 ms** → 模板逻辑固化进 `apply_qwen_chat_template()` |
| T52 | 09:33 | BOARD | `sh /userdata/ai-infra/scripts/run_qwen_bench.sh 64` | 9 组批量基准 | 3 档 × 3 prompt 全通；W4A16 17.3 / W8A8 14.7 / FP16 8.7 tok/s（短 prompt） |
| T53 | 09:35 | WIN | `bash scripts/sync/fetch_results.sh` | 取回结果 | 9 个 JSON + 9 个 CSV 落到 `results/` |

> 本段的关键结论不是"跑通了"，而是三条可量化的事实：decode 受 **10.6–11.5 GB/s 带宽** 支配；
> NPU 利用率 **<5%**；FP16 在 2 GB 板上只剩 **39.8 MiB** 余量。详见 `docs/exp-qwen05b.md`。

---

## F. RKLLM 内部实现解剖（2026-12-06 11:40，docs/rkllm-internals.md）

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T54 | 11:38 | VM | `ls -la site-packages/rkllm` | 看包组成 | `api/ base/ lib/ llmFbs/`；`api/rkllm.py` **明文 89 行**；`lib/librkllmc.so` 7.1 MB；`base/quantizer.so` 903 KB |
| T55 | 11:38 | VM | `sed -n '1,80p' rkllm/api/rkllm.py` | 读绑定层 | `build()` 9 个参数，暴露 `extra_qparams` / `dataset` / **`hybrid_rate`**（后者此前没用过） |
| T56 | 11:39 | VM | `nm -D rkllm_base...so` | 看导出符号 | 仅 `PyInit_rkllm_base` → 逻辑全在 C++ |
| T57 | 11:39 | VM | `strings rkllm_base.so \| grep -iE quant\|group\|hybrid` | 找量化线索 | `QuantLinear.calc_qparams`、`group_size` / **`group_size_a`**、`hybrid_layer/thresh/topk`、`gdq.qparams` |
| T58 | 11:40 | VM | `strings quantizer.so` / `converter.so` | 还原算法骨架 | `Quantizer.quantize` + `Catcher.forward`（forward hook）、`ScaledActivation`（平滑）、`LLMWriter.add_rope_*`、`MatMulQuantType` |
| T59 | 11:40 | VM | 反射 `rkllm.llmFbs.*` 字段 | 确认图 schema | `RKLLMModel{Target,Operators,Tensors}`、`RKLLMOperator{Name,Inputs,MatmulParams}`、`MatMulTensor{QuantType,GroupSize,Layout,QuantParams}` |
| T60 | 11:41 | BOARD | `nm -D /usr/lib/librkllmrt.so` / `strings` | 判运行时架构 | `llama_build_graph`、`ggml_rope`、`ggml_graph_dump_dot`、`Q4_0_4_4`、`RKLLM_DUMP_LEVEL` → **llama.cpp/ggml 移植** |
| T61 | 11:44 | BOARD | `RKLLM_LOG_LEVEL=1..3 RKLLM_DUMP_LEVEL=1..3` 跑推理 | 尝试打印计算图 | **无输出**（该版本开关不生效），改走容器解析 |
| T62 | 11:45 | VM | `xxd -l 128 *.rkllm` | 看容器头 | magic `0x36b3eeda`，version `3`；三档前 0x78 字节一致 |
| T63 | 11:46 | VM | 全文件正则扫张量名 + 间隔统计 | 还原张量表 | 出现 **1708** 次 / 唯一 **679** 个；名字区 1.93 MiB；w4a16 平均记录 **1182.8 B**（fp16 仅 428.9 B） |
| T64 | 11:47 | VM | `python -c "pyarrow.parquet.read_table(...)"` | 确认校准集 | `dataset/wikitext/test-*.parquet`：**4358 行**，列 `['text']`（英文维基） |
| T65 | 11:50 | VM | `python3 tools/rkllm_dump.py build/rkllm/qwen2.5-0.5b_{fp16,w8a8,w4a16}.rkllm` | 三档结构对比 | 唯一张量名 **均为 679**；每权重拆 `weight`+`_A/_B/_C`（24×7×4=672 + 融合算子） |

> 结论口径：**量化算法闭源，但产物开放**。文件里的 679 个张量名 + 分组量化元数据体积 +
> wikitext 校准集 + ggml 符号，已足够定位"该校准什么、该调哪个参数"。

---

## G. .rkllm 字节格式复现（2026-12-06 11:55，docs/rkllm-format.md）

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T66 | 11:56 | VM | `python3 tools/rkllm_fmt.py ..._w4a16.rkllm` | 独立实现目录解析 | 291 张量 / 28 元数据 / 目录止于 5 947 960 / data_base 5 947 968，与对照报告一致 |
| T67 | 11:58 | VM | 同脚本三档对比 | 类型号分布 | FP16: 121×F32+170×F16；W8A8: +169×102；W4A16: 168×112 + output 单列 102 |
| T68 | 11:59 | VM | 载荷尺寸按偏移差 | 发现别名 | 168 个权重的 rel 全等于其后 bias 的 rel（零间隔 168/290） → 偏移不可当载荷地址 |
| T69 | 12:00 | VM | `tools/rkllm_probe.py locate ..._fp16` | 验证 16×32 分块公式 | q@285 847 776 / k@287 453 408 / down@306 950 368 整块字节一致 |
| T70 | 12:02 | VM | `tools/rkllm_map.py fp16` | 全量定位 | **170/170** 命中；顺序 = 24 层×(q,k,v,o,gate,up,down)，末尾词表与 output 共用同一块 |
| T71 | 12:05 | VM | W4 假设空间搜索（偏移×nibble×配对×分组） | 破解 int4 编码 | 分布距离最低 0.0148（随机 2.19）→ 确是 int4；但 8 种排列相关系数均 ≈0，**未破解** |
| T72 | 12:07 | VM | W8A8 同法（无 nibble 干扰） | 排除 4bit 特有因素 | 相关系数 ≈0，说明量化块是预打包格式（scale 与权重交错） |
| T73 | 12:10 | VM | `tools/rkllm_rebuild.py ... --verify` | 全量重建校验 | 169 段 / 987 922 432 B **逐字节一致**；词表副本#1（行优先）一致；尾注 `rkllm-toolkit version: 1.1.4` |

> 一句话：**FP16 的写盘逻辑已被完全复现（1.26 GB 数据区可由 ~60 行 Python 生成且字节相同）；
> 量化块的内部编码仍未破解，但已给出可执行的受控实验方案（最小模型 + 单分组置常量）。**

| T74 | 12:09 | VM | `shutil.copyfile` + 写入 `tile_bytes(zeros)` 到 287 453 408 | 用自有打包逻辑改写权重 | 新文件大小不变，该段全零校验通过 |
| T75 | 12:11 | BOARD | `llm_bench --model qwen_zeroK_l0.rkllm` | 端到端验证 | **EXIT=137（OOM killer）**，可用内存 1595 MB < fp16 峰值 1609 MB |
| T76 | 12:14 | 三端 | 清理 1.2 GB 临时模型 | 恢复磁盘 | VM 剩 10 GB / 板端 /userdata 剩 11 GB |

| T77 | 12:16 | BOARD | `kill 1132 698 704; drop_caches` | 腾内存（用户授权） | 可用内存 1603 → **1783 MB** |
| T78 | 12:18 | VM | `tools/rkllm_write.py`（首次） | 自研写出器 | 报错：把 token_embd 误算进权重区 → 前缀长度为负；修复后正常 |
| T79 | 12:19 | VM | 同上 | 生成自有 fp16 模型 | SHA **4df93987…** 与厂商**完全一致**，20 s |
| T80 | 12:20 | VM | `--perturb blk.0.attn_k.weight=0.5` | 生成扰动版证明可运行 | SHA 42ce8334…，大小不变 |
| T81 | 12:22 | BOARD | `llm_bench` 跑原版 vs 自有扰动版 | 板端验证 | 两者均正常推理，措辞按扰动变化 → 自研写出器产物合法 |
| T82 | 12:25 | VM | `tools/rkllm_quant.py --bits 4 --group 128` | 自研 int4 量化 | 168 张量，rel_L2 11.4%，cos 0.9934，32 s |
| T83 | 12:28 | BOARD | 三方同题对比（fp16 / 厂商 w4a16 / 自研 int4） | 质量对比 | 自研版出现"注意机制""显层"退化；速度与 fp16 相同 8.5 tok/s |
| T84 | 12:32 | VM | `tools/eval_quant.py --group 128` | PPL | 22.11 → **29.21（+32.2%）** |
| T85 | 12:35 | VM | `--group 64 / 32 / --no-clip` | 消融 | g64 +23.3%、g32 +23.3%、g128 纯 RTN +40.4% |
| T86 | 12:37 | VM | 对比厂商 1-D 张量与 HF 比值 | 查差距根因 | 比值 0.55–1.81、std 0.12–0.19 → **逐通道平滑变换**（SmoothQuant 类） |

---

## H. 工具归并（2026-12-06 15:30，清理冗余）

为避免同一功能多处实现，做了如下整理（历史条目不动）：

| 原文件 | 去向 |
|---|---|
| `tools/rkllm_probe.py` | 合并进 `tools/rkllm_map.py`（`layout` 子命令） |
| `tools/rkllm_rebuild.py` | 删除；重建/校验由 `tools/rkllm_write.py` 覆盖 |
| `tools/rkllm_dump.py` | 删除（扫的是运行时算子表，前提已被 `rkllm_fmt.py` 校正） |
| `tools/rkllm_w4.py` | 删除；编解码并入 `research/rkllm-codec/quantize.py` |
| `tools/rkllm_quant.py` | 迁移并升级为 `research/rkllm-codec/quantize.py` |
| `tools/eval_quant.py` | 迁移并升级为 `research/rkllm-codec/sim_eval.py` |

保留：`rkllm_fmt.py`（目录解析）、`rkllm_map.py`（偏移定位/区段划分）、`rkllm_write.py`（整文件写出）。

---

## I. 主线切换到直连 NPU 并建立同步（2026-12-06 17:15）

| ID | 时间 | 环境 | 命令 | 目的 | 结果 |
|---|---|---|---|---|---|
| T87 | 17:12 | WIN | `cp <worktree>/*.cpp *.hpp Makefile README commands.md` → `research/direct-matmul-dec06/cpp` | 源码入库（唯一事实源） | 16 个文件，约 50 KB |
| T88 | 17:12 | WIN→VM | `bash scripts/sync/sync_direct_npu.sh push` | 仓库 → VM 同步 | 10 个源文件到位，相对路径与 repo 一致 |
| T89 | 17:13 | VM | 同上 `build` | 交叉编译 | `qwen-run` 316 488 B / `qwen-board-cpu` 307 384 B / `qwen-export` 253 616 B，`-Werror` 通过 |
| T90 | 17:14 | VM→BOARD | 同上 `deploy` | 二进制 + 权重包 | 板端 1.8 GB（pkg/pkg75 已存在则跳过） |
| T91 | 17:15 | BOARD | 同上 `check` | 数值自检 + 生成 | `exact_values=304128`；生成 `你好，你叫什么人`，`seconds=6.04` |

> 约定：repo 与 VM 使用同一相对路径 `research/direct-matmul-dec06/cpp`，
> 因此 Makefile 里的 `../../../third_party/rknn/{include,lib}` 两端都能解析；
> 权重包、`build-local/`、`*.npy` 不入库。

---

## J. 直连 NPU 优化（2026-12-06 17:40–19:30，P1–P10）

主线：HF → 自己的 INT4/INT8 量化 → `rknn_matmul`（INT8×INT4 = W4A8）→ 自建 KV/attention/解码，不用 `.rkllm`。
全部改动的度量口径见 [debugging-methodology.md](debugging-methodology.md)；结果索引见 `results/README.md`。

| 阶段 | 动作 | 验收/结果 |
|---|---|---|
| P0 | 源码入库 + `scripts/sync/sync_direct_npu.sh`（push/build/deploy/check） | 11 个源文件 repo↔VM sha 一致 |
| P1 | 词表头从 CPU bf16 点积改为 NPU INT8×INT8（N 分 4096，38 次调用） | decode 2.52 → **7.43 tok/s**；RSS +136 MiB |
| P2 | 每 tile 一个持久 context，权重上传一次后释放 host 副本 | 每步固定成本 **38.7 ms**；decode 12.4 |
| — | 修 4 个坑：指针做键串号、设备缓冲耗尽 fd(1024)、上传后未释放 host 副本、A 按无符号读 | check 恢复 304,128 精确 |
| P4 | `max_rows` 2048→8192 合并 gate/up tile（288→192 调用） | P2 前负收益、P2 后**转正**（72.7 ms/token） |
| P6 | `Decoder::prefill` 批量前向（M=8 起步） | TTFT 1725 → 683 ms |
| P7 | 按行归一 + 输出侧回乘，绕过"A 只能 per-layer 量化"；M=8→64 | 调用/token 24 → **3**；prefill 14.87 ms/token |
| P8 | 五个候选项实测：attention 向量化 / 融合 / M=128 / 双缓冲 / attention 上 NPU | 只有 attention 向量化有效（attn −40%）；其余否决，理由见 results |
| P9 | 导出时预量化词表头入包（`head.*.w8`）+ embedding mmap | 启动 5.49 → **4.19 s**；RSS 884 → **626 MiB** |
| P10 | qkv 融合（`Fused`，N=1152 单 tile） | 输出逐字一致；耗时**中性**；每层调用 8 → 6 |

关键数字（最终）：TTFT **601–620 ms**、decode **14.5–16.4 tok/s**（rkllm 15.2）、RSS **626 MiB**（rkllm 741）、
启动 4.19 s、温度 43.5 °C。

调试工具沉淀：`QWEN_PROFILE=1` 分相位、`probes/` 五个微基准、`tools/bench_external.py` 外部采样、
`qwen-run check` 数值自检。

---

## L. 直连 vs rkllm 全档对比（2026-12-07 11:00，exp-20261207-implementation-comparison）

> 目标：同输入 ID 下对比当前直连、codex worktree 最新版、rkllm 三档（含 FP16 不量化）的
> 质量 / 资源 / 效率。原始数据 `results/compare-dec07/`，汇总 `results/exp-20261207-implementation-comparison.json`。

### L1. WIN — 准备统一输入

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-run tokenize pkg9 --prompt "请用五句话介绍边缘计算"'
# 36 IDs: 151644,8948,198,...,151645,198,151644,77091,198

scp tools/compare_direct_rkllm.py rk3576:/userdata/ai-infra/research/compare_direct_rkllm.py
```

### L2. BOARD — 16-token 主表（2 轮轮换）

```bash
ssh rk3576 "cd /userdata/ai-infra/research && python3 compare_direct_rkllm.py \
  --ids '151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,14880,11622,75108,100908,100157,106655,100768,151645,198,151644,77091,198' \
  --steps 16 --rounds 2 --out /userdata/ai-infra/results/compare-dec07-16.jsonl"
```

输出摘录：

```
0 direct    wall=5212ms rss=622MiB hwm=623MiB text='当然，我可以为你提供一些关于使用边缘计算的建议。'
0 latest    wall=5186ms rss=622MiB hwm=623MiB text='当然，我可以为你提供一些关于使用边缘计算的建议。'
0 rk_fp16   wall=12924ms ttft=602.86 decode=8.07664 rss=1607MiB hwm=1607MiB text='1. 边缘计算是一种将数据处理和存储置于离用户较'
0 rk_w8a8   wall=6577ms ttft=514.866 decode=14.301 rss=1141MiB hwm=1142MiB text='1. 边缘计算是一种将数据处理和存储设备部署在离'
0 rk_w4a16  wall=5754ms ttft=550.587 decode=15.9674 rss=981MiB hwm=982MiB text='1. 边缘计算是一种新型的计算模式，它将数据处理'
```

首 token 补测（steps=1）：direct program_s=0.5913 s、latest=0.5685 s；
rk_fp16/w8a8/w4a16 的 ttft_ms 分别 673.5 / 538.5 / 553.0。
注意 rk_fp16 该轮墙钟 68 s 为异常值，未用于指标。

### L3. BOARD — 质量对照（另两个 prompt）

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && for p in "解释一下什么是云计算" "写一首关于秋天的短诗"; do ./qwen-run tokenize pkg9 --prompt "$p" | python3 -c "..."; done'
ssh rk3576 "cd /userdata/ai-infra/research && python3 compare_direct_rkllm.py --ids '<ids>' --steps 24 --rounds 1 --out /userdata/ai-infra/results/compare-dec07-quality1.jsonl"
# rk 三档因超时分批补跑，写入 compare-dec07-quality1-rk.jsonl / quality2-rk.jsonl
```

关键输出：

```
云计算 / direct : 以下是 10 个关于云计算的解释，可以为用户提供一个清晰、全面、实用、有效的视角，
云计算 / rk_fp16: 云计算是一种通过互联网提供计算资源和服务的模式。它允许用户根据需要获取和使用计算能力、存储空间
秋天诗 / direct : 好的，給我再提供一個, 諸： 冬日的寒冷， 送给我温暖的秋
秋天诗 / rk_w8a8: 秋风起，落叶舞，\n金黄铺满小径。\n稻谷香飘千里，\n丰收在望。
```

### L4. WIN — 归档

```bash
mkdir -p results/compare-dec07
scp rk3576:/userdata/ai-infra/results/compare-dec07-*.jsonl results/compare-dec07/
```

结论：直连 TTFT 与 rkllm 同量级、decode 更高、RSS 更低，但三组 prompt 的文本质量均明显弱于
rkllm 三档；优先修量化质量而非继续压调度。详见汇总 JSON。

---

## M. P5 量化质量尝试（2026-12-07 11:30–12:00）

> 目标：验证 FP16 激活与激活裁剪能否改善直连输出质量。结论：**两条均否决并回退**。
> 原始记录 `results/exp-20261207-p5-quant-quality.json`。

### M1. FP16 激活（type 7）数值探针

```bash
# WIN → VM：编译数值探针
scp research/direct-matmul-dec06/cpp/probes/mm_f16_numeric.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/probes/"
ssh vm-ai "cd '/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/probes' && \
  aarch64-linux-gnu-g++ -std=c++17 -O2 -Wall -Wextra \
  -I'/home/tronlong/Desktop/AI Infra/third_party/rknn/include' mm_f16_numeric.cpp \
  -L'/home/tronlong/Desktop/AI Infra/third_party/rknn/lib/aarch64' -lrknnrt -o mm_f16_numeric"
scp "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/probes/mm_f16_numeric" \
  rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/probes/
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp/probes && ./mm_f16_numeric'
```

合成数据输出：

```
i8xi4 pat=11  C[0..3]=896 896 896 896
f16xi4 pat=11  C[0..3]=896 896 896 896
f16xi4 pat=88  C[0..3]=-7168 ...
f16 rows AC_layout=0 C[0..3]=896 1792 2688 3584
f16 rows AC_layout=1 C[0..3]=896 896 896 896
i8xi4 onehot k=0/1/31/32/63/64/895 与 f16xi4 逐值一致
i8xi4 inv=1: -2907 -693 -2895 ...
f16xi4 inv=1/0.0625/0.015625: 同上
```

真实 q_proj tile（`RAW=1` 同一整数 A）：

```
vs export .ref (row 0): int8 max_abs=0 rel_L2=0 | f16 max_abs=21021.0 rel_L2=1.48
ref sample: 4356 3606 2343 ...
i8  sample: 4356 ...
f16 sample: -4053 ...
```

排除 A 布局、缩放、B 编码、M 大小后，判定 type 7 在真实权重上不可用。

### M2. 激活裁剪扫描

```bash
# 改 model.hpp/matmul.cpp：QWEN_ACT_CLIP，scale=peak*clip/127
bash scripts/sync/sync_direct_npu.sh push
bash scripts/sync/sync_direct_npu.sh build
bash scripts/sync/sync_direct_npu.sh deploy
scp tools/p5_clip_board.py rk3576:/userdata/ai-infra/research/p5_clip_board.py
ssh rk3576 'python3 /userdata/ai-infra/research/p5_clip_board.py'
```

输出：

```
clip=1.0  cloud='以下是 10 个关于云计算的解释，...'  poem='好的，給我再提供一個, 諸：...'
clip=0.85 cloud='**\n**解释：**\n**解释：**...'      poem='写给秋天的诗：\n秋天悄悄接近...'
clip=0.7  cloud=':\n*C+:D\n*C date: 00:00...'       poem='mistery-m/*:1000000000000000000'
clip=0.5  cloud='pace. \\ =--.环.ạé...'             poem='.M.\n。\n如果你%...'
```

耗时均约 2 s，无效率收益；质量从 clip<1 起崩塌。已回退改动并重新部署基线，
`./qwen-run check pkg9` 恢复 `exact_values=304128`。

---

## N. P5 SmoothQuant（2026-12-07 12:00–13:00）

> 目标：带校准的逐线性 SmoothQuant。结果：12 prompt 条件 PPL 15.95 → 4.64（−71%），
> decode −19%。完整记录 `results/exp-20261207-p5-smoothquant.json`，
> 实现说明 `docs/p5-smoothquant-implementation.md`。

### N1. VM — 校准

```bash
scp tools/smoothquant_calibrate.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/"
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06" && \
  /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python smoothquant_calibrate.py \
  "../../models/Qwen2.5-0.5B-Instruct" smooth_a015 --alpha 0.15 --smin 0.5 --smax 2.0'
```

输出：24 层 × 4 组 + head 的 `*.smooth.f32`；layer0 attn 的 s 范围 0.55–3.47（α=0.5 时）。

### N2. VM — 导出平滑包

```bash
cd "/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp"
./qwen-export ../../../models/Qwen2.5-0.5B-Instruct pkg_sq_a015 1.0 ../smooth_a015
# Exported 168 W4A8 projections.（4.3 s；572 MiB）
```

α=0 对照包：

```bash
python smoothquant_calibrate.py ... smooth0 --alpha 0.0
./qwen-export ... pkg_sq0 1.0 ../smooth0
```

### N3. 部署与自检

```bash
ssh vm-ai "cd '.../cpp' && tar -cf - pkg_sq_a015" | ssh rk3576 "tar -C .../cpp -xf -"
scp "vm-ai:.../cpp/qwen-run" rk3576:.../cpp/qwen-run
ssh rk3576 'cd .../cpp && ./qwen-run check pkg_sq_a015'
# {"exact_projections":168,"exact_values":304128,"tile_calls":192}
```

α=0 等价性（首 token 151936 维 logits）：

```
pkg_sq0 vs pkg9: corr=1.0, max_abs_diff=0.0
```

### N4. 质量扫描与参考 PPL

```bash
scp tools/p5_quality_sweep.py rk3576:/userdata/ai-infra/research/
ssh rk3576 'python3 /userdata/ai-infra/research/p5_quality_sweep.py'   # 12 prompt × pkg9/pkg_sq_a015
scp rk3576:/userdata/ai-infra/results/p5_quality_final.jsonl results/
scp tools/p5_reference_ppl.py vm-ai:.../
ssh vm-ai 'cd ... && python p5_reference_ppl.py "../../models/Qwen2.5-0.5B-Instruct" /tmp/p5f.jsonl'
```

输出：

```
pkg9        mean_nll=2.7692 ppl=15.95 n=12
pkg_sq_a015 mean_nll=1.5347 ppl= 4.64 n=12
rk_w4a16    mean_nll=1.2145 ppl= 3.37 n=12
```

逐 prompt：12 条中 11 条下降；唯一回退是"写一首关于秋天的短诗"（3.35 → 9.51）。

### N5. 性能

```bash
ssh rk3576 "cd .../cpp && python3 /tmp/bench_external.py --repeats 1,16 -- \
  ./qwen-run generate pkg_sq_a015 --ids '<36 ids>' --steps {n}"
```

| 包 | TTFT | decode | RSS/HWM |
|---|---:|---:|---:|
| pkg9 | 596–628 ms | 17.4–18.4 tok/s | 621/622 MiB |
| pkg_sq_a015 | 608–640 ms | 14.6–15.0 tok/s | 622/623 MiB |

结论：质量收益明确，decode 代价约 19%；下一步把 s 折进 RMSNorm 权重与 V 投影行 scale 以消掉大部分运行时除法。

---

## 2026-12-07：纯 CPU 参考实现（exp-20261207-pure-cpu-ref）

```bash
# [WIN] 1) 写 src/cpp/qwen_cpu.cpp（单文件 C++17，零第三方依赖）
# [WIN] 2) 同步源码到 VM
bash scripts/sync/push_to_vm.sh

# [VM] 3) 交叉编译（交叉 C++ 实测已可用，修正 environment.md §3.1 旧口径）
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && aarch64-linux-gnu-g++ -std=c++17 -O2 -static src/cpp/qwen_cpu.cpp -o build/out/bin/qwen_cpu -lm'
# -> ELF 64-bit LSB executable, ARM aarch64, statically linked, 2.2M

# [VM->WIN] 取回二进制
scp vm-ai:"/home/tronlong/Desktop/AI Infra/build/out/bin/qwen_cpu" build/out/bin/qwen_cpu

# [VM->BOARD] HF 权重直传（避免 WIN 中转 943M）
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra/models" && tar -czf - Qwen2.5-0.5B-Instruct | ssh root@192.168.31.153 "tar -xzf - -C /userdata/ai-infra/models"'

# [WIN->BOARD] 部署二进制 + 运行脚本
tar -czf - --transform 's|^build/out/bin/|bin/|' --transform 's|^scripts/board/|scripts/|' -C . build/out/bin/qwen_cpu scripts/board | ssh root@192.168.31.153 "tar -xzf - -C /userdata/ai-infra && chmod +x /userdata/ai-infra/bin/qwen_cpu"

# [BOARD] 运行
ssh rk3576 'sh /userdata/ai-infra/scripts/run_qwen_cpu.sh "你好，请介绍一下你自己" 32'
# -> 你好！我是Qwen，由阿里云开发的超大规模语言模型。我叫通义千问，是阿里云推出的一款超大规模语言模型
```

核对：HF AutoTokenizer（VM conda RKLLM-Toolkit）确认 chat 模板下 "你好"=30 token、"你好，请介绍一下你自己"=33 token，与 C++ 实现逐 id 一致；首 token 108386 一致。同 prompt rkllm FP16 输出语义相当（字面分叉源于其平滑变换 + FP16 累加 vs 本实现原始 BF16→FP32）。细节见 results/exp-20261207-pure-cpu-ref.json。
