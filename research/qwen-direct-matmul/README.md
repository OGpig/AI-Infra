# Qwen2.5-0.5B：从 HF 到 RK3576 的自定义 W4A8 推理

完整的 C++17 移植版见 [cpp/：源码阅读顺序、构建与板端验证](cpp/README.md)。下文保留原 Python 参考实现。

| 文件 | 作用 |
|---|---|
| [export.py](export.py) | 在 VM 读取 safetensors；逐输出行生成 INT4 码和 FP32 scale，拆块后写自定义包。改权重量化从 `quantize()` 开始。 |
| [native.py](native.py)、[bridge.c](bridge.c) | INT4 原生布局打包、运行时内存和同步、NPU 整数乘法。失败报错，无 CPU GEMM 回退。 |
| [run.py](run.py) | 板上分词、24 层因果解码、KV、词表输出、贪心生成。激活量化在 `Decoder.linear()`，KV 在 `cache_write/read()`。 |
| [fp16_probe.c](fp16_probe.c)、[fp16_check.py](fp16_check.py) | 独立 FP16 权重布局对照。 |
| [reference.py](reference.py) | VM 上独立 HF Qwen 实现，按板端前缀比较整词表 logits。 |
| [evidence/](evidence/)、[commands.md](commands.md) | 原始 JSON 与按环境标注的命令记录。权重、开发板动态库及大体积 logits 不入 Git。 |

**板上直接运行**（从 Windows PowerShell）：

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && PYTHONPATH=vendor OPENBLAS_NUM_THREADS=1 python3 run.py pkg --prompt 你好 --steps 6 --out demo.json'
```

`pkg75` 选择另一套截断阈值的权重；`--kv int8` 不改包，切换为按 token、按 KV 头对称量化，每组带一个 FP32 scale。较长提示请给 PowerShell / 远端 shell 正确加引号。默认使用包内 HF 聊天模板；`--raw` 不加模板。板端 tokenizer 来自离线 wheel，未安装到系统 Python。仅验证当前 checkpoint、单轮文本、batch=1 和短上下文。

## 实现边界

HF tokenizer/模板复用；无官方模型转换、无 .rkllm、无 librkllmrt。NPU 通过 librknnrt 执行 24 × 7 个线性投影，输入逐 token 动态 INT8、权重逐输出行 INT4、输出 INT32。CPU 应用缩放、bias，做 embedding、RMSNorm、RoPE、attention、残差和激活、KV 管理、共享词表头和贪心选择。prefill 逐位置而非批量，按形状复用上下文、每次换权重；此实现为研究正确性，不是吞吐优化版。INT8 KV 在 CPU 读取时还原为浮点，没有声称 NPU 直接算 INT8 attention。

包内 manifest 描述张量、块位置和 tokenizer 配置，npy 存权重和 scale。NPU 不解析包。无量化词嵌入和输出头共用一张 FP16 表，CPU 算词表 logits 时分块转 FP32。研究包含验证用 probes，磁盘占用约 442 MiB，不代表最小可分发模型大小。

## 结果（2026-12-06）

| 检查 | 实测结果 |
|---|---|
| FP16 首层 k_proj、9 个基向量 | 1,152 个输出精确等于对应权重元素。 |
| W4A8 全部 168 个投影，每个权重一条确定性稠密 INT8 输入，另加 k_proj 边界 one-hot | 两个权重版本各 304,128 个稠密整数输出与 CPU 相等（每版 297 次分块调用，含 one-hot）。 |
| native B 布局 | 当前 type 11 实测低半字节在先，块内按 N、K 排，32×32 正确；直接套用 64×32 的注释失败。仅针对本机运行库和测试形状，不作硬件通则。 |
| 同一聊天模板“你好”，30 个输入，生成至多 6 个 token | 默认权重（clip=1）输出“你好，你叫什么来”；clip=0.75 输出“你好 тоже! How can I”。每次 10,080 次真实 NPU 调用。 |
| 对独立 HF 同规则量化参考，相同前缀下 6 步 top-1 | 默认 6/6、截断 5/6；logits 不逐值相等。对 HF 原始浮点参考分别是 2/6、4/6，每版用各自的板端前缀，不能作为模型质量排名。两套独立量化器生成的全部 357,826,560 个权重码均一致。 |
| 同一默认包，KV 单独从 FP32 切换 INT8 | 35 个位置，含 scale 的数组有效负载从 860,160 B 降至 228,480 B（少 73.44%）；不计 Python 对象、临时反量化缓冲或进程 RSS。INT8 输出“你好， 你好。”并生成 EOS。 |

本报告验证可替换性，不证明精度或速度达到 RKLLM。没有广泛语料质量评估、长上下文压力测试或官方吞吐对照。整模型分数差异尚未逐层定位。更换架构需要重新适配，不能只换模型路径。

## 重建

在 VM 的 `/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06` 放置本目录源码，令 `PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python`。交叉编译器为 `/usr/bin/aarch64-linux-gnu-gcc`。从当前目录运行：

```bash
aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Werror -shared -fPIC -I../../third_party/rknn/include bridge.c -L../../third_party/rknn/lib/aarch64 -lrknnrt -o bridge.so
aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Werror -I../../third_party/rknn/include fp16_probe.c -L../../third_party/rknn/lib/aarch64 -lrknnrt -o fp16_probe
OMP_NUM_THREADS=2 "$PY" export.py ../../models/Qwen2.5-0.5B-Instruct pkg
OMP_NUM_THREADS=2 "$PY" export.py ../../models/Qwen2.5-0.5B-Instruct pkg75 --clip 0.75
```

导出器要求新目录，防止误覆盖。按 commands.md 将包、板端脚本和编译产物传至开发板，离线解压匹配 Python 3.11/aarch64 的 tokenizers 0.20.1 wheel 到 vendor。板端测试：

```bash
python3 native.py
python3 fp16_check.py pkg fp16.json
OPENBLAS_NUM_THREADS=1 python3 run.py pkg --test --out probes.json
PYTHONPATH=vendor OPENBLAS_NUM_THREADS=1 python3 run.py pkg --prompt 你好 --kv int8 --steps 6 --out kv.json
```

数值复核时将板上的输出 JSON 和同名 step*.npy 一并传回 VM，再运行 reference.py（不带 --clip 是原始模型，带 --clip 1 或 0.75 是独立实现的量化参考）。板端驱动 v0.9.8；librknnrt.so SHA-256 为 `cf6ea624489225ddc9d334b370c64083b0fd9d6a5c9166eed47d999cc85a806b`，HF safetensors SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。
