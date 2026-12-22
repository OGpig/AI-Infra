# RK3576 双核 NPU 上的 QKᵀ 与 PV

在 Qwen2.5-0.5B-Instruct 的 w60 混合 INT8 主干上，**建议用 `--attention npu-prefill` 加速较长提示词的首 token**。如果想观察两个阶段的矩阵乘都在 NPU 上运行，使用 `--attention npu`。默认值仍为 `cpu`，旧命令和旧的 KV 路径继续可用。以下的 CPU 和 NPU 仅指 Attention 内部两次动态矩阵乘，三组的主干投影和词表粗筛都使用 NPU。

## 在板上运行

```bash
cd /userdata/ai-infra/research/attention-npu
INT8_EVAL=1 taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct \
  --prompt '介绍一下端侧推理中的 KV Cache。' --steps 12 \
  --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all \
  --kbatch 64 --head-threads 4 --threads 4 --attention-threads 2 \
  --split-cores --reuse-workers --decode-m1 --drop-pack-pages \
  --kv-mode gqa+neon+head+paged --attention npu-prefill
```

NPU 模式要求 `--mode npu-all`。省略 KV 参数时自动选上面的分页配置，显式选择 legacy 会报错。KV 中的 head、paged、f16、i8 等决定存储方式。NPU 路径固定按 7 个查询头分组，跨块在线归一化，每个 KV 头一个提交线程。CPU 路径遵循原有计算选项。新提供的分阶段开关按实际 Prefill 结束位置切换，单行尾块也能正确归类。

## 一次 Attention 怎么算

1. [QwenCPU::step_batch](../src/cpp/model/qwen.hpp) 完成 QKV 投影、bias、RoPE。以 64 个输入为例，Q 为 `[64,14,64]`，K 和 V 各为 `[64,2,64]`。CPU 把已旋转的 K 和原 V 写到当前请求的分页缓存。
2. [Engine::attend](../src/cpp/npu/attention.hpp) 令 KV 头 0 绑定 NPU 核 0，消化查询头 0 至 6。KV 头 1 绑定核 1，消化查询头 7 至 13。令本次处理的行数为 m，单核的 Q 变成 `[7m,64]`。同一份 K 和 V 供七个查询头使用。多请求合批时每行各取自己的页表和位置，逐个调用，未将不同请求拼成一个公共前缀。
3. 每个历史块最多覆盖 4096 个位置，宽度 W 向上取 64、128、256 直至 4096。CPU 读取历史 K、V，转成 RK3576 的原生 FP16 B 布局 `[N/16,K/32,16,32]`。K 每条向量拆成两个 32 维小块，V 由 NEON 一次转置四个时间位置。NPU 计算 `[7m,64] × [64,W] → [7m,W]`，输入 FP16，输出 FP32。24 层投影仍使用原 INT8 包。
4. CPU 只对行 r 可以看到的 `0..pos+r` 计算最大值和指数，未来位置和补齐位置写零。分数除以 √64 后减去行最大值，指数以 FP16 写入下一次矩阵乘的 A，分母用 FP32 累加。向量化版每次算四项，将指数自变量分解成 k·ln2 和小余量，用七次多项式逼近余量的指数，尾项走标准库。
5. NPU 计算 `[7m,W] × [W,64] → [7m,64]`。这里先乘未归一化的指数权重，CPU 最后再除以分母。跨块时如最大值从 a 上升到 b，旧分子和旧分母都乘 exp(a−b)，再加上新块的贡献。这样只需保留一块分数。两个核的结果按请求行和查询头顺序写回 `[m,896]`，继续输出投影、残差和 FFN。

举例，103 个输入拆成 64 和 39。每核首块的 Q 为 `[448,64]`，第二块为 `[273,64]`。第二块 W 为 128，第一行能看 65 个位置，最后一行能看 103 个位置。生成 12 个 ID 时第一项由 Prefill 的最后一行产生，后面有 11 次单行前向。两个阶段都用 NPU 时，QKᵀ 和 PV 分别成功执行 `24 × 2 × (2 + 11) = 624` 次。仅 Prefill 使用 NPU 时分别为 96 次。计数在驱动执行并同步完成后增加，失败直接报错。预热不计入这些次数。

## 完整模型实测

每种配置均在 RK3576 上从新进程启动，绑 CPU 4–7，预热一次并确认词表页锁定。使用同一份分页 FP32 KV、W8 权重包、Top‑256 精排和贪心解码。103 为已有测试提示，999 通过重复其中 64 个 token 的片段 14 次构造。各项取 3 次的中位数。TTFT 从 ready 到首个 ID，包含新矩阵形状的首次创建，排除加载与预热。TPOT 取首末 ID 时间差除以 11。Attention 列均为墙钟，单位均为毫秒。

| 输入 | QKᵀ、PV 所在设备 | TTFT | TPOT | Prefill Attention | Decode Attention / 步 |
|---:|---|---:|---:|---:|---:|
| 103 | CPU | 833.85 | 65.96 | 81.67 | 3.22 |
| 103 | 全程 NPU | 811.61 | 69.03 | 58.76 | 8.36 |
| 103 | Prefill NPU，Decode CPU | 810.63 | 64.97 | 58.39 | 3.24 |
| 999 | CPU | 11894.80 | 79.15 | 5475.99 | 16.64 |
| 999 | 全程 NPU | 8498.15 | 84.08 | 1826.07 | 23.59 |
| 999 | Prefill NPU，Decode CPU | 8515.34 | 80.82 | 1829.08 | 16.49 |

999 输入的分阶段版本，首 token 缩短 28.4%，Prefill 内部 Attention 约加速 3 倍。TPOT 比 CPU 基线高 1.67 ms。103 输入时 TTFT 仅缩短 2.8%。这些结果只覆盖两个固定提示，不能从几毫秒差异推断普遍优势。所有 30 次请求各自的 12 个生成 ID 都等于同长度的首轮 CPU 结果。

### 如何找到第二个瓶颈

第一版 [5c4ab62](https://github.com/OGpig/AI-Infra/commit/5c4ab62) 用标准库逐个算 exp。在 999 输入、仅 Prefill 下放的实验中，Attention 耗时 3010.04 ms，两个工作线程的 Softmax 等相关操作累计 3816.01 ms。换成 NEON 并调整形状缓存为最多 6 项的 LRU 后，分别为 1829.08 ms 和 1686.45 ms。本组预热用到单行形状，正式 Prefill 用到 6 种形状，尾块加入缓存时可淘汰预热形状。两次实验分批运行，未逐条交错执行新旧二进制。

- `KV_STATS` 用前向调用外围的差值统计墙钟。历史字段名 `cpu_attn_ms` 沿用，NPU 路径也覆盖在这一计时区间内。
- `ATTN_NPU` 的 pack、run、softmax 分别包括 Q/K/V 打包、同步与执行、掩码与指数及输出归一化。这三个数都累加两个线程的时间，不能相加当墙钟，也不能换算成 NPU 忙碌率。
- 999 输入的 CPU 基线与分阶段版本，每次 Prefill 至首 ID 消耗的进程 CPU 时间分别约 24.27 秒与 12.97 秒。峰值 RSS 分别为 1127352 和 1127004 KiB。RSS 含加载峰值，无法单独反映驱动分配的全部设备缓冲区。

## 为什么 Decode 没有加速

用 [attention_long.cpp](../tools/int8_eval/attention_long.cpp) 对同一份确定性随机 Q、K、V 做配对测试。每个形状先跑一次，再交替顺序测三轮。m=1 计 24 层的 Attention 总时间，CPU 用 2 个线程。m=64 计最后一个 64 行块在 1 层中的时间，CPU 用 4 个线程。NPU 两种形状都用两核。以下全部为毫秒，**不含整个前缀的 Prefill、投影、词表头和生成流程**，只能在同一个 m 内横向比较。

| 含当前块的位置数 | m=1 CPU | m=1 NPU | m=64 CPU | m=64 NPU |
|---:|---:|---:|---:|---:|
| 128 | 1.82 | 6.02 | 2.31 | 1.31 |
| 1024 | 14.22 | 21.00 | 32.33 | 7.40 |
| 4096 | 57.50 | 65.70 | 88.14 | 33.74 |
| 8192 | 118.03 | 129.90 | 180.78 | 67.61 |
| 16384 | 235.36 | 259.61 | 327.61 | 133.02 |

单行时每核 Q 只有 7 行，64 行块时每核 Q 有 448 行。两者要为同一长度的历史构造相同大小的 K、V 输入。长上下文下，每次重新打包的成本尤其明显。以 16384 个位置为例，24 层完整扫描一遍 FP32 KV 的逻辑读取量为 `24 × 16384 × 2 × 2 × 64 × 4 = 384 MiB`，另写入约 192 MiB 的 FP16 原生矩阵。这个体积按张量大小推算，实际 DRAM 流量需要另测。

- 128 位置、单行时，打包和运行分别累计 2.32、8.23 ms。矩阵很小时，提交、同步和执行的成本显著。
- 16384 位置、单行时，两线程打包累计 348.12 ms，运行含同步累计 114.68 ms，Softmax 相关累计 51.99 ms。相比之下，64 行块把同一次打包分摊给更多查询。长序列下首先值得消除的是 Decode 每一步的历史 KV 全量重排。
- 当前只缓存形状和缓冲区，不保留上一层或上一请求的已打包内容。后续可在 KV 页写入时增量生成原生布局并复用已封满的块，需要验证分支写时复制、请求回退、页回收和内存开销。现有测试没有直接证明 DRAM 已跑满。

## 精度边界

[九组 FP64 对照](../results/attention-npu/test.txt) 的最大绝对误差为 0.000155662，覆盖单行、64 行、39 行尾块、含未来位置的因果掩码、跨 4096 边界、8192 历史位置，以及 FP32、FP16、INT8 三种 KV 存储。另测的长上下文内核用 CPU FP32 NEON 作对照，所有样本最大绝对误差约 0.000307。

板上按相同 ID 导出每个输入位置的 896 维隐藏状态，虚拟机上通过 [kv_score.py](../tools/int8_eval/kv_score.py) 使用同一份 FP32 全词表矩阵和下一 token 标签评分。5 段中文、5 段英文共 1868 个目标位置，每段清空 KV。评分脚本中的 `legacy` 是参考组的标识，此处对应 CPU 的 `gqa+neon+head+paged`，和命令行的 `--kv-mode legacy` 含义不同。该测试只做教师强制 Prefill，无生成期粗筛或混合调度的自由生成评分。

| 计算路径 | 总体 PPL ↓ | 中文 PPL ↓ | 英文 PPL ↓ | 与 CPU Top‑1 一致率 |
|---|---:|---:|---:|---:|
| CPU GQA + NEON | 28.7227 | 44.2424 | 23.4946 | 100% |
| NPU + 标量 Softmax | 28.3990 | 44.4439 | 23.0588 | 90.26% |
| NPU + NEON Softmax | 28.6163 | 44.7154 | 23.2518 | 90.20% |

最终版本中文 PPL 略有上升，总体略降。Top‑1 命中真实标签由 732/1868 变为 725/1868。FP16 输入、未归一化指数舍入和归约次序都会引入差异。此实验没有分离每个误差来源，也不能根据这十段样本断言通用质量提升。

## 复查

- [全部命令及机器分工](attention-npu-commands.md) · [入口与参数](../src/cpp/main.cpp) · [FP64 单测](../tools/int8_eval/attention_npu_test.cpp)
- [完整模型汇总](../results/attention-npu/summary.csv) · [第一版与 CPU 原始数据](../results/attention-npu/speed.jsonl) · [NEON 版原始数据](../results/attention-npu/neon.jsonl)
- [长上下文汇总](../results/attention-npu/long_summary.csv) · [逐轮原始数据](../results/attention-npu/long.csv)
- [初版逐段 PPL](../results/attention-npu/quality.json) · [最终版逐段 PPL](../results/attention-npu/quality_neon.json) · [汇总脚本](../tools/int8_eval/attention_report.py)
