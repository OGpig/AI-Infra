# RK3576 原生 KV 常驻与增量更新

[上一轮](attention-npu.md) 把 QKᵀ 和 PV 交给双核 NPU 后，Decode 每步仍从分页 KV 全量读取历史，再转换成原生 FP16 矩阵。本轮加入 `--attention npu-resident`。**正常追加一个 token 时，24 层、2 个 KV 头总共只转换 48 对 K、V。** 计算仍是完整因果注意力，NPU 仍需访问历史。

## 运行方式

```bash
cd /userdata/ai-infra/research/resident-kv
INT8_EVAL=1 taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct \
  --prompt '解释一下 KV Cache 如何加速推理。' --steps 12 \
  --mode npu-all --bits 8 --pack ../int8-mixed/w60.pack --kbatch 64 \
  --threads 4 --head-threads 4 --attention-threads 2 --split-cores \
  --drop-pack-pages --reuse-workers --decode-m1 \
  --kv-mode gqa+neon+head+paged --attention npu-resident
```

对照组用 `--attention npu` 做全量重排，`--attention npu-prefill` 在解码时切回 CPU。保留 CPU 默认值，按设备空余内存、典型长度和实测速度选择。暂未自动选择阈值。

## 完整模型

RK3576 上的 Qwen2.5-0.5B-Instruct，w60 混合 INT8 主干，双核 FP16 Attention 矩阵乘，CPU NEON Softmax，FP32 分页 KV。与上一轮使用相同的测试 ID，长输入由重复提示片段构造。每个进程预热一次，TTFT 取 ready 至首 ID，TPOT 取首末 ID 间隔除以生成数减一。表内时间均为 ms。103 和 999 各 3 轮取中位数，每次生成 12 个 ID。4071 为单轮探索性测试，生成 24 个 ID。

| 输入 | 调度 | TTFT | TPOT | 其中 Decode Attention 每步 | 活跃原生 KV |
|---:|---|---:|---:|---:|---:|
|103|全量重排|812.80|70.88|8.80|无常驻|
|103|原生常驻|824.70|68.65|7.89|1.5 MiB|
|103|CPU 解码 Attention|802.33|65.70|3.29|无常驻|
|999|全量重排|8283.99|85.15|23.54|无常驻|
|999|原生常驻|8301.04|72.81|12.75|12 MiB|
|999|CPU 解码 Attention|8429.54|80.13|16.39|无常驻|
|4071|全量重排|56595.35|122.68|63.91|无常驻|
|4071|原生常驻|54535.85|87.38|27.12|48 MiB|

999 输入时，11 步的 KV 打包量从 530640 对降到 528 对，TPOT 降低 14.5%，首 token 略慢。4071 输入时，23 步从 4507632 对降为 1104 对，TPOT 降低 28.8%。103 输入时 CPU Attention 仍有优势。

### 扩容时的延迟

单独用 1023 输入生成 12 个 ID，第二次 Decode 从 1024 扩到 1025 个有效位置，W 由 1024 增至 2048。该步发生 12 MiB 的原生数据迁移，同时分配新缓冲区并创建新形状，耗时 146.41 ms，相邻两步为 81.03 和 74.03 ms。整段 TPOT 仍由 90.99 降到 81.89 ms。该测试只观测一次扩容，未拆分各项因果贡献。

## 实现

- [分页 KV](../src/cpp/model/kv_cache.hpp) 的每次写入都可更新本层最早改写的位置。并行写入时取原子最小值，写入屏障后才消费。纯 CPU 和旧 NPU 默认不创建跟踪表。
- [原生矩阵](../src/cpp/npu/attention.hpp) 由请求、层、KV 头和 4096 位置的历史块定位。每个请求通过独立的跟踪对象标识，失效后在下一次调用清理。分页前缀可以共享，原生矩阵按请求独立分配。不同请求的同一物理页不会导致错误复用。
- `Native` 使用 RKNN 的无上下文内存分配，`Matmul::bind` 将对应的 B 绑定到当前矩阵形状，M 改变时继续使用原数据。这里的常驻指可被 NPU 访问的设备缓冲区，不保证芯片片上 SRAM 驻留。
- `History::valid` 标记可复用前缀。若有效长度 999，下一次写入位置 999，则仅处理区间 [999,1000)。若位置 15 被改写，则从 15 开始重建后缀。长度缩短时清除失效的 padding，避免旧 FP16 溢出值进入 PV。结束的请求不会仅凭复用的内存地址获得原矩阵。
- 每个 KV 头的 K 和 V 各有 64 维。K 的原生形状为 `[W/16,2,16,32]`，V 为 `[4,W/32,16,32]`。四行对齐时沿用转置内核，单行只写本位置。扩容时 K 连续拷贝，V 的四组分别按新跨度拷贝，避免从 FP32 重新转换。
- `NATIVE_KV` 日志分别报告 Prefill 和 Decode 的真实打包行数、宽度变化引起的拷贝量，以及 Decode 对 B 发起同步的缓冲区字节数。已封满且未被修改的块跳过显式 B 同步。活跃尾块仍调用整块同步，`dec_sync` 是 API 请求大小，无法直接推断 DRAM 实际传输量。打包线程计时还包括 Q 的转换和 B 绑定。

## 内存与长上下文单步测试

[独立测试](../tools/int8_eval/resident_long.cpp) 用确定性随机输入，真实追加一个位置后轮换 CPU、全量重排和常驻三种模式。每组预热后取截至目标长度的连续三次追加的中位数，避开扩容。下表仅含 24 层 Attention 时间和张量容量。

| 目标长度 | CPU ms | 全量重排 ms | 常驻 ms | 相对重排加速 | 原有 FP32 KV | 新增活跃 FP16 KV |
|---:|---:|---:|---:|---:|---:|---:|
|128|2.08|4.31|3.15|1.37×|3 MiB|1.5 MiB|
|1024|14.87|18.80|9.27|2.03×|24 MiB|12 MiB|
|4096|59.26|63.49|26.49|2.40×|96 MiB|48 MiB|
|8192|117.47|130.00|45.84|2.84×|192 MiB|96 MiB|
|16384|234.69|258.28|87.74|2.94×|384 MiB|192 MiB|

原生缓存按补齐后每个位置 12 KiB 计，另外有少量旧缓冲区由最近使用的矩阵上下文持有。4071 输入的活跃容量为 48 MiB，含这些引用的原生 B 分配合计 49.75 MiB。该请求进程峰值 RSS 从 1126044 KiB 增至 1163444 KiB，RSS 与设备分配口径不同。16K 仅运行了上述算子，尚未验证整模型在 2 GB 板上的可用内存。多请求高并发还需考虑限制缓存预算。

## 正确性与复现

- [100 组板测](../results/resident-kv/test.txt) 对照旧版 NPU，827008 个 FP32 输出逐位相同，包含 49 次追加量检查、三种 KV 格式、跨块、历史改写、回退、分叉写时复制和页池回收。[测试源码](../tools/int8_eval/resident_test.cpp)
- 四种输入长度的已测输出 ID 一致。十段中英文 [隐藏状态](../results/resident-kv/quality/manifest.jsonl) 的 SHA-256 均与[前一版 NPU](../results/attention-npu/quality_neon/manifest.jsonl) 相同。相同词表头和标签下可沿用该版 PPL 28.6163，本轮没有重新计算 PPL。
- [完整模型汇总](../results/resident-kv/summary.csv) · [长上下文汇总](../results/resident-kv/long_summary.csv) · [实验命令](resident-kv-commands.md) · [校验与汇总脚本](../tools/int8_eval/resident_report.py)
- 103、999 和 4071 使用提交 c6885b5。随后加入回退清零保护，重新编译并运行 100 组对照、长上下文算子、1023 扩容和十段隐藏状态验证。上表采用最终版算子数据。
