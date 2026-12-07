# RK3576：同输入下的 RKLLM 与直连 NPU 推理

**结论：长输入时，自研原版不是首 token 慢，而是后续 token 慢。** 原版解码在单个 CPU 核逐元素读取 KV；把不同 query head 分给四个大核后，229 个输入 ID 的后续延迟从 92.2 降到 55.7 ms/token，低于官方 C++ 驱动的 65.0。短输入收益较小。没有更换量化权重。

## 延迟与内存

Linux 6.1.115-rt16，同一台 RK3576。每格为三次独立进程的中位数，按轮次轮换三种实现；计时不开 ftrace。显式传相同的 30 个 ChatML ID（用户消息“你好”）或 229 个构造的长提示 ID。贪心，各输出 8 个 ID，RKLLM 没有 WAITING 回调。TTFT 从模型就绪到产出首 ID，不含文本分词或屏幕显示；TPOT 是每轮第 1 至第 8 个 ID 的 7 段间隔均值，不把 prefill 摊入。自研长提示第 8 个输出是结束标记，不代表长篇生成的稳态吞吐。

| 输入 ID | 实现 | 加载 main→ready (s) | 就绪→首 ID (ms) | 启动→首 ID (s) | 后续 ms/token（轮均值范围） | 截至末 ID 的 HWM (MiB) |
|---:|---|---:|---:|---:|---:|---:|
| 30 | RKLLM W4A16 | 3.52 | 434.5 | 3.96 | 59.6 (58.5–60.6) | 982 |
| 30 | 自研原版 | 3.93 | 327.0 | 4.27 | 60.0 (59.5–60.5) | 576 |
| 30 | 自研优化 | 3.21 | 324.5 | 3.54 | 55.2 (54.6–56.6) | 576 |
| 229 | RKLLM W4A16 | 3.31 | 2353.2 | 5.62 | 65.0 (64.3–65.9) | 982 |
| 229 | 自研原版 | 3.82 | 1711.6 | 5.57 | 92.2 (90.6–92.3) | 622 |
| 229 | 自研优化 | 3.40 | 1684.1 | 5.09 | 55.7 (54.9–56.2) | 622 |

各列分别取中位数，不能相加。新进程、不主动清 Linux 页缓存，不是掉电冷启动。长输入时加载段 eMMC 整机读扇区中位数为 795896 / 222552 / 216（依表中顺序）；**不能把新旧自研的加载或 TTFT 差异归功于 decode 改动**。自研是 W4A8 主干、W8 词表头、FP32 KV；官方是 W4A16 文件。官方与自研有不同输出 ID，不是相同权重格式、相同续写或质量等价测试。

## 分阶段资源

229 ID 三轮中位数；CPU 用阶段进程 user+sys 时间除以墙钟，1.00 代表一个核。RSS 是阶段采样最大值，HWM 是内核维护的进程历史峰值；二者均不是 SoC 总内存或设备 DMA 内存。NPU 是 debugfs 两核各自的窗口负载，约每 18 ms 加读取耗时采样，表中先按轮平均再取中位数。

| 阶段 | 实现 | CPU 核当量 | RSS (MiB) | NPU 0 / 1 (%) |
|---|---|---:|---:|---:|
| 加载 | RKLLM / 自研原版 / 自研优化 | 0.75 / 0.89 / 1.00 | 981 / 618 / 618 | 4.4:1.3 / 7.6:0 / 4.4:1.1 |
| Prefill | RKLLM / 自研原版 / 自研优化 | 0.79 / 2.11 / 2.11 | 747 / 622 / 622 | 10.3:0 / 5.4:0 / 5.8:0 |
| Decode | RKLLM / 自研原版 / 自研优化 | 2.25 / 0.63 / 1.42 | 749 / 359 / 359 | 21:0 / 15:1.3 / 14:0 |

![实际资源轨迹，第二轮未开 ftrace](../results/stage-compare-dec07/resources.png)

## 调度与证据

![三条路径逐阶段调度](../results/stage-compare-dec07/schedule.png)

每列横轴从该阶段开始，共用同一秒数刻度。绿色为从 sched_switch 和进程派生线程还原的各核运行时间占比；橙色是 5 ms 内提交或中断事件数，不是 NPU 忙碌百分比。三次单独的长输入 ftrace，单调时钟，私有 instance，检查每核无丢事件或覆盖。提交按目标进程线程过滤，IRQ 为整机事件；未把闭源驱动的相邻提交和 IRQ 强行配对。

| 长输入追踪 | 至少两个 CPU 核同时执行目标线程：prefill / decode | prefill 提交 / IRQ0 / IRQ1 | decode 提交 / IRQ0 / IRQ1 |
|---|---:|---:|---:|
| RKLLM | 15.8% / 60.6% | 1678 / 1678 / 0 | 1183 / 1183 / 0 |
| 自研原版 | 41.9% / 0.5% | 614 / 595 / 19 | 1274 / 1141 / 133 |
| 自研优化 | 42.0% / 32.2% | 614 / 595 / 19 | 1274 / 1141 / 133 |

- **加载**：三条路径在该 trace 都没有 NPU 提交或两核 IRQ，主要由一个 CPU 线程完成。上表加载时 sysfs 非零体现了驱动窗口跨阶段，不能解释成加载正在运行 NPU 算子。
- **Prefill**：这份官方模型主要在 CPU 7 上提交，CPU 4–6 间歇加入，本次只看到 core 0 IRQ。自研更常让 CPU 4–7 并行，提交点也更少，但不能从提交数推出官方融合了哪些算子。结果只适用于此次模型、库和默认官方参数。
- **Decode**：原版多为 CPU 4 与 NPU 交替；优化后 CPU 5–7 周期性加入。同样的提交数、同样的两核 IRQ 数，7 个 token 间隔变短。官方则有更长的多 CPU 核同时运行区间。CPU 在核上不代表每个周期都在做有效计算，IRQ 次数也不代表各核计算量。

![从第一个到第二个 token，各核原始时间片和事件](../results/stage-compare-dec07/token-zoom.png)

## 优化和取舍

1. [解码 attention](../research/direct-matmul-dec06/cpp/decoder.cpp)：Qwen 0.5B 每层 14 个 query head、2 个 KV head、每头维度 64。FP32 KV 直接读取该位置、该 KV 头的连续维度，消除内层逐元素格式选择。每个 query head 有独立输出和 score 暂存，无跨线程归约；上下文达到 64 个位置才按头静态分给计算线程。保持每头点积、softmax 和 AV 求和顺序，INT8 KV 仍用原反量化路径。64 是工程分界，不是扫参证明的最优值。
2. 另做不插入 RKLLM 的自研对照（229 ID，三轮）：旧四线程配置 / 新单线程 / 新四线程，**decode attention 为 36.9 / 26.6 / 10.2 ms，端到端 TPOT 为 91.9 / 80.2 / 55.1 ms**。同组 decode 整机读扇区、进程 major faults 中位数均为零。单线程配置也影响 prefill，因此这里仅比较 decode。不能把其余全部收益算作 attention，频率、等待和其他算子时间也会变化；本实验未测 DRAM 控制器带宽。
3. 仅切换双 NPU 的 decode gate/up 分核（QWEN_DECODE_PAIR 0→1，CPU 都用优化版）：30 ID 的 TPOT **54.8→51.6 ms**，229 ID 是 **55.5→57.0 ms**。长输入 core 1 IRQ 从 133 增至 301，MLP 变快但 attention 变慢；原因尚不能归为带宽。保留 hybrid（双核词表头）与默认关闭 decode gate/up 分核；短上下文可单独开启，不宜直接外推到长生成。
4. **下一个优化点**：长输入优化版的 decode MLP 仍约 23.5 ms/步，高于 attention 的 9.9 ms。优先对 gate/up/down 的输入准备、同步等待、读回分段计时，再比较复用量化输入或减少同步；不要以 core 1 利用率升高作为验收条件。

## 校验与复现

1/30/65/229 个输入 ID 的 2–4 步基础回归通过；另对本次两组 8 步 FP32 KV 和 229 ID 的 3 步 INT8 KV，分别比较原版、优化、优化+分核。每步完整词表 float32 logits 的 NPY SHA-256、生成 ID、KV 字节数与位置逐项一致。这里只验证自研优化不改变这些用例，不是对官方精度的评测。

实验独立目录：板端 `/userdata/ai-infra/research/stage-compare-dec07`；VM 为项目下 `research/stage-compare-dec07`；Windows 本工作树 `research/direct-matmul-dec06/cpp/build-local/stage-{rk,custom,opt}` 保留板上三份 ELF，原部署未替换。

```sh
# 板端，从实验目录复测；输出文件名不得已存在
python3 stage_compare_board.py --names rk,custom,opt --rounds 3 --out repeat.jsonl
python3 stage_compare_verify.py
```

[原始运行、逐 token ID/时间、trace 与汇总](../results/stage-compare-dec07/) · [板端采集](../tools/stage_compare_board.py) · [重建图表](../tools/stage_compare_analysis.py) · [逐条终端命令](stage-compare-commands.md)。
