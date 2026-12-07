# RK3576：两核分工、页搬运和 Qwen 首 token

**目的**：在同一个 Qwen2.5-0.5B `pkg9` 上验证三个不同命题：第二个 NPU 核能否跑真实作业？CPU 能否按页并行搬运？这些改动能否缩短模型就绪后的首 token 与后续每 token 时间？三者不能互相替代。以 `a1988dd` 为起点，W4A8 主干、W8 词表头、FP32 KV、greedy 均不变；默认不开实验开关。

## 两核如何分工

[绑定探针](../research/direct-matmul-dec06/cpp/probes/core_mask.cpp) 使用 `[32,896] × [896,4864]`，A 和 INT4 B 全 1。独立设置 `CORE_0`、`CORE_1` 均返回 0，各跑 8 次，整个 INT32 C 均为 896；板上 IRQ45、46 各增加 8 次。`CORE_0_1` 返回 −1，SDK 记录不支持。区别是**两个独立 context 同时执行**，不是单个 GEMM 交给驱动自动一分为二。此结论只针对实测板、库和算子类型。

- Prefill：24 层各自的 gate 和 up 共用输入 `[m,896]`，输出各为 `[m,4864]`。一份 per-row INT8 激活供两路使用；两份常驻 B、两套 A/C 各自绑定。同一核心上的顺序对照也使用完全相同的数据通路。CPU 将 C 的 int32 按页直接反量化到下游 gate/up 的浮点数组，不再先加到独立的整块 int32 scratch。它是优化组合，不把相对旧路径的全部收益归给双核。
- 词表头：`[1,896] × [896,151936]` 本来就在 NPU。保留原来的 38 个输出行分块（每块最多 4096 词，最后一块 384 词）；按块号奇偶分配，两核心各 19 个，无跨核归约。两路只写 logits 的不相交区间，不复制词表权重。
- Decode：除词表头外，可选将每层 M=1 的 gate/up GEMV 绑定到两核，各用自己的单行 context，不将单 token 补成 32 或 64 行。QKV、O 和 down 仍走 NPU；attention 中对动态 KV 的 QK/AV、softmax、归一化和 SiLU 仍在 CPU。此次没有把所有浮点运算搬到 NPU，也没有改变精度来提高利用率。

[矩阵与搬运实现](../research/direct-matmul-dec06/cpp/matmul.cpp) · [层内选择](../research/direct-matmul-dec06/cpp/decoder.cpp)

## 驱动时间线

![只读资源采样，单核与双核并发](../results/dualcore-pages-dec07/cores.png)

30 IDs、1 个输出 token，每种轨迹单独运行。在私有 tracefs instance 中，按提交线程识别 host run，将 `rknpu_job_schedule` 与对应核心 IRQ 入口配对，验证两份轨迹分别 **182/182**，无掉样。图的上下行用相同的横轴，左侧是固定第一层，右侧是完整词表头。蓝/橙条是驱动作业在途，不是芯片内部 MAC 周期；灰条包括 A 分发和 C 回读、反量化。线程数和核数不同，图不用于端到端计时。

| 在途窗口 / 30 IDs | 单核顺序 / 1 搬运线程 | 双核 / 2 搬运线程 |
|---|---:|---:|
| 词表头每核作业数 | 38 / 0 | 19 / 19 |
| 词表头阶段长度 | 17.282 ms | 11.970 ms |
| 词表头两核同时在途 / 阶段 | 0 | 8.793 ms / **73.46%** |
| 词表头两核平均在途占比¹ | 38.55% | **78.63%** |
| 整段 prefill 每核作业数 | 144 / 0 | 120 / 24 |
| 整段 prefill 两核同时在途 / 阶段 | 0 | 9.545 ms / **2.78%** |

¹ 两个核心各自的在途时长之和除以两倍阶段墙钟，不是硬件 PMU 利用率。双核配置下，24 个 gate/up 算子对内部的两核重叠是 10.55%；分母再换成整个 prefill 就只剩 2.78%。其他投影有数据依赖，且 CPU 仍承担 attention、激活、同步和数据转换。

## 内存页与搬运

实测页长 4096 B。首层两个 gate/up context，A/B/C 六段设备映射起始地址均为页对齐。在一次计算并同步 C 后，只读 `/proc/self/pagemap`，统计 present 与相邻 PFN，**不导出地址，也不用猜测或修改页表**：

| 每路映射（M=32，真实输入 30 行） | 字节数 / 映射采样页数 | 第一 / 第二路物理相邻对数 |
|---|---:|---:|
| A：INT8 输入 | 28,672 / 7 | 5/6、5/6 |
| B：INT4 权重 | 2,179,072 / 532 | 465/531、483/531 |
| C：INT32 结果 | 622,592 / 152 | 133/151、142/151 |

该次六段所采样页面均 present 且 PFN 可见。虚拟连续不代表物理全连续；权重加载后常驻，每个 token 不重新拷 B。A 搬运含 padding，C 回读只处理真实 m 行：此例每路读取 142.5 页有效数据，以 **143 个区段**分工。按两路逻辑页编号，OpenMP 静态分配互不重叠的字节范围。映射物理页的邻接不是 DDR 通道、bank 或 NUMA 节点信息。系统没有暴露 `/proc/self/numa_maps` 或 node 拓扑，未做内存绑核/页迁移，也未测 DRAM 带宽。进程高水位在 30 IDs 各策略约 576 MiB，229 IDs 约 623 MiB。

另一次只开审计的运行在循环内部记录各线程处理的逻辑页编号和第一页的 CPU 编号。2 线程时，scatter 在 CPU 7 / 1 上分别负责 0–6 / 7–13，gather 在同两核负责 0–142 / 143–285。4 线程时，gather 在 CPU 5 / 0 / 4 / 1 上分别处理 0–71 / 72–143 / 144–214 / 215–285，无重叠和遗漏。CPU 编号不是固定亲和性承诺；未把带审计的运行混入计时。[原始审计](../results/dualcore-pages-dec07/worker-pages.jsonl) 的 worker 字段依次是阶段、线程序号、首块 CPU、首块、末块；page 字段依次是 A/B/C、路、页长、字节、页内偏移、页数、读取成功、present、PFN 可见、相邻、可相比邻对。

## 调度消融

每个测点新进程、相同原始 token IDs、轮换顺序。以下是**不启用 ftrace、页采样或线程审计**的跨轮中位数。TTFT 是模型已就绪至 greedy 首 ID，不含加载；head 列从 prefill 清理完成算到首 ID，含头计算和 argmax。30 IDs 各 6 轮、生成 4 步；229 IDs 各 3 轮、生成 2 步。不清系统页缓存、不锁温度、不停止桌面服务。

| 模式 | 30 IDs TTFT | 头阶段 / 30 IDs | 229 IDs TTFT |
|---|---:|---:|---:|
| off：旧数据通路 | 399.0 ms | 17.60 ms | 3.149 s |
| serial：复用激活、C 直接回乘，顺序 Core 0 | 329.6 ms | 17.76 ms | 2.942 s |
| same：两个提交线程，但都固定 Core 0 | 345.3 ms | 14.57 ms | 未测 |
| dual：Core 0+1，CPU 1 个搬运线程 | 337.7 ms | 11.89 ms | 3.527 s |
| dual：CPU 2 个搬运线程 | 353.2 ms | 11.61 ms | 3.656 s |
| dual：CPU 4 个搬运线程 | 349.3 ms | 11.78 ms | 3.704 s |

`same` 是区分“两个 CPU 提交线程”和“两个 NPU 核”的对照。原路径到 serial 的加速，包含共用激活、去 int32 中间缓冲和重组回读等改动，未进一步逐项拆分。尤其在 229 IDs 上，扩大搬运工作组并未缩短首 token。可能涉及同步、大小核和共享内存子系统；现有数据不能把损失归因于哪个单一因素。

## 最终程序复测

基于上述观察，在最终二进制上对照原路径与混合策略。混合策略让 prefill 的 gate/up 共用一次输入量化、顺序跑 Core 0、直接回读 C，词表头始终用两个核，搬运用一个 CPU 线程。30 IDs 每模式 4 轮、生成 6 步；229 IDs 每模式 3 轮、生成 4 步。后续每 token 是从第一步之后的程序总时长差除以后续步数（含少量解码/计时边界开销），不是硬件 GEMV 时间或长服务吞吐。

| 策略 | 30 IDs 首 token | 后续 ms/token | 229 IDs 首 token | 后续 ms/token |
|---|---:|---:|---:|---:|
| off | 396.1 ms | 62.0 | 3.138 s | 98.8 |
| hybrid，decode gate/up 串行 | **343.1 ms** | 54.7 | **2.844 s** | 92.2 |
| hybrid，decode gate/up 双核 | 370.3 ms | 50.9 | 2.785 s | 86.9 |
| dual，decode gate/up 双核 | 361.9 ms | 48.7 | 本轮未测 | 本轮未测 |

建议以 hybrid、1 个搬运线程为起点。若主要看生成阶段的 token 间隔，再启用单行双核。decode 开关在首个输出之前不做单行前向，但会改变初始化时的 M=1 绑核；两组 TTFT 的差异不能解读成首 token 跑了 decode 或是该开关稳定加速。未对运行库内部调度、跨核带宽或 DRAM 硬件计数器做独立归因。整段 prefill 距离“持续满载”仍远；进一步提高有用 NPU 工作的占比，应先评估可复用的 KV 分块能否覆盖动态 QK/AV 的打包、精度和传输成本。

## 运行与归档

在 1 / 30 / 65 / 229 个输入 ID 上，含单行、多块及单行尾块，三种分页设置加三种混合/单行设置共 24 例；每个生成步骤的完整 FP32 logits 哈希、生成 ID、KV 字节数和位置均与归档的旧实现一致。这不是所有模型的精度证明。[双核回归](../results/dualcore-pages-dec07/checks.jsonl) · [混合与单行回归](../results/dualcore-pages-dec07/tuned-checks.jsonl)。

板端 `/userdata/ai-infra/research/dualcore-pages-dec07`，VM `/home/tronlong/Desktop/AI Infra/research/dualcore-pages-dec07`。初版消融程序 `qwen-dual`；最终含混合/单行开关的程序 `qwen-tuned`（SHA-256 `ddcaec9b905cab03b100d147c07263736fe65367877a17432f9519b4dffc2d03`）；`qwen-page-audit` 为额外记录线程分工的诊断版本，不用于计时。Windows 的 ELF 同名保存在本工作树 `research/direct-matmul-dec06/cpp/build-local/`。不覆盖原部署。

```sh
# BOARD；混合：prefill gate/up 顺序计算，词表头跨两核，CPU 单线程搬运
cd /userdata/ai-infra/research/dualcore-pages-dec07
QWEN_LANES=hybrid QWEN_PAGE_THREADS=1 ./qwen-tuned generate ../direct-matmul-dec06/cpp/pkg9 --prompt 你好 --steps 6
# 独立验证绑核或页分工（用新输出文件名）
./core_mask
python3 dualcore_board.py pages --exe ./qwen-page-audit --modes dual:2,dual:4 --out repeat-pages.jsonl
```

`QWEN_DECODE_PAIR=1` 只在 hybrid/dual 下启用 decode 的双核 gate/up。不开 `QWEN_LANES` 保留原路径。表中 `mode` 记法为 `核策略:CPU页线程数[:decode双核开关]`；两位写法默认 decode 双核开关为 0。实验环境不要叠加前一实验的 `QWEN_GATE_SCHEDULE`。源码、原始轨迹和逐轮记录分别见[采集脚本](../tools/dualcore_board.py)、[分析脚本](../tools/dualcore_analysis.py)、[结果目录](../results/dualcore-pages-dec07/)、[分环境命令日志](dualcore-pages-commands.md)。
