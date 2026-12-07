# 在 RK3576 上，准备下一个算子能隐藏多少 NPU 等待？

基线是上轮首 token 优化后的 `6b40b8e`，不是早期的逐 token 或逐 tile 版本。仍用同一 Qwen2.5-0.5B `pkg9`、W4A8 主干、FP32 KV、W8 词表头。结论：**可以重叠，但局部并行度不能当成整段 prefill 加速比。实验开关默认关闭。**

## 具体尝试了什么

第 L 层归一化后的 `h[m,896]` 同时输入 gate 和 up 两个投影。两份常驻的 INT4 权重形状都是 `[4864,896]`，输出均为 `[m,4864]`。两者互不依赖，后面的 `SiLU(gate) * up` 才需要两者。30-token 提示的硬件 M 为 32；229-token 提示为 64+64+64+37 行（各块硬件 M=64）。

该 SDK 的 `rknn_matmul_run(ctx)` 是同步接口。算子维数、权重布局、context 及 A/B/C 绑定早在模型加载时就已确定，并没有一个每层都要由应用重新编码的 NPU 指令包。这里提前的是**下一份可提交输入**：对 h 逐行找 scale、量化、补零，并写入 up 自己的设备映射 A。主线程仍负责 sync A、提交、sync C 和累加；worker 完成后才能提交 up，不能让它使用还没写完的数据。

| `QWEN_GATE_SCHEDULE` | 在 gate 作业期间做什么 |
|---|---|
| `off`（默认） | 沿用上一版数学与调度路径 |
| `serial` | 加入同样的准备/提交分段，但在 gate 返回后由主线程准备 up，作为严格串行对照 |
| `overlap` | 一次 prefill 建一个工作线程；每层先发准备任务，主线程提交 gate，在 up 提交前等待 future。两线程不同时操作 context 表 |
| `reuse` | 无工作线程，gate/up 使用同一份量化后的输入和 row scales，只再拷贝一次到 up 的 A |

[调度实现](../research/direct-matmul-dec06/cpp/gate_pipeline.hpp) · [矩阵提交](../research/direct-matmul-dec06/cpp/matmul.cpp)。这与已有的[逐 tile 工作线程实验](https://github.com/OGpig/AI-Infra/commit/59c1bbd)不同：那个实验改变提交线程，本实验保持同一提交线程，只移动有独立输入的数据准备工作。

## 实测时间线

![30-token prefill 全景（只展示主线程、up 准备、驱动作业三条轨道）](../results/gate-timeline-dec07/prefill.png)

![固定第一层，对比三种调度策略；共享横轴，紫色是 CPU 准备和 gate 作业重叠](../results/gate-timeline-dec07/timeline.png)

三行是**三个独立进程**，各自以第一层 gate/up 开始为零点，横轴等比例。第一层是预先固定的展示样例，不是中位层。蓝色是主线程被调度在核（不一定在做算术）；绿色是 up 数据准备在核，串行/复用时是蓝色的子集，流水时是独立线程。白色不是“整台 CPU 空闲”。灰色是同步 API 墙钟跨度；橙色是内核 `rknpu_job_schedule` 到完成 IRQ handler 入口，含调度/中断延迟，**不是芯片指令周期或硬件 PMU 利用率**。紫色只计算绿色与 gate 驱动作业窗口的交集。on-CPU 使用 `sched_switch` 裁去线程未被调度区间，未扣除在同一核上的异步中断处理。

30-token 每种模式单独抓一条轨迹。三份均无环形缓冲区丢失，各有 **144/144** 个 prefill 同步调用唯一匹配到一次该线程的调度和一次 NPU 完成中断。用私有 tracefs instance 和 mono 时钟，将应用 marker、驱动函数、CPU 切换放在同一时间轴；不改系统全局 tracer。

| 24 层求和（ms，带追踪） | 串行 | 流水 | 复用 |
|---|---:|---:|---:|
| gate 的驱动作业窗口 | 9.449 | 8.504 | 9.408 |
| up 准备在核（含写 A） | 4.466 | 18.960 | 0.259 |
| 两者交集 | 0 | **8.448** | 0 |
| 其中主线程已离核且 worker 在核 | 0 | **8.160** | 0 |
| 整段 prefill | 384.540 | 388.462 | 383.001 |

流水覆盖 **24/24 层**，占 gate 窗口 **99.34%**，但占 prefill 仅 **2.175%**；包括其他投影在内，所有 144 个驱动作业窗口一共 34.615 ms。8.448 ms 是时间交集，不是节省的延迟。流水的准备线程本身记录了更多在核时间，不能假设准备换了线程仍花同样时间；核心位置、缓存/DMA 映射写入和调度影响没有单独分离。更直接的对照是干脆不重复量化：复用模式把 up 准备降到 0.259 ms，但仍要测整条请求。

## 关闭追踪后的首 token

输入固定为相同的 30 或 229 个预分词 ID；每次启动新进程，模型就绪至第一个 greedy token，不含加载。每轮轮换四种模式的顺序，使用同一 ELF、不清页缓存、不改绑核或调频，不与追踪/数值校验并跑。板上已有桌面服务未停止，没有控制所有外部负载。表中为跨轮中位数。

| 输入 | 轮数/模式 | 原路径 off | 分段串行 serial | 流水 overlap | 复用 reuse |
|---|---:|---:|---:|---:|---:|
| 30 IDs | 8 | 398.14 ms | 397.68 ms | 398.99 ms | 387.17 ms |
| 229 IDs | 4 | 3025.18 ms | 3149.94 ms | 3069.39 ms | 3052.36 ms |

短提示流水与分段串行的**逐轮配对差中位数 +0.22 ms**，仅 3/8 轮更快。复用的配对差为 −0.59 ms，5/8 轮更快；不能把两列中位数之差解释为稳定节省了 10.51 ms。长提示流水对分段串行的配对差 −74.21 ms，3/4 轮更快，但原路径中位数反而最快。结论是保持默认路径，不是所有重叠方式都会变慢。若继续投资，先关注逐层 CPU attention、SiLU 和访存；若要继续研究并行，优先找**有更大可重叠工作量**的独立请求或 microbatch，并分别报告 TTFT、吞吐和内存。

## 复现与证据

板上对 serial、overlap、reuse 三个模式各验证了 1 / 30 / 65 / 229 个输入 ID（含跨块尾行），合计 12 例。各步生成 ID、完整 FP32 词表 logits 的 SHA-256、KV 字节数与缓存位置数，全部与上轮基线保存的值一致。[数值结果](../results/gate-timeline-dec07/logits.jsonl)。

Windows 源码和本地 ELF 在当前工作树，ELF 为 `research/direct-matmul-dec06/cpp/build-local/qwen-overlap-probe`（不提交二进制）。VM 源码在 `/home/tronlong/Desktop/AI Infra/research/overlap-timeline-dec07`；交叉编译的 ELF 与板端 `qwen-probe` SHA-256 均为 `75fdc5ff596aefdcc086d9ca86defc321cbb7b06c86a9f77050025b0c93c6b80`（Windows 与板端文件校验）。不替换原部署或另一个工作区的源码。

```sh
# BOARD: 复跑请换新的输出文件名。trace 需要能创建私有 tracefs instance 的权限。
cd /userdata/ai-infra/research/overlap-timeline-dec07
python3 gate_probe_board.py trace --out rerun
python3 gate_probe_board.py bench --rounds 8 --out repeat-short.jsonl
python3 gate_probe_board.py bench --long --rounds 4 --out repeat-long.jsonl
python3 gate_probe_board.py verify --reference ttft-dec07-logits.jsonl --out repeat-check.jsonl
```

[原始 ftrace / JSONL / 图](../results/gate-timeline-dec07/) · [采集与校验脚本](../tools/gate_probe_board.py) · [计算交集和重绘图](../tools/gate_timeline.py) · [逐条命令](gate-timeline-commands.md)。Windows 在仓库根执行 `python tools/gate_timeline.py results/gate-timeline-dec07` 即可从归档的原始轨迹重建图表，无需开发板。
