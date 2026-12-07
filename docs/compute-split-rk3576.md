# RK3576 Qwen prefill：单核数据复用、多核计算分工和 CPU/NPU 通信

起点 [上一轮双核与分页实验](dualcore-pages-rk3576.md)，提交 `1a8db20`。同一块板、同一 `pkg9`、W4A8 主干 / W8 头 / FP32 KV。**这轮把 CPU 多核用于计算而不仅是搬页**。所有正文 TTFT 均为模型就绪后至首个 greedy token（预分词的相同 IDs），不是冷启动、decode 吞吐或同进程多请求测试。默认为旧实现，实验全部在独立目录。

## 数据怎样拆

- **单核做更少的传输**：[AArch64 GQA](../research/direct-matmul-dec06/cpp/prefill_compute.hpp) 针对 14 个 Q 头、2 个 KV 头、head dim=64。每 7 个 Q 头共享 K/V，在每组内部按 2+2+2+1 处理。NEON 同一条 K 向量供相邻两头点积，保留参考实现的四路 FP32 分和及最终加法顺序，不引入 FMA/快速指数近似。AV 每次将 16 个输出通道保存在寄存器，累加完历史位置才写回。因果前缀、每个输出通道的时间累加顺序不变。用 [ARM PMU 诊断版](../research/direct-matmul-dec06/cpp/prefill_pmu.hpp) 区分周期数和 IPC，不把二者混为一谈。
- **多核做独立的算术**：KV 为本块所有行写完后，按 query 行静态轮转分工，避免把所有最长因果前缀都派给同一个线程；每线程有独立 score scratch、每行独占输出。另一条算术路径是 `SiLU(gate)*up → 每行 peak/scale → INT8 down 输入`。先按行把 SiLU 计算与找 peak 合在一次扫描，再对同一行编码；不等整块 SiLU 结束才重新扫 peak。各行自己算 scale，多线程不会改变 NPU 的量化接口。INT8 KV 回退原 attention；在本文验证的 FP32 KV 上才走新的 GQA 内核。
- **NPU 拆没有跨核归约的工作**：上轮保留的 hybrid 路径在 prefill 中以同一份激活计算 gate/up（Core 0），词表头 38 个输出行分块由 Core 0/1 各处理 19 块。另用 dual 模式让 gate/up 也分别固定到两个 NPU 核。两者的多路 NPU 工作真实发生在不同 context 中；不声称单个矩阵算子自动摊到双核。
- **单独实验通信重叠**：[paired 的流水分支](../research/direct-matmul-dec06/cpp/matmul.cpp) 在 hybrid、一个页搬运线程、非 decode 的前提下，先提交 gate 并 sync C，随后 CPU 工作线程读 gate C、反量化，主线程同步/提交 up 给 NPU 并处理自己的 C。两路写不同输出，SiLU 前汇合。不异步释放仍在使用的 C，不跨 prompt、层或 token 的数据依赖。

## 线程扩展曲线

同轮交替运行各配置，短提示 30 IDs 每组 4 轮，长提示 229 IDs 每组 3 轮，取中位数。非绑核组不设置 OpenMP places；“4 大核”固定 `{4},{5},{6},{7}`，同样影响程序中的其他 OpenMP 区域，并非只给 attention 绑核。未锁频、未停止板上桌面服务。

| CPU 计算策略（NPU hybrid） | 30 IDs TTFT | 229 IDs TTFT | 229 IDs attention |
|---|---:|---:|---:|
| 上轮内核，未绑核 | 345 ms | 2.930 s | 1.271 s |
| 新内核，1 线程 | 352 ms | 2.973 s | 1.286 s |
| 新内核，2 线程 | 378 ms | 2.166 s | 0.745 s |
| 新内核，4 线程 | 320 ms | 2.136 s | 0.632 s |
| 新内核，8 线程 | **301 ms** | 1.779 s | **0.434 s** |
| 新内核，4 大核 | 319 ms | **1.658 s** | 0.459 s |

![CPU 计算线程扩展及第一层的实测 CPU/NPU 时间线](../results/compute-split-dec07/compute-split.png)

**拆开比较才看得出原因**：旧内核的长提示 attention 原本就有条件地用 4 线程，第一行不是单线程。额外做同亲和性配对：同样限 OpenMP 1 线程、CPU 4（两边都限制词表提交的 OpenMP 组），旧 → 新 attention **2.344 → 1.312 s**，TTFT **3.980 → 3.015 s**。同样固定四大核，旧 → 新 TTFT **2.553 → 1.681 s**、attention **922 → 472 ms**。新的 SiLU 区间计时包含 down 输入量化，不能直接用其与旧的“只计 SiLU”列比较；两边的 MLP 总区间可以比较，四大核 **1.140 → 0.725 s**。固定四大核的新实现，首 token 窗口进程 CPU 时间/墙钟约 2.10 核，不等于四核全程满载。

**流水有交集，但没有带来净收益**：独立 ftrace，30 IDs、4 计算线程、未绑核，在每层把 gate 工作线程的 marker 用 sched_switch 裁出在核区间，再与同一算子对里、同一提交线程的 up 调度到 Core 0 完成 IRQ 窗口求交。24/24 层有交集，累计 **7.424 ms**，约占 up 的 **8.993 ms** 驱动窗口的 83%。不是硬件指令周期或净节省时间。关闭 ftrace 测 229 IDs，固定四大核流水关/开 **1.681 / 1.802 s**；不绑核的四线程为 **2.136 / 2.349 s**。所以不默认启用。短输入的绝对时间较短、回收等开销占比高，不根据小样本设跨长度阈值。

## 内存是不是瓶颈

另编译了带 PMU 的 ELF，仅测固定 CPU 4、单 OpenMP 线程的 229-ID prefill。使用同一 PMU group 直接通过 `perf_event_open` 读 ARM 的 CPU_CYCLES、INST_RETIRED、L2D_CACHE_REFILL。仅计调用线程用户态，不含驱动、异步回收线程及 NPU，三轮 time_running/time_enabled 均为 1。旧 → 新分别为 **57.92 亿 → 41.48 亿周期**、**111.41 亿 → 57.51 亿条退休指令**、**1718 万 → 1526 万次 L2 回填**。IPC **1.923 → 1.386**，并没有提高；性能来自完成同一计算所需的指令和周期更少，而不是更高的每周期退休指令数。L2 回填也不是整机 DDR 带宽。

板核有 DFI 设备，但 `/sys/class/devfreq-event/event0/` 只暴露 name、enable_count 等，没有可采样的读写字节数，event_source 里也没有 DFI PMU。本次用**干预实验**而非把进程 RSS 当作带宽指标：相同 229 IDs、推理固定 CPU 4–7，另外四个小核（0–3）分别不加负载、运行小工作集 PBKDF2、或每核在两块 16 MiB 缓冲之间循环拷贝。各条件交错三轮，后台作业在该次子进程加载和推理期间均持续运行。

| 小核外部负载 | 首 token 中位数 | 解释 |
|---|---:|---|
| 无 | 1.679 s | 同组基线 |
| 计算 | 1.650 s | 四个小核忙本身不等于内存受限 |
| 拷贝 | 1.785 s | 比无负载慢 6.3%；后台逻辑流量 8.27 GB/s（读+写） |

三个条件的 major faults 中位数都是 0。这说明共享内存系统的竞争**可以**拉长延迟，但不能证明空载时 DDR 已饱和或完全不受带宽影响。8.27 GB/s 是背景程序完成的逻辑拷贝字节，不是 DRAM 控制器的流量，也不包含设备 DMA。缓存、热状态和频率仍是混杂因素。

## 板端复现

最终另做 NPU 消融：CPU 固定相同四大核，新计算内核、流水关闭、1 个搬运线程不变。30 IDs（各 4 轮）hybrid / dual 为 **321 / 337 ms**，229 IDs（各 3 轮）为 **1.667 / 1.721 s**。这组数据支持保留双核词表头、单核顺序 gate/up，而非把所有能拆的矩阵强行分给两核。

数值回归独立于计时：4 线程开启流水、4 大核 hybrid、8 线程 hybrid、4 大核 dual，分别覆盖 1/30/65/229 IDs，共 16 组。每组 2 或 4 个输出步骤，完整 FP32 词表 logits 的 NPY SHA-256、生成 ID、KV 字节数、缓存位置与归档基线逐项一致；不是与官方 RKLLM 的精度对比，也不是对所有模型的保证。

实验目录 `/userdata/ai-infra/research/qwen-compute-dec07`，VM 在 `/home/tronlong/Desktop/AI Infra/research/qwen-compute-dec07`，均不替换原部署。Windows 本工作树 `research/direct-matmul-dec06/cpp/build-local/` 保存 `qwen-compute` 和诊断版 `qwen-pmu`。最终源码正常构建与计时用 ELF 的 SHA-256 完全相同：`04cee5e40637108cdde53548fb3a5bc85efc1d5191257ffe079a48794ff0c600`。

```sh
# BOARD: 大核计算，词表头双 NPU，通信流水关闭。沿用原 tokenizer 和量化包。
cd /userdata/ai-infra/research/qwen-compute-dec07
OMP_PLACES='{4},{5},{6},{7}' OMP_PROC_BIND=close OMP_DYNAMIC=FALSE \
  QWEN_LANES=hybrid QWEN_PAGE_THREADS=1 QWEN_COMPUTE_THREADS=4 QWEN_PAIR_PIPE=0 \
  ./qwen-compute generate ../direct-matmul-dec06/cpp/pkg9 --prompt 你好 --steps 4
```

[原始逐轮数据、原始轨迹与汇总](../results/compute-split-dec07/) · [运行与校验脚本](../tools/compute_split_board.py) · [争用对照](../tools/compute_memory_control.py) · [读图和统计脚本](../tools/compute_split_summary.py) · [逐条命令日志](compute-split-commands.md)。在 Windows 运行 `python tools/compute_split_summary.py results/compute-split-dec07` 可从原始记录重建汇总和图片。模式记作 `计算线程数:流水[:big或one][:dual]`；0 线程代表沿用原内核，未提供 dual 表示 hybrid。
