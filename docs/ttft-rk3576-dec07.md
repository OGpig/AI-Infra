# RK3576：Qwen2.5-0.5B 的首 token 花在哪里？

**短提示先修 prefill 资源回收，长提示先修 CPU attention。** 同一块板上，完整 ChatML 的“你好”由 533 降到 421 ms；同样 229 个输入 ID 由 4.14 降到 3.33 s，仍慢于官方的 2.29 s。没有改量化、模型包、KV 精度、采样策略或单个点积的浮点累加顺序。

## 对照口径

- 基线 `base` 来自仓库 `4752d23` 的 C++ 直连路径，加时间戳；最终版 `service` 在同一基线上修改。`rk` 是本仓库 C++ 驱动调用官方 RKLLM。自研用 `pkg9`（W4A8 主干、W8 头、FP32 KV），官方用 `qwen2.5-0.5b_w4a16.rkllm`。比较的是部署路径，不是相同精度算子的速度，也不是两模型输出质量对比。
- 每个测点启动新进程、只出 1 token，轮换程序顺序；无同进程预热，未主动清页缓存或锁频。CPU 策略读数为 `performance`、NPU 为 `rknpu_ondemand`。板上内核 6.1.115-rt16；未控制温度及其他系统任务。以下给跨轮中位数，小样本不作总体结论。
- **模型就绪 TTFT**（原始字段 `warm_ms`）：自研自加载完模型、已取得输入 IDs 至 greedy 选出首 ID；官方从正式 `rkllm_run` 前至首个 `RKLLM_RUN_NORMAL` 回调。两者都不计 CLI 写 JSON。文本模式的 tokenizer 所在边界不同，因此另跑完全相同的原始 ID，绕过分词。**启动至首 token**（`launch_ms`）从父进程启动子进程前开始，含模型加载，对两边也都含分词（如有）。它不是清缓存的冷启动，也不是网络流式响应时间。
- 原 README 中的约 168 ms 有依据：[历史 JSON](../results/qwen05b_w4a16_p1_short.json)。原部署 `llm_bench` 用用户消息模板、默认预热、最多生成 64 token，本次三次复跑 **159 / 160 / 162 ms**。其 `--prompt-tokens 30` 只是调用者填入的吞吐分母，不会改变文本；按仓库 tokenizer 将实际模板编码是 **9 IDs**。自研默认另加完整 system 消息，共 **30 IDs**。不能拿这两种口径相除当同输入加速比；也没有证据把历史差异全归于模板。板上既有自研二进制对“你好”单次报告约 600 ms，和源码重编的调用计数不同，故没有作为优化前的受控基线。

## 首 token 实测

| 输入（同一行两路径一致） | 各程序次数 | RKLLM | 自研基线 | 自研最终 | 自研耗时降幅 |
|---|---:|---:|---:|---:|---:|
| 旧模板“你好”，直接传 9 IDs | 3 | 293 ms | 441 ms | 366 ms | 17% |
| “你好”，完整 30-token ChatML，文本 | 5 | 441 ms | 533 ms | 421 ms | 21% |
| 同上，直接传 30 IDs | 3 | 439 ms | 547 ms | 413 ms | 25% |
| 完整模板 + 重复“你好，”构造的 229 IDs | 3 | 2.293 s | 4.141 s | 3.329 s | 20% |

30-token 文本范围分别为 **425–720 / 530–637 / 389–427 ms**（官方 / 基线 / 最终）；3 组相同 9 IDs 的官方结果分散在 **169–432 ms**。229 IDs 范围分别为 **2.22–2.32 / 4.14–4.23 / 3.24–3.39 s**。30-token 文本启动至首 token 分别为 **3.96 / 4.25 / 3.74 s**。短提示中位数接近官方，不代表整体超过官方，尤其是 9 和 229 IDs。

## Linux 证据与修复

| 模型就绪窗口指标，中位数 | 30-token 文本：RK / 基线 / 最终 | 229 IDs：RK / 基线 / 最终 |
|---|---|---|
| 进程 CPU，100% = 一个逻辑核 | 93% / 86% / 122% | 84% / 94% / 154% |
| 进程 RSS 窗口采样最大值，MiB | 742 / 622 / 572 | 747 / 622 / 622 |
| 进程自启动至首 token 的 HWM，MiB | 982 / 622 / 576 | 982 / 622 / 622 |
| eMMC 整设备读扇区（512 B） | 112 / 0 / 0 | 0 / 256 / 0 |
| 进程 major faults | 0 / 0 / 0 | 2 / 0 / 0 |
| NPU debugfs 两核平均读数（Core0, Core1） | (1.5, 0) / (0.15, 0) / (0, 0)% | (10.7, 0) / (3.8, 0) / (4.2, 0)% |

- **短提示：prefill 完了，内核还在忙着释放 NPU context。** 基线 533 ms 中，模型就绪至 prefill 数学结束约 324 ms，同步销毁约 **188 ms**，词表头到首 ID 约 21 ms。独立 `strace -f -tt -T` 中，数学结束到回收结束之间出现 [864 次 ioctl、720 次 munmap、720 次 close](../results/ttft-dec07-strace.json)。这些不是读模型文件；对照 [Context 析构](../research/direct-matmul-dec06/cpp/matmul.cpp)，是逐块释放 A/B/C 和 matmul context 的调用路径。没有用 strace 下的耗时做性能对比。
- **短提示改法**：输入不超 32 token 时使用 M=32 的 NPU 矩阵，而不是补到 64 行；每块只在最后一次用完、同步好 C 后交给单个后台线程回收，保留 decode 的 context，在首 token 前 join。单开异步回收、保留 M=64 的消融为 **529 → 501 ms**。最终版末尾等待 **188 → 约 1 ms**，但前面的含计算和重叠回收的窗口 **324 → 403 ms**；不是省了 187 ms 的计算，也不是把工作欠到第二个 token。代价是占用更多 CPU。
- **长提示：主要热点换成 CPU 因果注意力。** 229 IDs 分成 64+64+64+37。四块合计，基线 attention **2.336 s**，MLP **1.320 s**。只把短提示的回收策略外推，反而 **4.187 → 4.366 s**，所以最终长路径仍串行回收。对已写好 K/V 的块，仅当历史加本块达到 96 个位置且本块至少 8 行时，用 OpenMP 4 线程按 query 行分工；每行只读自己的因果前缀。attention 降到 **1.343 s**，MLP 反而升到 **1.498 s**，整条路径净省 **0.812 s**，不是每个阶段都变快。这里的阶段耗时是四块合计的墙钟时间；MLP 包含投影、激活及拷贝，不全是 NPU 时间。
- **I/O 与内存怎么判断**：[采样器](../tools/ttft_board.py) 约每 15 ms 读 `/proc/PID/status`、`/sys/kernel/debug/rknpu/load`、`/sys/block/mmcblk0/stat`；[相位标记](../tools/ttft_phase.hpp) 用 `CLOCK_MONOTONIC` 对应的 Linux steady clock 和 `getrusage` 记录 user/sys CPU、缺页和 HWM。CPU 含进程内线程，官方含其采样线程，不含父进程；RSS 不等于全部设备内存。板上没有可用的进程级 `/proc/self/io`，扇区数是两次窗口内采样的**整机差值**。正常缓存下，没有持续大规模读盘或换页解释耗时；不能排除个别轮次的缺页（30 IDs 基线组中位 19 次 major faults，约 0.92 MiB 整机读）、启动 I/O 或 DRAM 带宽瓶颈。
- **NPU 怎么判断**：debugfs 是驱动统计窗口，不是该进程的硬件计数器；短请求即使发生了大量 matmul 调用，也能采到 0%。板上未有可用的 `perf` 供本次采样。不能据此声称 NPU 没在工作，也不能分辨片上计算/访存占比。上述归因来自相位、系统调用、可控代码改动和端到端对照，不来自一张负载截图。

## 正确性、复测和下一步

[逐步 logits 检查](../tools/ttft_check_logits.py) 对 1 / 30 / 65 / 229 个输入 token 比较基线与最终版，每一步都校验完整 FP32 词表 logits 的 NPY SHA-256、生成 ID、KV 字节数和位置数，覆盖首 token 与后续 decode；[四例均一致](../results/ttft-dec07-logits.jsonl)。不表示自研与官方 W4A16 数值等价，也不是质量评测。

板上独立目录 `/userdata/ai-infra/research/ttft-dec07`，原部署与模型未替换。最终 ELF 名为 `service`（一次性 CLI，不是驻留服务），SHA-256 为 `300fab2e411064259bdd3436e0bb06c6c013c680d3e03f309dcd385d35e07c26`。Windows 副本在本工作树的 `research/direct-matmul-dec06/cpp/build-local/qwen-run-ttft`。以下在板上运行，输出文件须用新名字：

```sh
cd /userdata/ai-infra/research/ttft-dec07
TTFT_PHASES=1 QWEN_PROFILE=1 ./service generate ../direct-matmul-dec06/cpp/pkg9 --prompt 你好 --steps 1
python3 ttft_board.py --programs rk,base,service --rounds 5 --out rerun.jsonl
python3 ttft_check_logits.py
```

[逐条命令（WIN / VM / BOARD）](ttft-rk3576-dec07-commands.md)；[30-token 文本原始采样](../results/ttft-dec07-short-final.jsonl)、[30 IDs](../results/ttft-dec07-short-final-ids.jsonl)、[9 IDs](../results/ttft-dec07-legacy-ids.jsonl)、[229 IDs](../results/ttft-dec07-long-final.jsonl)、[原部署复跑](../results/ttft-dec07-legacy-text.jsonl)、[仅做异步回收](../results/ttft-first-request.jsonl)、[长输入回收反例](../results/ttft-dec07-long-ablation.jsonl)。JSONL 每条保留完整 argv、结果及采样（原部署复跑只保留其原生 JSON）。旧版官方驱动在传 ID 时 JSON 里的 `user_prompt` 仍是默认占位文本；输入以同条记录的 `argv --ids` 为准，提交版已修正此元数据。

下一轮先拆解长提示 **1.50 s 的 MLP 与 1.34 s 的 attention**。其中 SiLU 约 0.61 s，已经包含在 MLP 内；可先测 CPU SiLU 向量化和连续 KV 布局，每次只改一个变量，并同时看 TTFT、logits 和 RSS。要评价常驻在线服务，则另做模型加载一次、多请求隔离与延迟分位数测试，不外推上述单请求数据。
