# 从 DeepInfer 的调度到 RK3576 的形状选择

阅读对象是本机 DeepInfer（origin 为 OGpig/DeepInfer，提交 `68f0edb`）；对照的是本项目 `76e1798` 的单板、单请求、贪心 Qwen 路径。没有在 RK3576 上运行 DeepInfer；其开源运行时面向 SM100 / Ascend 950。主仓已有 DeepInfer 全景精读，本篇只补实际调用链、迁移边界和板上反例。

## 两层调度，不是一种并行

| 层次 | 实际代码与行为 | 对单板的含义 |
|---|---|---|
| 选请求、选阶段 | [LLMEngine.step](https://github.com/OGpig/DeepInfer/blob/68f0edb/deepinfer/engine/llm_engine.py#L889) 调 C++ [Scheduler](https://github.com/OGpig/DeepInfer/blob/68f0edb/csrc/engine/scheduler.hpp#L320)。PROMPT/COMPLETION 专职；NORMAL 的一次 step 全组同做 prefill 或 decode。由等待队列、KV 水位及 ALL/ANY 尝试点投票，不能接纳时可回到 decode。 | 两个 NPU 核不是两个 DP rank。单个请求是先 prefill 再 decode，不需要投票、跨机路由或抢占。 |
| 给 prefill 分块 | [_schedule_prefill](https://github.com/OGpig/DeepInfer/blob/68f0edb/csrc/engine/scheduler.hpp#L390) 看队首可调度性、slot/KV 容量、剩余 token 预算、CP 对齐和 checkpoint；已提交但未完成的 token 不能再排一次。 | 区分逻辑行数 q、已有 KV 长度 c、物理行数 M。相同 q、不同 c 的 attention 工作量不同；即使 q 小，RKNN 也未必少算。 |
| 排 decode | [running 队列](https://github.com/OGpig/DeepInfer/blob/68f0edb/csrc/engine/scheduler.hpp#L666) 按已输出长度排序，从短端取；KV 空间不足会选 victim。选完后再按总序列长降序排执行批次。 | 多会话才有选择顺序的问题。先把不同请求的 KV、结束状态和输出归属分开，再谈连续批处理。 |
| 交叠执行与后处理 | [Worker.execute_model_step](https://github.com/OGpig/DeepInfer/blob/68f0edb/deepinfer/worker/worker.py#L90) 先提交本步 forward，再处理上一步结果，再提交本步 sample。ZOS 开启时保存本步状态；读取上步结果前等它的完成事件，最后 flush。重叠请求的 token/长度通过设备侧采样结果及 remap 衔接，而不是猜一个 token。 | 我们在 CPU 对词表 logits 取 argmax，再根据 ID 查 embedding。这是硬依赖：CPU 可以提前准备描述符，却不能提前量化尚未产生的下一层激活，也不能提前执行未知 token 的下一步。 |
| 选可执行形状 | [CudaGraphRunner.select](https://github.com/OGpig/DeepInfer/blob/68f0edb/deepinfer/worker/cuda_graph_runner.py#L144) 对已捕获的 batch size 做 lower_bound，取能覆盖 total_q 的最小档再 replay。 | 能借鉴“有限形状 + 事前选择”，不能把整个 prompt 长度直接代入其规则：我们的长 prompt 用同一物理形状循环多块。也没有移植 CUDA Graph。 |

**开源和生产要分开。** [部署问答](https://github.com/OGpig/DeepInfer/blob/68f0edb/doc/inference_deployment_qa.md#L143) 描述生产 prefill 按时间配额，用拟合的 cost(q,c) 反解分块；在上述开源 C++ 热路径能直接看到的是 token 预算与 checkpoint 等约束，不能说这段代码就是生产时间配额求解器。把小块用来改善多请求尾延迟，与让单请求尽快出首 token，也是两个不同的优化目标。

## 迁移验证：先选物理 M，再加载权重

实验二进制支持 `generate ... --prefill-rows 32|64`。每个新进程只选一个 prefill 形状，没有同时常驻两份 prefill context。原本不传参数就按输入长度 ≤32 选 32，否则选 64；默认行为不变。解码单行通路不变。入口见 [main.cpp](../research/direct-matmul-dec06/cpp/main.cpp)，实际分块见 [Decoder::prefill](../research/direct-matmul-dec06/cpp/decoder.cpp)，上传与 context 复用见 [matmul.cpp](../research/direct-matmul-dec06/cpp/matmul.cpp)。

同一台 RK3576、同一 Qwen W4A8/W8 head/FP32 KV、四个 CPU 大核、hybrid NPU、一个搬运线程；每档相同显式 ID，两形状交替顺序，各 3 次独立进程，不清缓存。数字为就绪到首 ID 的毫秒，中位数 [最小，最大]；不含启动、分词或加载。另行 dump 两步完整词表 logits，不把写文件开销算进延迟。

| 输入 ID | M=32 | M=64 | 读数 |
|---:|---:|---:|---|
| 30 | 320.3 [317.1,325.3] | 364.8 [362.6,366.9] | 一块，32 胜 |
| 64 | 502.7 [499.3,502.8] | 503.0 [496.3,503.5] | 两区间重叠，不分胜负 |
| 65 | 574.9 [565.5,578.2] | 599.4 [595.0,611.4] | 32 胜约 4.1% |
| 96 | 687.3 [685.0,690.4] | 724.1 [720.3,728.7] | 32 胜约 5.1% |
| 229 | 1761.7 [1757.8,1770.4] | 1676.0 [1670.5,1678.1] | 64 胜约 4.9% |

以 96 个 token 为例：NPU 投影的逻辑输入是 [96,896]，M32 做 32+32+32，M64 做 64+32，后者的尾块多数投影仍走物理 64 行。M32 虽将 tile 调用数从 326 提到 470，却更快。229 个 token 则两档名义行槽均为 256，M32 要跑 8 块，M64 只跑 4 块；tile 调用从 1190 降到 614。行槽数不是硬件操作计数：例如融合 QKV 的 m=1 尾块可以走单行 context。结果同时包含输入准备、attention、矩阵运算、释放批 context 及首个词表头，不是纯 NPU GEMM 时间。

五个输入长度，两个形状的两步生成 ID、全词表 FP32 logits 文件 SHA-256、缓存位置及 KV 字节数均一致。不代表所有输入或量化格式均已验证。每档只有三轮，没有估计线上 P95，也没有测 DeepInfer 自身的性能。

## 下一步取舍

1. **单请求优先做形状代价表**：按长度余数、块数、已有 KV 长度测量，在未参与校准的提示上，以 ready→first 验收，另报启动及 HWM。只为明显稳定的区间选档；64 附近这样的平局沿用默认值。不要先为所有形状复制设备权重或宣称已实现动态分块。
2. **解码优先找 CPU 和 NPU 真能并行的工作**：词表头的不同输出 tile 无依赖。[Head::forward](../research/direct-matmul-dec06/cpp/matmul.cpp) 当前先完成两 lane 的 tile，再整体反量化；可以尝试在 tile i 的同步读回后计算该 tile 的 FP32 最大值，与独立 tile 的 NPU 运行重叠。按 FP32 分数而非原始 int32 比较；相等取最小全局 ID，最后合并，dump 模式仍保留全 logits。块数据写完才能消费、消费完才能复用；结束或报错要 drain。用完整 logits/ID、TPOT 和真实 trace 验收，不能拿理论重叠当加速结果。
3. **多会话后再做请求预算**：需要可暂停的 prefill、每请求 KV 所有权、挂起/取消回收。再试“每个时间片只做一个 prompt 块，让已在输出的会话有 decode 机会”，同时看旧请求的 P95 token 间隔、新请求 TTFT 和总吞吐。当前 CLI 一次一请求，不能声称已具备此能力。
4. 不直接迁移 EP/EPLB、跨机 P/D 分离、SWA 有界重放或 DSpark。这里是单板稠密 Qwen，不具备对应的专家路由、分布式节点、SWA/YOCO 状态或训练好的草稿头。

[原始计时与全 logits 校验](../results/deepinfer-shape-dec07/) · [板端复现脚本](../tools/deepinfer_shape_board.py) · [命令日志](deepinfer-shape-commands.md) · [先前 CPU/NPU 逐核时空图](stage-compare-rk3576.md)。实验目录 VM/BOARD 均为各自项目的 `research/deepinfer-shape-dec07`；Windows 实验 ELF 在本工作树 `research/direct-matmul-dec06/cpp/build-local/shape-run`。
