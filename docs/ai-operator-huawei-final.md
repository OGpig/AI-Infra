# 华为 AI 算子技术实习岗终版学习手册

> 目标岗位覆盖 AI 算子开发、模型推理优化、C++/嵌入式性能工程。学习主线是数学公式、张量形状、内存布局、硬件执行、C++ 实现、Linux 观测和板端证据。

## 0. 使用方式

这份手册用于面试前建立 AI 算子知识框架，用当前 RK3576 项目准备项目深挖，并把 RKNN 经验迁移到华为 Ascend/CANN 相关岗位。华为岗位中的具体 API、芯片型号和工具版本以招聘 JD 与现场环境为准。本手册重点整理稳定的算子设计方法和可迁移的系统知识。

## 1. 90 秒项目介绍

> 我在 RK3576 上搭建了 Qwen2.5-0.5B 的自定义端侧推理链路。项目从 Hugging Face Safetensors 权重开始，自己完成模型结构解析、INT8 量化、Native Pack、RKNN MatMul 调用、Attention、KV Cache 和 CPU/NPU 调度。
>
> Qwen 的关键形状是 hidden size 896、FFN 中间维 4864、24 层、14 个 Query Head 和 2 个 KV Head。线性层按照 A[M,K] × B[K,N] 重新组织，权重离线转换成 INT8 和 32×32 Native 布局，运行时通过 mmap 读取，首次上传后让 B 权重常驻 NPU。
>
> CPU 负责 RMSNorm、RoPE、Softmax、SiLU、残差和候选精排，NPU 负责 QKV、Gate、Up、Down、词表头以及可选的 QKᵀ/PV 矩阵乘。Gate 和 Up 输入相同、输出独立，可以分别提交到两个 NPU 核。KV Cache 使用 GQA 和原生布局，Decode 只追加新位置。
>
> 我通过 CPU FP32 参考、应用内部阶段计时、/proc、getrusage、strace 和 RKNPU debugfs 验证正确性和性能。当前 W8A8 Decode 约 63–66 ms/token，RKLLM W8A8 对照约 71 ms/token。量化方面还实测了 GPTQ 和 AWQ 思路迁移到 W8A8 的效果，GPTQ 的合并 PPL 有小幅改善，AWQ 出现局部误差降低而中文 PPL 上升的负结果。
>
> 这个项目让我完整经历了算子实现中的数据布局、量化误差、内存带宽、调度同步和板端验证过程。

项目在 AI 辅助开发模式下完成。我的工作重点是定义问题、设计数据流、修改 C++/Python、安排三端实验、分析日志和核对板测结果。AI 工具用于代码草拟、资料检索和排错建议，最终结论以源码、哈希、逐项校验和板端实测为准。

## 2. 华为 AI 算子岗位能力地图

| 能力方向 | 面试关注点 | 当前项目对应内容 |
|---|---|---|
| 算子数学 | GEMM、卷积、Attention、归一化、量化 | QKV、Gate/Up/Down、QKᵀ、PV、RMSNorm、W8A8 |
| 硬件映射 | 计算单元、片上存储、DMA、布局 | RKNN Native 32×32、NPU Core、A/B/C buffer |
| 性能优化 | Roofline、访存、分块、融合、并行 | 权重常驻、Pack、双核 Gate/Up、KV 复用 |
| 精度控制 | 量化误差、校准、PPL、Top-1 | 对称/非对称、GPTQ、AWQ、混合量化 |
| C++ 工程 | RAII、并发、内存、ABI、构建 | NPU context、线程、buffer 生命周期 |
| 嵌入式系统 | 交叉编译、驱动、DMA、缓存一致性 | VM 交叉编译、开发板部署、RKNPU 驱动 |
| Linux 调试 | proc、perf、strace、gdb、I/O | CPU/NPU/内存/缺页/系统调用定位 |
| 工程验证 | 基线、消融、复现、回归 | RKLLM 对照、逐元素比较、板端日志 |

回答算子问题时，按这个顺序组织：

1. 写出数学公式。
2. 给出输入、权重和输出形状。
3. 说明逻辑布局与物理布局。
4. 说明 CPU 到加速器的数据路径。
5. 指出计算、搬运、同步和归约的位置。
6. 给出瓶颈判断方法。
7. 用真实实验验证结论。
8. 说明精度、内存和代码复杂度代价。

## 3. AI 算子基础

### 3.1 GEMM 和 GEMV

统一写成：

Y = A × B

A 是动态激活，形状 [M,K]。B 是权重，形状 [K,N]。C 是输出，形状 [M,N]。

Decode 常见：

[1,K] × [K,N] → [1,N]

Prefill 常见：

[M,K] × [K,N] → [M,N]

M 增大后，权重访问可以在多个 Token 之间摊薄。Decode 的 M=1 更容易受权重带宽、同步和提交开销限制。

项目例子：

- Gate: [1,896] × [896,4864] → [1,4864]
- Down: [1,4864] × [4864,896] → [1,896]

A、B、C 的工程含义：

| 对象 | 内容 | 生命周期 |
|---|---|---|
| A | 当前 Token 的 INT8 激活 | 每个 Token 更新 |
| B | Pack 中的 INT8 权重 | 首次上传，跨 Token 复用 |
| C | NPU 输出的 INT32 累加结果 | 每次计算产生，随后读回 |

### 3.2 分块矩阵乘

N 维分块表示不同输出列：

Y = concat(Y0, Y1)

历史 Gate/Up 路径：

~~~text
A[M,896] × B0[896,4096] → C0[M,4096]
A[M,896] × B1[896,768]  → C1[M,768]
concat(C0, C1)          → C[M,4864]
~~~

板端实验表明完整 4864 单次提交更快，因此 Gate/Up 的 N 维 4096+768 已经否决，目标方案是单次 4864。旧 Pack 生成器和 runtime 仍保留历史段表，迁移时需要同步修改。

K 维分块表示同一输出的不同归约片段：

Y = X0W0 + X1W1

~~~text
A0[M,4096] × B0[4096,896] → C0[M,896]
A1[M,768]  × B1[768,896]  → C1[M,896]
C = C0 + C1
~~~

N 维恢复使用拼接，K 维恢复使用逐元素累加。

### 3.3 Roofline 思维

算子性能同时受计算能力和内存带宽限制。

算术强度 = 计算操作数 / 访存字节数

当算术强度低时，增加计算核心未必提升速度。Decode 的小 batch MatVec 常见瓶颈是权重读取、A/C 同步、DMA、NPU 提交、CPU 等待和 DDR 竞争。W4/W8 的收益往往来自减少权重字节数。

## 4. Transformer 和 Qwen 数据流

### 4.1 结构参数

| 参数 | 数值 |
|---|---:|
| hidden size | 896 |
| intermediate size | 4864 |
| Transformer layers | 24 |
| Query heads | 14 |
| KV heads | 2 |
| head dim | 64 |
| vocabulary | 151936 |
| RoPE theta | 1e6 |
| RMSNorm epsilon | 1e-6 |
| tied embedding | 是 |

### 4.2 一次请求

~~~text
文本 → tokenizer → Token ID[T] → embedding → Hidden[T,896]
  → 24 层 Transformer
  → Final RMSNorm
  → tied lm_head
  → NPU Tile 粗筛 + BF16 CPU 精排
  → Next Token ID
~~~

每层：

~~~text
RMSNorm
QKV MatMul [T,896] → [T,1152]
拆分 Q/K/V
RoPE
GQA Attention
O Projection
Residual
RMSNorm
Gate / Up
SiLU(Gate) × Up
Down Projection
Residual
~~~

### 4.3 Prefill 和 Decode

| 阶段 | 输入形状 | 特点 |
|---|---|---|
| Prefill | [M,896] | 多 Token 批量处理 |
| Decode | [1,896] | 每次一个 Token，权重带宽和同步占比高 |

项目使用 M64 Prefill context 和 M1 Decode context，让两种 context 共享设备权重。

## 5. HF 到 NPU Pack

### 5.1 Safetensors

HF 文件保存张量名称、dtype、shape、data_offsets 和连续字节。线性层通常以 [out,in] 保存：

~~~text
gate_proj.weight [4864,896]
down_proj.weight [896,4864]
~~~

### 5.2 Pack 生成

~~~text
Safetensors metadata
  ↓
按照 Qwen key 读取 BF16
  ↓
组合 Q/K/V
  ↓
决定物理分段
  ↓
计算 scale / zero point
  ↓
INT8 编码
  ↓
32×32 Native 重排
  ↓
写入 QWPK
~~~

QWPK 包含 PackHeader、PackDesc、policy、INT8 data region 和 scale/correction region。PackDesc 记录 name、n、k、bits、data offset 和 scale offset。

运行时 mmap Pack，建立 segment name 到 descriptor 的索引。首次使用时把 Pack data 复制到 NPU B buffer，随后复用 B。

### 5.3 Pack 的收益和边界

Pack 主要减少在线 BF16 转 INT8、在线 Native 重排、重复权重上传、临时转置和不规则切片。冷启动 I/O 仍受到页缓存、mmap、缺页、预读和文件系统影响。

## 6. 量化

### 6.1 对称 W8A8

权重逐行量化：

sW[r] = max(abs(W[r,:])) / 127

qW[r,j] = round(W[r,j] / sW[r])

激活逐 Token 量化：

sA[t] = max(abs(A[t,:])) / 127

qA[t,j] = round(A[t,j] / sA[t])

NPU 执行 INT8 × INT8 → INT32。CPU 使用 sA × sW 反量化。

### 6.2 非对称量化

q = round(x / s) + z

点积补偿：

Σ((qA-zA)(qW-zW))
= Σ(qAqW) - zWΣqA - zAΣqW + KzAzW

Pack 需要保存 scale、zero point 和 Σ(qW-zW)。非对称量化可能改善偏移分布，代价是补偿和额外 metadata。

### 6.3 GPTQ 迁移

GPTQ 优化层输出误差：

min ||XWᵀ - XW_hatᵀ||²

项目做法：

- 固定 w60 的逐行量化网格
- 使用校准输入构造 H = XᵀX
- 加阻尼后求逆
- 按 128 列分块补偿
- 直接写最终 INT8 code
- 重新计算 correction sum

实测：

| 方案 | 中文 PPL | 英文 PPL | 合并 PPL | Top-1 |
|---|---:|---:|---:|---:|
| w60 | 44.035 | 23.347 | 28.557 | 750/1868 |
| GPTQ | 44.005 | 23.072 | 28.320 | 732/1868 |

GPTQ 合并 PPL 改善约 0.83%，主要来自英文。PPL 和 Top-1 需要同时报告。

### 6.4 AWQ 思路迁移

AWQ 通过激活统计搜索通道缩放：

X' = X / s

W' = W × s

XWᵀ = X'W'ᵀ

结果：

| 方案 | 留出 W8A8 NMSE ×10⁴ | 中文 PPL | 合并 PPL |
|---|---:|---:|---:|
| w60 | 9.405 | 44.035 | 28.557 |
| AWQ-W | 6.799 | 44.381 | 28.472 |
| AWQ-WA | 5.883 | 45.183 | 28.651 |

AWQ-WA 的局部误差下降约 37%，中文 PPL 却上升。原因可能包括浮点校准激活与真实量化激活不同、误差跨层累积、不同层敏感性不同，以及平均 NMSE 与最终词概率目标不同。

## 7. 算子优化

### 7.1 融合

融合可以减少 kernel launch、A 同步、中间结果写回和临时 buffer。QKV 融合有效，因为 Q/K/V 共享输入。Gate/Up 融合实验使 Prefill 从约 3138 ms 增至约 3929 ms，保留独立提交。

### 7.2 双缓冲

理想流水：

~~~text
CPU 准备 A[t+1] ───────────
NPU 计算 A[t]   ───────────
CPU 读取 C[t]   ───────────
~~~

需要两个 A buffer 和两个 C buffer，避免 CPU 与 NPU 争用同一块内存。

### 7.3 多核

适合并行：

- Gate 与 Up
- 词表头 Tile
- Attention 的两个 KV Head
- Prefill 的不同 Token 行

需要谨慎：

- 跨层执行
- Decode 的连续 Token
- Down 的 K 分块
- Q/K/V 小矩阵分别提交

判断原则：

并行收益 > 线程开销 + 同步开销 + DDR 竞争 + 归约开销

### 7.4 CPU/NPU 分工

| CPU | NPU |
|---|---|
| Tokenizer | QKV MatMul |
| Embedding lookup | O Projection |
| RMSNorm | Gate / Up |
| RoPE | Down |
| Softmax | QKᵀ / PV |
| SiLU | lm_head Tile |
| KV 索引与更新 | INT8 MAC |
| Top-K 精排 | INT32 累加 |

## 8. Attention 和 KV Cache

Attention 路径：

~~~text
Q [heads,D]
K [history,kv_heads,D]
QKᵀ
scale
causal mask
softmax
PV
~~~

CPU 适合 RoPE、mask、Softmax 和 KV 索引。NPU 适合 QKᵀ 和 PV。

原生 KV Cache 的收益：

- Prefill 完成一次布局转换
- Decode 只追加新位置
- 减少历史 KV 重打包
- 减少 CPU 搬运和设备上传

原生 KV 常驻表示设备 buffer 在运行时生命周期内复用，历史 K/V 仍需要读取。

Paged KV 使用固定 block 和逻辑到物理的映射，解决多请求碎片、动态扩容、淘汰和前缀共享。模型 KV block 与 Linux 4 KiB 页面属于不同层次。

## 9. Ascend/CANN 概念映射

当前项目使用 RKNN/RKNPU。面试华为时，可以这样映射：

| 通用概念 | 当前项目 | Ascend/CANN 对应思路 |
|---|---|---|
| 设备运行时 | RKNN runtime | ACL / CANN runtime |
| 算子输入输出 | RKNN A/B/C | ACL Tensor / device buffer |
| 计算核心 | RKNPU Core | AI Core |
| 矩阵乘 | Native MatMul | Cube 计算 |
| 向量计算 | CPU/NEON | AI Vector |
| 片上缓存 | NPU 内部 buffer | L1/UB/L2 等片上层次 |
| Host 到 Device | rknn_mem_sync | ACL 内存拷贝和异步 Stream |
| 算子编译 | RKNN MatMul | CANN 算子编译、TBE/Ascend C |
| 模型执行 | 自定义前向 | GE/Runtime 图执行 |
| PyTorch 接入 | 直接读取 HF | torch_npu / MindSpore / ACL |

Ascend AI Core 的稳定抽象：

1. GM 是大容量全局内存，带宽有限。
2. UB/L1/L2 是更近的片上存储，容量较小。
3. Cube 适合矩阵乘。
4. Vector 适合逐元素、归一化、激活和归约。
5. 算子要显式考虑搬运、分块、双缓冲和同步。
6. 优化核心是减少 GM 往返并提高片上复用。

面试迁移回答：

> 我会先把当前 RKNN MatMul 抽象成算子契约，明确 shape、dtype、layout、scale 和同步边界。然后把 Pack 的逻辑布局与物理布局分开，映射到 Ascend 的 Cube/Vector 数据通路。矩阵乘交给 Cube，RMSNorm、RoPE、SiLU 和 Softmax 交给 Vector 或融合算子。最后用 ACL/CANN profiling 记录 GM、UB、Cube、Vector 和 Stream 的时间线，再通过分块、双缓冲和算子融合降低搬运成本。

## 10. C++ 面试重点

### RAII

NPU context、设备内存和 mmap 都需要生命周期管理。资源获取与对象生命周期绑定，异常路径自动释放，明确共享资源所有权。

### 移动语义

大矩阵和 Pack 不适合频繁复制。需要理解左值、右值、移动构造、std::move 和 moved-from 对象的可析构性。

### vector 和连续内存

NPU DMA 依赖连续内存。理解 reserve、resize、data、扩容导致的指针失效以及多线程分区写入。

### 线程和同步

Gate/Up 并行需要独立输出 buffer、独立 context、异常跨线程传播和 join。atomic 适合统计计数器，mutex 适合复杂容器和生命周期操作。

### 内存序和缓存

理解 relaxed、acquire/release、seq_cst、cache line、false sharing、对齐、预取和局部性。

### 编译和链接

~~~bash
aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread \
  src/cpp/main.cpp \
  -Ithird_party/rknn/include \
  -Lthird_party/rknn/lib/aarch64 \
  -lrknnrt \
  -o build/out/bin/llm_bench
~~~

需要能解释预处理、编译、汇编、链接、静态库、动态库、ABI、rpath、符号解析、-g、-O2、-O3 和 -pthread。

## 11. 嵌入式和 Linux 面试重点

### 交叉编译

~~~bash
aarch64-linux-gnu-g++ --version
file build/out/bin/llm_bench
readelf -h build/out/bin/llm_bench
~~~

产物应为 ELF 64-bit ARM aarch64。

### DMA 和缓存一致性

DMA 设备和 CPU 可能拥有不同的缓存视图，需要 cache clean、invalidate、coherent memory 或显式同步 API。项目中的对应接口是：

~~~cpp
rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
~~~

### Linux 调试命令

~~~bash
uname -a
lscpu
free -h
ps -T -p "$PID"
top -H -p "$PID"
pidstat -p "$PID" -t -u -w 1
grep -E 'VmRSS|VmHWM|RssAnon|RssFile|VmLck|Threads' /proc/$PID/status
cat /proc/$PID/smaps_rollup
perf stat -e cycles,instructions,cache-misses,major-faults,minor-faults ./llm_bench
strace -f -ttT -e trace=ioctl,futex,poll,read,mmap -o results/strace.log ./llm_bench
dmesg | grep -i -E 'rknpu|rknn|iommu|dma|fault|oom'
~~~

### 定位首 Token 慢

1. 看 context 创建、B 上传和词表预读。
2. 看 Prefill 的 M、Attention 和 Softmax。
3. 看词表随机缺页。
4. 看 CPU 是否阻塞在 futex 或 ioctl。
5. 看 NPU 频率是否下降。
6. 看 A/C 同步是否占据主要时间。

## 12. 当前项目关键实验

| 问题 | 实验结论 |
|---|---|
| 权重格式 | INT8 Native Pack 减少在线转换和重复上传 |
| Gate/Up 分块 | 单次 4864 快于 4096+768，旧 N 分块应迁移 |
| Gate/Up 并行 | 独立输入输出，适合双核并行 |
| QKV 融合 | 减少 K/V 小矩阵提交和同步 |
| Gate/Up 融合 | 完整 Prefill 变慢，保留独立提交 |
| 词表头 | NPU Tile 粗筛 + BF16 CPU 精排 |
| KV Cache | 原生布局和增量更新减少历史重复打包 |
| Attention | QK/PV 可交给 NPU，Softmax 仍需 CPU 或 Vector |
| NEON | RMSNorm 手写版本未带来收益 |
| 混合量化 | 局部 NMSE 下降不能直接推出端到端 PPL 下降 |
| GPTQ W8A8 | 合并 PPL 小幅改善，Top-1 需要单独关注 |
| AWQ W8A8 | 局部误差下降，中文 PPL 出现负结果 |

## 13. 项目深挖题

### 为什么不用直接调用 RKLLM

RKLLM 适合快速部署和产品验证。当前项目需要研究量化参数、Pack 布局、KV Cache、算子调度和中间张量，因此保留 RKNN runtime，自己掌握 HF 到设备执行之间的中间层。

### 为什么使用 Pack

把量化和 Native 重排移到离线阶段，运行时直接读取设备需要的数据布局，减少首调用准备成本和 Decode 重复搬运。

### Pack 一定减少磁盘 I/O 吗

Pack 主要减少在线转换和设备供数准备。冷启动 I/O 仍受 mmap、页缓存、预读、存储设备和缺页影响。

### 为什么 Gate/Up 可以并行

两者输入相同，权重和输出独立，没有数据依赖。需要分别管理 A/C buffer、context 和异常路径。

### 为什么 Down 不能和 Gate/Up 重叠

Down 依赖 SiLU(Gate) × Up 的结果。

### 为什么 NPU 利用率低

可能来自 Decode M=1、权重带宽、A/C 同步、ioctl/futex 等待、小矩阵提交、DDR 竞争、CPU 后处理或采样窗口过粗。需要用应用 Stats、strace、debugfs 和 perf 共同判断。

### 校准集如何选择

覆盖真实输入分布，包含中文、英文、代码、数字和长上下文。校准集与最终评测集严格分离，数量逐步做 256、2048、8192 Token 消融。

### 如何验证分块正确

N 维逐列拼接，K 维逐元素累加，对照 CPU FP32 reference，检查 INT32 每个元素、max absolute error、错误元素数和最终 Token ID。

### 如何迁移到 Ascend

保留算子契约，重新实现 Tensor shape/dtype、GM/UB 布局、Cube MatMul、Vector 算子、DMA、Stream 同步、CANN profiling 和精度回归。

## 14. 学习路线

### 第一阶段

RAII、移动语义、STL、线程、atomic、虚拟内存、mmap、缺页、gdb、strace、perf、交叉编译。

### 第二阶段

GEMM、GEMV、Conv、Softmax、LayerNorm、RMSNorm、Attention、GQA、KV Cache、INT8、INT4、GPTQ、AWQ、SmoothQuant。

### 第三阶段

CPU cache、NEON、DMA、缓存一致性、NPU 计算阵列、片上内存、Roofline、多核调度和流水。

### 第四阶段

按下面顺序复述项目：

~~~text
RKLLM 局限
→ Qwen 结构
→ HF 权重
→ INT8 Pack
→ A/B/C
→ 分块
→ CPU/NPU
→ KV Cache
→ 量化实验
→ 板端指标
→ 下一步
~~~

## 15. 当前边界

当前工程已经覆盖 HF 权重读取、自定义 INT8 Pack、RKNN MatMul、Prefill/Decode 分档、双核 Gate/Up、词表头粗筛、原生 KV、NPU Attention 和 GPTQ/AWQ 思路迁移。

仍需继续验证：

- Gate/Up 单次 4864 Pack 迁移后的完整端到端回归
- 更大校准集 GPTQ
- 多请求前缀共享
- 完整服务化调度
- 任意 HF 架构适配
- Ascend/CANN 实机算子开发

## 16. 源码和证据入口

| 主题 | 文件 |
|---|---|
| 主程序 | src/cpp/main.cpp |
| Qwen 前向 | src/cpp/model/qwen.hpp |
| NPU MatMul | src/cpp/npu/backend.hpp |
| Attention | src/cpp/npu/attention.hpp |
| KV Cache | src/cpp/model/kv_attention.hpp |
| Pack 格式 | src/cpp/npu/pack_format.hpp |
| 量化器 | src/cpp/quantize.cpp |
| W8A8 迁移 | tools/int8_eval/w8_transfer.py |
| GPTQ/AWQ 结果 | docs/w8-transfer.md |
| RKLLM 对照 | docs/resident-vs-rk8.md |
| Attention 实验 | docs/attention-npu.md |
| KV 实验 | docs/resident-kv.md |
| 长上下文 | docs/long-context-memory.md |
| 命令台账 | docs/commands.md |

## 17. 最后检查清单

### 算子

- [ ] 能写出输入输出形状
- [ ] 能解释 A/B/C
- [ ] 能区分 N 分块和 K 分块
- [ ] 能估算算术强度
- [ ] 能说明数据搬运路径

### 量化

- [ ] 能解释 scale 和 zero point
- [ ] 能展开非对称点积补偿
- [ ] 能说明 GPTQ 和 AWQ 的目标
- [ ] 能解释局部误差与 PPL 不一致
- [ ] 能设计校准集和留出集

### C++ 和嵌入式

- [ ] 能解释 RAII 和移动语义
- [ ] 能处理线程异常和资源释放
- [ ] 能解释 atomic 与 mutex
- [ ] 能说明 DMA 和缓存一致性
- [ ] 能使用 proc、perf、strace 和 gdb
