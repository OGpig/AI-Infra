# Qwen2.5-0.5B 在 RK3576 上的自研推理项目

## 一句话介绍

这是一个面向 RK3576 端侧 NPU 的推理工程。项目在 AI 辅助开发模式下，从 Hugging Face 的 Qwen2.5-0.5B-Instruct 权重出发，建立了可检查的 C++ CPU 参考路径、可替换的量化与打包流程、基于 RKNN `rknn_matmul` 的 NPU 线性层执行路径，以及板端性能和质量评估工具。

官方 RKLLM 作为同板基线，用来校准延迟、吞吐、内存和质量。自研路线把量化粒度、权重布局、KV Cache、Prefill/Decode 调度和观测点展开，让每一层数据都能追踪到来源、形状、字节布局和执行阶段。

当前主对照采用 `results/fieldbook/summary.csv` 的 pass2 记录。输入为 103 个 token，生成阶段取 24 个 token 左右。这里的初始化时间包含进程创建、模型映射、设备上下文准备和权重预热，Prefill 指就绪后的完整提示词处理，Decode 指后续 token 的平均间隔。

| 路径 | 初始化 | Prefill | 后续每 token | 解码速度 | 峰值 RSS |
|---|---:|---:|---:|---:|---:|
| 自研 W8A8，M64/M1 | 3.42 s | 849.5 ms | 63.44 ms | 15.76 tok/s | 894.9 MiB |
| RKLLM W8A8 | 4.67 s | 1463.8 ms | 71.01 ms | 14.08 tok/s | 1141.0 MiB |
| 自研 plain resident | 3.43 s | 856.2 ms | 69.65 ms | 14.36 tok/s | 约 895 MiB |

这组结果来自同一板端环境和同一输入口径。它展示了自研 W8A8 在当前配置下的 Prefill、Decode 和内存表现，plain 记录用于隔离 strace 等诊断影响。自研链路同时保留量化、布局和调度的研究自由度，初始化阶段的上下文创建与权重预热仍是下一轮优化重点。

详细的设计推导、源码路径、分块消融和指标边界见[项目深度说明](project-deep-dive.md)。

---

## 1. 为什么做这个项目

### 1.1 RKLLM已经解决了交付，研究需要打开中间层

RKLLM把模型转换、权重压缩、图编译、NPU执行和生成接口封装成一条成熟路径。对于产品交付，它提供了稳定的起点。对于端侧 AI Infra 研究，最需要观察的几层被封装在工具链内部，包括以下内容。

| 研究问题 | RKLLM调用方能观察到的内容 | 自研项目展开的内容 |
|---|---|---|
| 量化 | 给定位宽和量化配置后的模型 | per-tensor、per-row、分组量化、SmoothQuant、W4/W8 与激活量化的独立策略 |
| 权重布局 | 转换完成后的模型文件 | HF 张量如何切 tile、如何重排、如何对齐、如何传入 NPU |
| 执行调度 | 整体推理耗时和回调 | 每个矩阵乘的 A/B/C、同步、调用次数、CPU 算子和阶段时间 |
| KV 管理 | 运行时内部维护 | Cache 的形状、精度、分页、扩容、原生布局和增量写入 |
| 性能诊断 | 端到端指标 | `/proc`、debugfs、`strace`、微基准、时间线和分阶段采样 |

项目的核心问题可以表述成一句话。

> 如果从 HF 张量开始，自己掌握量化、打包和调度，能否在 RK3576 上建立一条可逐层验证、可替换算法、可解释性能的推理路径？

这个问题比单纯追求一个更快的二进制更适合 AI Infra 研究，因为每项改动都能对应到一个可测量的环节。量化算法改变误差分布，Pack 改变内存访问，Prefill 批大小改变调用摊销，Decode 形状改变尾延迟，KV 布局改变长上下文访存。

### 1.2 项目的目标分成三层

1. **可验证**。先让 HF、CPU 参考、NPU 整数结果和输出 token 有逐层对拍关系。
2. **可替换**。量化器、权重布局、KV 精度和调度参数都由项目代码控制。
3. **可测量**。每个优化都用同一 prompt、同一 token、同一板端环境比较 TTFT、TPOT、RSS、CPU、NPU 和质量。

最终形成的能力不是某个固定模型的转换脚本，而是一套从模型结构分析、量化实验、硬件接口验证到板端性能定位的方法。

---

## 2. 先从 Qwen0.5B 的结构出发

### 2.1 结构参数决定了数据流

本项目使用 Qwen2.5-0.5B-Instruct。模型名中的 0.5B 指参数规模，真正决定端侧数据流的是下面这些结构参数。

| 参数 | 数值 | 对推理的影响 |
|---|---:|---|
| Transformer 层数 `L` | 24 | 每个 token 要重复 24 次注意力和 FFN |
| 隐藏维 `H` | 896 | 残差流、RMSNorm、Q/O 输入输出宽度 |
| FFN 中间维 `I` | 4864 | gate/up 的输出宽度，down 的输入宽度 |
| 查询头数 | 14 | Q 的形状为 `[14,64]` |
| KV 头数 | 2 | K/V 的形状为 `[2,64]` |
| 单头维度 `D` | 64 | 注意力点积长度，缩放因子为 `sqrt(64)=8` |
| GQA 分组比 | 7 | 每个 KV 头服务 7 个 Q 头 |
| 词表大小 `V` | 151936 | lm_head 每次输出 151936 个候选分数 |
| RoPE 基频 | `1e6` | 位置编码角度的计算参数 |
| 最大位置 | 32768 | KV Cache 的位置上限配置 |
| RMSNorm epsilon | `1e-6` | 归一化的数值稳定项 |
| 词嵌入共享 | true | embedding 和 lm_head 复用同一张 `[151936,896]` 表 |

每层线性层的权重形状如下。

| 线性层 | HF 形状 `[输出, 输入]` | NPU矩阵乘形状 |
|---|---|---|
| `q_proj`、`o_proj` | `[896,896]` | `A[M,896] × B[896,896]` |
| `k_proj`、`v_proj` | `[128,896]` | `A[M,896] × B[896,128]` |
| `gate_proj`、`up_proj` | `[4864,896]` | `A[M,896] × B[896,4864]` |
| `down_proj` | `[896,4864]` | `A[M,4864] × B[4864,896]` |

Qwen 在 HF 中把权重保存为 PyTorch 线性层习惯的 `[输出维, 输入维]`。RKNN 矩阵乘接口以 `A[M,K] × B[K,N]` 为执行视角，因此转换阶段要完成一次维度解释和布局重排。这个转换是理解整个 Pack 的入口。

### 2.2 一次请求的完整数据流

```text
文本
  ↓ tokenizer + ChatML 模板
input_ids [T]
  ↓ embedding 查表
x [T, 896]
  ↓ 24 层 Transformer
每一层：
  RMSNorm                         [T,896]
  QKV 投影                        [T,1152] → Q[T,896] + K[T,128] + V[T,128]
  RoPE                            Q/K 按位置旋转
  GQA Attention                   [T,896]
  O 投影 + 残差                    [T,896]
  RMSNorm                         [T,896]
  gate、up 投影                    [T,4864] + [T,4864]
  SiLU(gate) ⊙ up                 [T,4864]
  down 投影 + 残差                 [T,896]
  ↓
最后一层 RMSNorm                  [896]
  ↓ lm_head                       [151936]
argmax / 候选精排
  ↓
next_id
```

`input_ids` 是整数下标。一个 token 只有通过 embedding 查表才变成 `[896]` 的连续向量。Prefill 阶段一次处理 prompt 的多行，Decode 阶段每次只处理刚生成的一个 token，并把新位置的 K/V 写入已有 Cache。

### 2.3 CPU与NPU的职责边界

| 阶段 | 处理者 | 数据规模与原因 |
|---|---|---|
| tokenizer、模板、ID管理 | CPU | 字符串和离散状态，适合通用控制流 |
| embedding 查表 | CPU | 每次只取若干行，按 ID 访问共享表 |
| q/k/v/o、gate/up/down、lm_head | NPU | 参数量最大，适合矩阵乘和连续 DMA |
| RMSNorm、RoPE、softmax、SiLU、残差 | CPU | 逐元素或短向量算子，调用 NPU 的固定开销占比高 |
| KV 写入、位置索引和 Cache 管理 | CPU | 有序更新、分页和边界判断频繁 |
| 反量化、偏置、候选合并、argmax | CPU | 需要融合多个 tile 的结果和保留浮点精度 |

一次 `rknn_matmul` 的数据路径可以写成：

```text
A: CPU 生成的 INT8 激活
  → memcpy 到 NPU 输入缓冲
  → sync TO_DEVICE
  → rknn_matmul_run
  → sync FROM_DEVICE
C: INT32 累加结果
  → CPU 乘 sA[row] × sW[col]
  → 加 bias
  → 得到 FP32 激活
```

当前实现把大矩阵交给 NPU，把短向量和非线性留在 CPU。这个边界来自实测成本模型。短上下文的 QKᵀ/PV 如果拆成大量 NPU 调用，固定调用成本约为 `672 × 70 μs ≈ 47 ms`，CPU 版本更合适。上下文长度增长到约 470 token 以后，attention 搬入 NPU 才有机会覆盖调用成本，这也是长上下文实验的切换点。

---

## 3. HF 权重如何变成自定义 Pack

### 3.1 HF原始文件的优势和运行时成本

HF 目录中最核心的文件是 `model.safetensors`。它由张量目录和连续数据区组成，张量名、形状、dtype、字节起止位置都在头部描述。它适合跨框架交换、按张量 mmap 和通用加载。

原始 BF16 权重保留了完整精度和通用布局。运行时要额外完成三类工作。

1. 将 PyTorch 形状解释成 NPU 的 `K×N` 视角。
2. 把 BF16 权重按选定量化规则转成 INT8 或 INT4。
3. 按 NPU 原生块布局重排，并在每次首次使用时创建设备上下文、上传权重。

因此，HF 文件本身强调通用性，Pack 文件强调执行路径的连续性和确定性。两者各有明确设计目标。

### 3.2 当前Pack的组织方式

当前 W8A8 主线 Pack 的核心内容如下。

| Pack 区段 | 内容 | 访问者 |
|---|---|---|
| `manifest` | 格式版本、层数、H/I、头数、eps、theta、eos 等 | 运行时校验 |
| 线性层权重段 | INT8 权重和每输出行的 scale，按 tile 保存 | NPU B 缓冲 |
| bias 段 | q/k/v 的 FP32 偏置 | CPU 后处理 |
| norm 段 | RMSNorm 的 FP32 增益 | CPU |
| embedding | `[151936,896]` BF16，共享 mmap 只读访问 | CPU 查表 |
| head tile | 词表头 INT8 块和 scale | NPU 粗筛 |
| 原始词表 | BF16 行，用于候选精排 | CPU |

线性权重按输出行保存 scale。对一行权重 `W[row,:]`，量化公式为：

```text
sW[row] = max(abs(W[row,:])) / 127
qW[row,k] = clamp(round(W[row,k] / sW[row]), -127, 127)
W[row,k] ≈ qW[row,k] × sW[row]
```

激活在每次矩阵乘前按输入行取得自己的 scale。

```text
sA[r] = max(abs(A[r,:])) / 127
qA[r,k] = clamp(round(A[r,k] / sA[r]), -127, 127)
C[r,j] = sum(qA[r,k] × qW[j,k])
Y[r,j] = C[r,j] × sA[r] × sW[j] + bias[j]
```

这样一批 Prefill 行可以各自保持激活尺度，NPU 只负责整数点积，CPU 负责逐行反量化。每行 scale 增加了少量元数据，却显著降低了不同 token 之间共享一个 scale 带来的离群值压缩。

### 3.3 为什么要按32×32重排

NPU 的原生布局按 32×32 子块组织。一个 tile 先遍历行块，再遍历列块，块内按行优先存储。INT4 路径中，每个字节携带两个 4-bit 值。W8A8 路径沿用相同的 tile 思想，字节改为一个 INT8 值。

```text
for row_block in tile:
  for col_block in tile:
    for r in 0..31:
      for c in 0..31:
        write(qW[row_block+r, col_block+c])
```

这种布局的工程价值有三点。

1. 设备侧读取顺序与计算 tile 对齐，减少运行时 transpose 和临时缓冲。
2. tile 内地址连续，便于 DMA 和 cache line 访问。
3. 每个段有明确的 `row_offset、col_offset、n、k、scale_offset`，便于定位错误和独立替换量化算法。

Pack 由此提高了数据读取的确定性。端到端速度的提升来自一组协同变化，包括离线量化、常驻设备权重、减少重复 memcpy、NPU 原生布局和批量 Prefill。单纯把文件从 safetensors 改成另一个后缀，无法单独带来同等收益。

### 3.4 分块的三种含义

项目中有三类分块，它们解决不同问题。

#### M方向分块：不同 token 行

103 个 prompt token 采用 `64+39` 两个块。每个块形状为 `[M,896]`，位置编号继续使用全局位置。尾块只处理 39 行，因果 attention 只读到每一行自己的前缀。

```text
Prefill 输入
  [64,896]  → 24 层 → 写 KV[0:64]
  [39,896]  → 24 层 → 写 KV[64:103]
```

M 越大，权重读取和 NPU 调用可以在更多 token 间摊薄。当前 M64/M1 分档把 Prefill 和 Decode 分开，Prefill 使用 M64，Decode 使用 M1。

#### N方向分块：不同输出通道

gate/up 的输出维是 4864。历史实现拆成 `4096+768`，得到两个列方向结果，再拼接为 `[M,4864]`。

```text
same A[M,896]
  ├─ B[:,0:4096]  → C0[M,4096]
  └─ B[:,4096:4864] → C1[M,768]
concat(C0, C1, axis=1) → C[M,4864]
```

早期选择这种拆法是为了沿用统一的段表和缓冲区管理。板端微基准随后证明完整 4864 单次提交更快，因此 Gate/Up 的 N 维 4096+768 已经否决。当前默认实现仍需同步 Pack 段表和 runtime key，目标形态是直接计算 `[M,4864]`。

#### K方向分块：同一输出的部分和

down 的输入维是 4864。它拆成 `K=4096` 和 `K=768` 两段。两段各自生成 `[M,896]`，反量化到同一浮点单位后逐元素相加。

```text
A[:,0:4096] × B[0:4096,:]       → P0[M,896]
A[:,4096:4864] × B[4096:4864,:] → P1[M,896]
Y = P0 + P1 + bias
```

这里的恢复规则是“按元素加和”，因为两个 tile 表示同一个输出向量在不同 K 区间的部分和。N 方向的恢复规则是“按列拼接”。区分这两类规则，是保证分块矩阵乘正确的关键。

### 3.5 词表头的特殊处理

embedding 与 lm_head 共享 `[151936,896]` 表。每个生成 token 都要用最后一行 hidden 与 151936 行表做点积，词表头因此成为独立的大矩阵乘。

当前把词表按 4096 行切成 38 个块，其中 37 个完整块和一个 384 行尾块。NPU 先用 INT8 版本粗筛候选，CPU 再用 BF16 原表对候选精排。这样同时保留了 NPU 的连续扫描和 BF16 的候选精度。

这项改动的定位证据很清楚。早期逐元素 CPU 词表头占单 token 55%～75% 的时间，改成 NPU 粗筛后，直连路径 decode 从 2.52 tok/s 提升到 7.43 tok/s。随后再叠加权重常驻和 Prefill 批处理，主线达到 14.72 tok/s。

---

## 4. 调度是如何逐步形成的

### 4.1 第一阶段：先建立能对拍的CPU路径

项目先用 CPU 实现 embedding、RMSNorm、RoPE、GQA attention、SwiGLU、KV 和 greedy decode。这个版本的意义是提供一个逐层参考。

当输出出现分叉时，定位顺序固定为：

1. tokenizer 是否生成相同 ID。
2. embedding 行地址是否为 `id × 896 × sizeof(dtype)`。
3. 第一层 q/k/v 的输入、权重和输出是否一致。
4. 分块边界、scale、反量化和 bias 是否一致。
5. 最后一层 hidden 是否一致。
6. lm_head 粗筛和精排是否改变候选顺序。

这个顺序把字符串、模型数学、设备布局和选词问题分开，每次只处理一个误差源。

### 4.2 第二阶段：把线性层交给NPU

最初的直连 W4A8 路径把 q/k/v/o、gate/up/down 放入 `rknn_matmul`。首轮板测为 TTFT 6727 ms、decode 2.23 tok/s、RSS 457 MiB。数值自检中 168 个投影、304128 个 INT32 输出与导出参考逐一相等，证明 NPU 读到的布局和整数累加是正确的。

这一步也暴露了性能瓶颈。每次 tile 调用都重复上传权重，CPU 词表头逐元素扫描，Prefill 逐 token 处理。NPU 已经执行矩阵乘，整条链路仍然由数据搬运和 CPU 后处理主导。

### 4.3 第三阶段：词表头上NPU

词表头拆为 4096 行块后，NPU 扫描 INT8 版本，CPU 维护 Top-K 并用 BF16 精排。粗筛与精排分开，保持了候选质量和设备吞吐之间的平衡。

| 改动 | decode 速度 |
|---|---:|
| CPU 逐元素词表头 | 2.52 tok/s |
| NPU 词表头粗筛 | 7.43 tok/s |

### 4.4 第四阶段：权重常驻

每个 tile 建立持久 NPU context，加载时上传 B，后续只更新 A 并读取 C。这个改动把重复工作从每 token 迁移到模型初始化阶段。结合 Pack 的离线量化，单 token 的重复权重搬运从约 110 MB 级别降到一次性上传。

实测 decode 从 7.43 tok/s 继续提升到约 12.4 tok/s，RSS 增至约 619 MiB。常驻权重占用了更多内存，换来了稳定的每 token 时间。

### 4.5 第五阶段：Prefill批处理与Decode分档

Prefill 的所有输入 token 已经提前可知，线性层可以把多行合并为一次矩阵乘。Decode 的下一行要等待上一个 token，因此适合 M1。

旧实现使用一个固定 M 时，M32 能降低首 token 等待，却会让 Decode 携带无效行的计算。最终采用两个固定形状 context，共享同一份设备 B 和 scale，分别保存 M64 的 A/C 与 M1 的 A/C。

```text
Prefill  M64  ─┐
               ├─ 共享设备权重 B 和 scale
Decode   M1   ─┘
```

103 个输入因此被拆成 64+39 两次提交，后续 23 个生成 token 每次只提交一行。这个分档是当前最关键的调度设计之一。

### 4.6 第六阶段：对并发、融合和双缓冲做取舍

项目对几个直觉上有吸引力的策略做过实测。

| 策略 | 观测 | 当前决定 |
|---|---|---|
| attention 8线程 | 254→584 ms/chunk，线程和带宽成本超过收益 | 保留串行和向量化快路径 |
| CPU/NPU 双缓冲 | TTFT 578～585→670～679 ms | 同步提交更合适，后续优先做更大粒度的独立任务 |
| qkv 融合 | 调用数 3→1，输出逐字一致，整体耗时近中性 | 保留结构简化 |
| gate/up 大融合 | 拷贝和 tile 效率抵消收益 | 保留分开投影与可控并行 |
| attention 搬 NPU | 短上下文固定调用成本高 | 以长上下文阈值实验决定 |

这些实验体现了一个调度原则。

> 先画数据依赖，再看任务粒度，最后用板端时间线确认是否真的形成重叠。

层内主链是 `Norm → QKV → RoPE/KV → Attention → O → Norm → gate/up → SiLU → down`。真正可并行的地方集中在同一输入上的 gate/up、词表不同块和独立请求。把所有函数都套上线程，会增加唤醒、同步和内存带宽压力。

---

## 5. KV Cache与长上下文的工程考量

每层每个位置保存 K 和 V。Qwen 的 KV 维度是 `2×64=128`，24 层、FP32 时每个位置的字节量为：

```text
24 层 × 2（K/V）× 128 × 4 bytes = 24,576 bytes
```

32768 个位置的理论容量约 768 MiB。单次 103 输入、24 输出只需要保留 126 个有效位置，约 2.95 MiB。当前运行时按有效长度分配，另保留完整容量模式用于对照。

Cache 的行布局为 `[position, kv_head, head_dim]`。追加一个 token 时，Q 只使用当前位置，K/V 写入当前行，attention 读取 `0..position` 的历史行。GQA 通过 `q_head / 7` 找到共享的 KV 头。

INT8 KV 可以把容量从约 86 MB 降到约 23 MB 的测试场景规模，decode 速度基本保持在 2.22～2.23 tok/s。当前实验表明 KV INT8 主要解决容量压力，权重和词表的读取仍然是短 token 生成的主要流量。

长上下文实验中，attention 的 CPU 工作量随历史长度线性增长。上下文约 512 时单步 attention 已接近 50 ms，32768 时约 3.3 s。这个阶段再讨论分页、块稀疏、KV 压缩和 NPU attention 才有明显收益。短上下文优先保持 Cache 连续，减少分页表查找和小块调用。

---

## 6. 如何判断一次改动是否值得保留

每轮实验固定五类输入和观察项。

### 6.1 正确性

- tokenizer 输出 ID 与 HF 对拍。
- 单层单投影检查 A、B、C 的形状和数值。
- `qwen-run check pkg` 检查 168 个投影和 304128 个 INT32 参考值。
- Prefill hidden 的逐行 SHA-256。
- 自回归输出 token 序列逐项比较。

### 6.2 时间

- 启动到首 ID。
- 就绪到首 ID，也就是 TTFT。
- 后续 token 的 TPOT 和 P50/P95。
- NPU run、A/C 同步、CPU 算子、选词分别计时。

### 6.3 资源

- `/proc/<pid>/status` 的 `VmRSS` 和 `VmHWM`。
- `getrusage` 的 CPU 时间、major/minor page fault。
- `/sys/kernel/debug/rknpu/load` 的 NPU 负载。
- `/sys/class/devfreq/27700000.npu/cur_freq` 的 NPU 频率。
- 温度、`MemAvailable` 和线程数。

### 6.4 质量

统一 token 序列后测共享词表头代理 PPL。当前 381 个中英文目标位置的结果为：

| 实现 | 英文 | 中文 | 合并 |
|---|---:|---:|---:|
| HF BF16/FP32 | 38.030 | 46.882 | 40.755 |
| 自研 W8A8 | 40.021 | 49.271 | 42.870 |
| RKLLM W8A8 | 41.956 | 47.492 | 43.711 |

这项 PPL 复用 HF 词表头，主要观察 Transformer 主体误差。它适合比较量化与调度对 hidden 的影响，真实服务质量还要结合完整 logits、生成文本和更大测试集。

---

## 7. 当前项目的工程取舍

### 7.1 精度与带宽

INT8 权重把每个参数压到 1 byte，减少 DRAM 流量并适配 NPU 整数矩阵乘。每输出行 scale 需要额外元数据，换来更稳定的动态范围。激活按 token 行取 scale，保留了 Prefill 中不同 token 的幅值差异。

更激进的 W4A8 路径可以继续压缩权重，但激活离群值、分组 scale 和反量化开销需要一起设计。SmoothQuant 校准 12 条 prompt 后，α=0.15 的实验 PPL 从 15.95 降到 4.64，decode 约下降 19%，说明平滑能把精度和带宽重新放到可接受的平衡点。

### 7.2 内存与启动

权重常驻降低每 token 的上传成本，却提高初始化 RSS。按需 KV 降低长上下文的匿名内存，丢弃 pack 映射页降低解码阶段的文件驻留，词表页锁定减少候选精排缺页。三类内存要分别测量，因为设备 B、文件映射、KV 和页缓存的生命周期不同。

### 7.3 可读性与通用性

Pack 的 manifest 保存结构参数和格式版本，tile 元数据记录每段的行列偏移，`.ref` 文件保存导出端整数参考。这样可以直接回答“某个字节对应哪一层、哪一行、哪一列”。代价是 Pack 与 RKNN 的 dtype、对齐和布局绑定，迁移到另一种 NPU 时需要新的 writer 和 backend，模型结构变化时需要新的结构适配器。

### 7.4 端到端交付与研究路径

官方 RKLLM 适合快速得到稳定基线，自研 Pack 适合研究中间表示和调度。项目把两条路径放在同一块板上比较，避免只看理论 TOPS 或单个 kernel 时间。每项结论都附带 prompt、量化参数、编译版本、板端采样和结果文件。

---

## 8. 面试或汇报时的三分钟讲法

> 我做的是 RK3576 上 Qwen2.5-0.5B 的端侧推理工程。项目在 AI 辅助开发下完成，核心工作是把 Hugging Face 权重拆成可验证的数据流，再接到 RKNN 的 NPU 矩阵乘上。官方 RKLLM 作为同板基线，用于校准性能和质量。
>
> 我先用 C++ 建了 CPU 参考路径，把 tokenizer、embedding、24 层 Transformer、GQA、RoPE、SwiGLU、KV Cache 和 greedy decode 跑通。Qwen 的关键结构是隐藏维 896、24 层、14 个 Q 头、2 个 KV 头、FFN 维 4864 和 151936 词表。理解这些维度后，我把线性层按照 `A[M,K]×B[K,N]` 重新组织，离线量化成 INT8，保存每行 scale，并按 NPU 的 tile 布局写入 Pack。
>
> 调度上，CPU 负责 tokenizer、embedding、归一化、RoPE、attention、非线性、KV 和选词，NPU 负责 qkv、o、gate、up、down 以及词表头矩阵乘。Prefill 使用 M64，Decode 使用 M1，并让两种 context 共享设备权重。Gate/Up 的实验目标是单次计算完整 4864 输出，Down 的 K 维历史路径仍按 4096+768 做部分和相加，前者按列拼接，后者做部分和相加。
>
> 优化过程遵循“先可验证，再找瓶颈”。我通过逐层对拍、分阶段计时、`strace`、`/proc`、NPU debugfs 和板端采样，定位到重复权重上传、CPU 词表头、固定 M 带来的无效行和 KV 预分配等问题。词表头上 NPU、权重常驻、Prefill 批处理和 M64/M1 分档后，103 输入的 TTFT 为 866 ms，TPOT 为 67.94 ms，14.72 tok/s，RSS 1098 MiB。相同条件下 RKLLM W8A8 为 1214 ms、71.10 ms、14.06 tok/s、1141 MiB。
>
> 这个项目的价值在于把模型、量化、Pack、算子和系统调度连成了一条可观察链路。下一步可以沿着常驻服务、长上下文 attention、分组量化、KV 分页和多请求调度继续展开。

---

## 9. 推荐阅读顺序

1. [端到端走查](walkthrough-hf-to-npu.md)，先看张量形状和一次请求的数据流。
2. [INT8 实测报告](int8-eval-dec14.md)，核对当前主线的性能、资源和质量口径。
3. [HF 到 INT8 复盘](hf-cpu-to-int8-retrospective.md)，看每个瓶颈如何被定位。
4. [直接驱动 NPU 审阅](exp-direct-matmul-review.md)，理解 W4A8、NATIVE 布局和 NPU 原语。
5. [主线路线图](roadmap-direct-npu.md)，查看已完成、回退和待验证的优化。
6. [命令台账](commands.md)，按环境复现实验。

