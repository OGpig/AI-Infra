# Qwen2.5-0.5B 在 RK3576 上的自定义推理项目深度说明

> 这份文档用于项目介绍、面试讲解和后续实验设计。阅读主线是“目标 → 结构 → 数据组织 → 执行调度 → 证据 → 取舍”。文中涉及的代码和数据均来自当前仓库。

## 一、如何用两分钟介绍这个项目

这个项目的目标是把 Qwen2.5-0.5B 从 Hugging Face 权重直接组织成适合 RK3576 的自定义 INT8 推理链路，并把转换、量化、算子执行和调度过程拆开观察。

项目采用 AI 辅助开发方式完成。我的工作重点是确定问题边界、设计数据流、实现和修改 C++/Python 代码、安排虚拟机与开发板实验、核对日志和指标。AI 工具用于代码草拟、资料检索、错误定位和重构建议，最终结论以源码、逐项校验、板端运行结果和可复现实验记录为准。

RKLLM 已经提供了成熟的端到端部署能力，适合快速把模型放到开发板上运行。它把模型转换、量化、权重分片、NPU 图执行和运行时调度封装在官方工具链中。项目的研究重点是把这些环节逐层展开，保留 RKNN MatMul runtime 作为底层执行接口，自己完成 HF 权重解析、量化参数生成、Native Pack、矩阵分块、Attention、KV Cache 和 CPU/NPU 调度。这样每一个阶段都可以拿到中间张量、耗时、内存访问和算子结果，量化算法也可以直接插入同一条推理链路。

我先从 Qwen 的配置文件和权重名称建立结构映射，确认模型的 hidden size 为 896，FFN 中间维度为 4864，共有 24 层，14 个 Q 头和 2 个 KV 头。然后把 Safetensors 中的 BF16 行主序权重按照运行时实际调用拆成 QKV、Gate、Up、Down 和词表头段，离线计算 INT8 scale，转成 RK3576 MatMul 使用的 32×32 Native 布局，保存为带目录的 QWPK 文件。运行时用 mmap 读取 Pack，第一次把已经量化和排布好的 B 矩阵上传到 NPU，后续 Token 直接复用设备侧权重。

在执行层，我让 NPU 负责主要线性层和可选的 Attention 矩阵乘，CPU 负责 RMSNorm、RoPE、Softmax、SiLU、残差、采样以及词表头精排。Gate 和 Up 可以分别提交到两个 NPU 核。Down 通过 K 维分块后累加部分和。KV Cache 按 GQA 的 2 个 KV 头组织，Prefill 完成历史内容的初次写入，Decode 只追加当前 Token。词表头先由 NPU 处理 4096 行 Tile 得到候选，再用 CPU 读取 BF16 原始词表做精排。

我用 CPU FP32 参考结果校验每个分块，用阶段时标、`/proc`、`getrusage`、`strace` 和 NPU debugfs 观察执行过程。Gate、Up 的 4096+768、均分以及 4864 单次提交都通过逐项校验。在当前算子微基准中，4864 单次提交的中位延迟约为 540 微秒，低于两段方案的 639 至 693 微秒。因此，Gate/Up 的 N 维 4096+768 已经被实验结论淘汰，目标方案是单次 4864。当前仓库的旧 runtime 和 Pack 生成器仍保留 4096+768，属于尚未同步到主实现的历史路径。完整模型上，自定义 W8A8 路径 Decode 约 63 至 66 ms/token，RKLLM W8A8 对照约 71 ms/token。这个结果说明自定义链路已经具备继续研究量化和调度的基础，下一步可以把算子级调度继续扩展为多请求服务和更长上下文优化。

## 二、为什么要做这个项目

### 2.1 RKLLM 解决了快速部署问题

RKLLM 的价值体现在一条完整且成熟的路径上。用户提供 Hugging Face 模型、量化开关、校准集和目标芯片，工具链就会完成图转换、权重处理、NPU 适配和板端执行。对于产品验证，这种封装可以快速得到可运行结果。

项目的工作从这条成熟路径出发，继续追问三个工程问题。

1. 量化参数来自哪些张量统计，按什么粒度保存，如何验证量化误差。
2. 权重进入 NPU 前经历了哪些转置、分块、同步和缓存步骤。
3. Decode 的每个 Token 由哪些 CPU 阶段和 NPU 阶段组成，怎样减少重复搬运并利用两个 NPU 核。

### 2.2 官方工具链适合交付，自定义链路适合研究和定制

RKLLM 的转换核心位于 `librkllmc.so`，量化器位于二进制扩展，板端由 `librkllmrt.so` 执行。公开 Python API 能看到参数和调用入口，内部的图重写、量化搜索、权重分片和运行时调度由厂商组件完成。项目选择把这些可控点拆出来，形成下面的工作边界。

| 环节 | RKLLM 提供的能力 | 自定义项目增加的可控点 |
|---|---|---|
| 模型读取 | 支持主流 HF 模型转换 | 直接读取 Safetensors，并检查每个 key 和 shape |
| 量化 | W8A8、W4A16 等官方流程 | 自定义对称、非对称、混合和校准策略 |
| 权重排布 | 内部完成 NPU 适配 | 公开 QWPK 目录、段偏移、scale 和 correction |
| 算子调度 | 由 runtime 统一调度 | 按投影、批量大小、NPU 核和请求阶段调度 |
| KV Cache | 由运行时管理 | 比较普通、GQA、Native、Paged 和常驻方案 |
| 性能分析 | 以端到端指标为主 | 分解上传、输入量化、NPU run、读回、CPU 后处理 |
| 结果验证 | 关注最终输出 | 每个分块与 CPU FP32 参考逐元素比对 |

### 2.3 项目的成功标准

项目使用四类指标判断每一步是否值得保留。

- **正确性指标** 包括矩阵乘、分块拼接、部分和累加、Attention 和最终 Token 与参考结果的一致性。
- **质量指标** 包括中文和英文困惑度、固定提示词输出、量化误差以及候选召回率。
- **效率指标** 包括 TTFT、TPOT、Prefill 吞吐、Decode 吞吐和算子分位延迟。
- **资源指标** 包括 CPU 核当量、NPU 核利用率、峰值 RSS、页错误、磁盘读带宽和设备缓冲数量。

## 三、Qwen2.5-0.5B 的结构决定了数据组织方式

### 3.1 关键配置

当前实现从 `config.json` 读取配置，并在加载时确认目标模型形状。

| 参数 | 数值 | 对执行的影响 |
|---|---:|---|
| hidden size | 896 | 每个 Token 的主隐藏向量长度 |
| intermediate size | 4864 | Gate、Up 的输出宽度和 Down 的输入宽度 |
| 层数 | 24 | 主干前向循环次数 |
| Q 头数 | 14 | 每层 Query 头数量 |
| KV 头数 | 2 | 每个 KV 头服务 7 个 Q 头 |
| head dim | 64 | 每个注意力头的向量长度 |
| 词表大小 | 151936 | tied embedding 和输出词表头的行数 |
| RoPE theta | 1e6 | 旋转位置编码频率基数 |

### 3.2 每层的矩阵关系

模型的线性层采用 `[输出维度, 输入维度]` 的行主序形式。对一个 Token，输入隐藏状态是 `[1,896]`。

| 张量 | 形状 | 作用 |
|---|---|---|
| `embed_tokens.weight` | `[151936,896]` | Token ID 查表得到隐藏向量，同时作为 tied lm_head |
| `q_proj.weight` | `[896,896]` | 生成 14 个 Query 头 |
| `k_proj.weight` | `[128,896]` | 生成 2 个 Key 头 |
| `v_proj.weight` | `[128,896]` | 生成 2 个 Value 头 |
| 融合 QKV | `[1152,896]` | 896+128+128，共用一次输入读取 |
| `o_proj.weight` | `[896,896]` | 把注意力输出投回 hidden size |
| `gate_proj.weight` | `[4864,896]` | FFN 门控分支 |
| `up_proj.weight` | `[4864,896]` | FFN 上投影分支 |
| `down_proj.weight` | `[896,4864]` | FFN 下投影并回到 hidden size |
| `model.norm.weight` | `[896]` | 最终 RMSNorm |

单层的主数据流可以写成下面的形式。

```text
x [1,896]
  → RMSNorm
  → QKV [1,1152]
  → 拆成 Q [1,14,64]、K [1,2,64]、V [1,2,64]
  → RoPE(Q,K)
  → GQA Attention
  → O 投影 [1,896]
  → 残差相加
  → RMSNorm
  → Gate [1,4864] 与 Up [1,4864]
  → SiLU(Gate) ⊙ Up
  → Down [1,896]
  → 残差相加
```

24 层结束后，执行 final RMSNorm，并把 hidden 与 tied embedding 的词表矩阵相乘得到 `[1,151936]` 的 logits。

### 3.3 GQA 减少了 KV 存储和带宽

14 个 Query 头与 2 个 KV 头形成 7 倍共享关系。当前 Token 的 Q 仍然是 `[14,64]`，历史 K 和 V 只保存 `[2,64]`。Attention 计算时，第 `q_head` 个 Query 根据 `q_head / 7` 选择对应 KV 头。

对于上下文长度 `T`，单层 FP32 KV 的元素数量为 `2 × T × 2 × 64`。24 层合计后，KV Cache 的大小可以直接按这个关系估算。使用 F16 或 I8 Cache 时，存储量进一步下降，带宽压力也随之下降，代价是需要在点积前做格式转换或缩放。

## 四、从 Hugging Face 权重到运行时输入

### 4.1 HF 文件的原始组织

项目通过 Safetensors 读取权重。文件中的每个张量带有名称、数据类型、形状和文件偏移。Qwen 的主线权重通常以 BF16 保存，运行时先映射文件，再根据名称拿到连续的行主序区域。

```text
model.safetensors
  ├─ model.embed_tokens.weight       [151936,896] BF16
  ├─ model.layers.0.input_layernorm.weight
  ├─ model.layers.0.self_attn.q_proj.weight [896,896] BF16
  ├─ model.layers.0.self_attn.k_proj.weight [128,896] BF16
  ├─ model.layers.0.self_attn.v_proj.weight [128,896] BF16
  ├─ model.layers.0.self_attn.o_proj.weight [896,896] BF16
  ├─ model.layers.0.mlp.gate_proj.weight    [4864,896] BF16
  ├─ model.layers.0.mlp.up_proj.weight      [4864,896] BF16
  └─ model.layers.0.mlp.down_proj.weight    [896,4864] BF16
```

HF 的组织方式首先服务于通用模型交换和框架加载。它保留高精度数据、标准名称和完整矩阵，便于训练、微调和跨硬件使用。NPU 执行时需要额外的 INT8 数据、Native 分块和设备侧内存，因此项目在离线阶段增加 Pack。

### 4.2 离线转换的五步

1. **建立模型映射**。根据 `config.json` 确认 hidden、inner、层数、头数和词表大小，根据标准 key 取出每个张量。
2. **决定运行时段**。词表头切成 38 个 Tile。Q、K、V 纵向拼接成一个 `[1152,896]` 段。Gate 和 Up 各自切成两个 N 段。Down 切成两个 K 段。
3. **计算量化参数**。当前 W8A8 主路径使用每输出行权重 scale 和每输入行激活 scale。非对称策略额外保存 zero point 和补偿和。
4. **转换为 Native 排布**。以 32×32 为基本块，把逻辑 `[N,K]` 矩阵变成 RKNN MatMul 的 `RKNN_MM_LAYOUT_NATIVE` 格式。
5. **写出 QWPK**。先写 Header 和 PackDesc，再按 64 字节对齐写 INT8 数据区，最后写 scale、zero 和 correction 区。

### 4.3 W8A8 的数值路径

对称权重量化的核心关系如下。

```text
sW[r] = max(abs(W[r,:])) / 127
qW[r,j] = round(W[r,j] / sW[r])
```

激活按每个 Token 的输入向量计算 `sA`。

```text
sA[t] = max(abs(A[t,:])) / 127
qA[t,j] = round(A[t,j] / sA[t])
```

NPU 执行 INT8 点积得到 INT32 累加值，CPU 乘上 `sA[t] * sW[r]` 还原为 FP32。

非对称量化使用区间映射，并保存 `zero point`。输出需要展开成以下形式。

```text
Σ((qA - zA)(qW - zW))
= Σ(qA*qW) - zW*Σ(qA) - zA*Σ(qW) + K*zA*zW
```

Pack v3 为每个段保存策略位。非对称权重段保存每行 zero point 和 `Σ(qW-zW)`，运行时配合激活统计完成补偿。这样可以在同一框架内比较对称权重、非对称权重、非对称激活和双非对称策略。

### 4.4 QWPK 的存储布局

```text
QWPK Header
  ├─ magic = QWPK
  ├─ version
  ├─ n_desc
  ├─ data_off / data_bytes
  └─ scale_off / scale_bytes

PackDesc[n_desc]
  ├─ name
  ├─ n, k, bits
  ├─ data_off, data_bytes
  └─ scale_off

policy[n_desc]             v3 使用
padding to 64 bytes
INT8 Native data region
padding to 64 bytes
scale / zero / correction region
```

运行时用 `mmap` 映射整个 Pack，并建立 `name → descriptor` 索引。一个段的描述符记录其逻辑形状和文件偏移。首次使用该段时，程序把已经排布好的 INT8 字节复制到 NPU 的 B buffer，并调用 `rknn_mem_sync`。随后同一 context 直接复用 B buffer。

### 4.5 Pack 是否提高读取效率

Pack 的收益来自“减少运行时准备工作”和“改善设备访问布局”两个部分。

- 原始 HF 路径需要在首次调用时读取 BF16、逐行计算 scale、转 INT8、转 Native、复制到设备并同步。
- Pack 路径把这些工作移动到离线阶段，运行时主要执行 mmap 定位、`memcpy`、设备同步和矩阵乘。
- 32×32 Native 块与 NPU 读取单元匹配，减少设备内部的转置和不规则访存。
- 64 字节对齐让文件段、DMA 源地址和缓存行边界更规整。
- 段名与运行时 key 一致，`L3.gate.nseg0` 这样的段可以直接命中，切片偏移由描述符直接提供。
- `MADV_SEQUENTIAL` 允许内核对 Pack 进行顺序预读。上传完成后可选 `MADV_DONTNEED` 释放源映射页。

Pack 主要减少 CPU 量化、重排和重复准备成本，设备执行仍然需要读取权重和激活。分析读取效率时要分开测量文件页缓存、CPU 拷贝、DMA 同步、NPU 执行和结果读回。这样可以判断收益来自哪一个阶段。

## 五、一次推理中的完整数据流

### 5.1 Tokenization 和 embedding

Prompt 先通过 tokenizer 变成 Token ID 序列，例如 `[t0,t1,...,tM-1]`。每个 ID 在 `embed_tokens.weight` 中定位一行，得到 `[896]` BF16 向量，再转换为 FP32 作为主干输入。Prefill 会按 `kbatch` 把多个连续 Token 组成 `[M,896]`，Decode 每次处理一个 `[1,896]`。

### 5.2 每层的 Attention 阶段

```text
hidden [M,896]
  → input RMSNorm [M,896]
  → QKV MatMul [M,1152]
  → 分割 Q/K/V
  → Q、K 进行 RoPE
  → 写入当前层 KV Cache
  → QKᵀ 得到注意力分数
  → causal mask 和 Softmax
  → 分数乘 V
  → O MatMul [M,896]
  → 残差加回 hidden
```

主干线性投影由 NPU 执行。RMSNorm、RoPE、mask 和 Softmax 由 CPU 完成。Attention NPU 路径把 QK 和 PV 的矩阵乘交给 NPU，CPU 继续负责缩放、mask 和 Softmax。这样可以通过 `--attention cpu`、`--attention npu`、`--attention npu-resident` 对比不同方案。

### 5.3 每层的 FFN 阶段

```text
x [M,896]
  ├─ Gate MatMul → [M,4864]
  ├─ Up MatMul   → [M,4864]
  └─ SiLU(Gate) ⊙ Up → [M,4864]
          → Down MatMul → [M,896]
          → 残差加回
```

Gate 和 Up 输入相同，输出宽度相同。项目保留两个独立 context，让它们可以分别绑定 NPU Core 0 和 Core 1。Down 的 K 维等于 4864，分段结果必须逐元素累加，最终得到 `[M,896]`。

### 5.4 词表头和采样

24 层结束后得到 `[1,896]` hidden。词表头矩阵大小是 `[151936,896]`，BF16 约 259.7 MiB。项目将它切成 38 个 Tile，每个 Tile 4096 行，最后一个 Tile 384 行。

```text
hidden [1,896]
  → NPU 扫描 38 个 head tile
  → 每个 Tile 得到候选分数
  → NPU/CPU 汇总 top-K
  → CPU 使用 BF16 词表行做精排
  → greedy 或采样得到下一个 Token ID
```

词表头粗筛把大规模矩阵乘交给 NPU，CPU 精排保留 BF16 权重的质量。词表页预读和锁页可以降低随机精排的缺页成本。锁页成功时，当前实现把候选数从 64 提高到 256，使用更大的候选集合换取召回稳定性。

## 六、分块设计和 4096、768 的由来

### 6.1 N 维分块用于拼接输出，以及本次否决结论

Gate 和 Up 的逻辑形状是 `[M,4864]`。历史实现把它拆成 `[M,4096]` 与 `[M,768]`，两段都读取完整的输入 `[M,896]`，负责输出列的不同范围。

```text
W_gate = [4864,896]
       = [4096,896] 纵向拼接 [768,896]

Y_gate = concat(Y0 [M,4096], Y1 [M,768], axis=1)
```

这种分法保留 32 行块对齐。4096 包含 128 个 32 行块，768 包含 24 个 32 行块。代码中的 `K_LIMIT=4096` 同时用于 N 和 K 的切分，因此形成了这个历史组合。

板端测试已经证明 RKNN runtime 可以接受完整的 4864 输出宽度，单次提交的中位延迟约 538–541 μs，低于 4096+768 的约 639–693 μs。因此 Gate/Up 的 N 维分块方案已经否决，后续正确的集成方向是让 Pack 直接保存 `Lx.gate` 和 `Lx.up` 的 `[4864,896]` 段，并让 runtime 一次提交完整输出。4096 行块仍然保留在词表头 tile 设计中，Down 的 K 维是否保留 4096+768 则需要单独按归约维实验决定。

当前源码仍体现旧路径，具体位置是 `src/cpp/npu/backend.hpp` 的 N 分段、`src/cpp/quantize.cpp` 的段生成，以及 `src/cpp/npu/pack_format.hpp` 对 `nseg0/nseg1` 的校验。它们需要和新的 Pack 段表一起修改，才能把实验结论真正落到默认运行链路中。

### 6.2 K 维分块用于累加部分和

Down 的形状是 `[896,4864]`。将输入归约维切成 4096 和 768 后，权重分别为 `[896,4096]` 与 `[896,768]`，输入也按同样的区间切分。

```text
Y_down = X[:,0:4096] × W[:,0:4096]ᵀ
       + X[:,4096:4864] × W[:,4096:4864]ᵀ
```

两次 NPU 输出都为 `[M,896]`，CPU 或后端累加后得到最终结果。K 维分块的正确性来自每个输出元素的点积可加性。N 维分块对应列拼接，K 维分块对应部分和相加，代码分别沿这两条规则合并结果。

### 6.3 为什么测试均分和单次提交

板端测试比较了三种方案。

| 投影 | M | 4096+768 | 2432+2432 | 4864 单次 |
|---|---:|---:|---:|---:|
| Gate | 1 | 693.29 μs | 652.72 μs | 540.70 μs |
| Gate | 64 | 1695.97 μs | 1623.84 μs | 1411.61 μs |
| Up | 1 | 638.49 μs | 640.52 μs | 538.14 μs |
| Up | 64 | 1712.70 μs | 1662.61 μs | 1420.05 μs |

六种运行顺序交错重复，每个配置 72 个样本，M=1 和 M=64 的输出错误数均为 0。单次提交减少一次 A 写入、输入同步、设备提交、C 读回和结果拼接，因此在这个算子微基准中延迟最低。均分有利于两个任务做内部对称分工，适合研究同一个投影拆到两个 NPU 核的场景。当前结论优先选择单次 4864，Gate 和 Up 之间的算子间并行继续保留。

### 6.4 QKV 融合与 Gate/Up 融合的取舍

Q、K、V 共享同一个输入 `[M,896]`。QKV 融合成 `[1152,896]` 后，一次提交覆盖三个投影，减少两次小矩阵调用和输入同步。Q、K、V 的输出在逻辑上按行切回 Q、K、V。

Gate 和 Up 融合后形状为 `[9728,896]`，切片会变成 4096+4096+1536。实测 Prefill 从约 3138 ms 增至约 3929 ms。尾段 1536 的设备效率和原来 768 尾段的组合不同，同时失去 Gate 与 Up 之间的双核并行收益，因此保留 Gate/Up 独立提交。这个实验说明融合需要同时检查调用次数、尾段形状、核间并行和完整前向，最终取舍由端到端测量决定。

## 七、CPU、NPU 和双核调度

### 7.1 角色分工

| 阶段 | CPU 工作 | NPU 工作 |
|---|---|---|
| 权重准备 | mmap、查目录、激活量化、提交同步 | 常驻 B buffer |
| 主干投影 | 准备 A、读取 C、反量化 | QKV、O、Gate、Up、Down MatMul |
| Attention | RMSNorm、RoPE、mask、Softmax、KV 索引 | 可选 QK/PV MatMul |
| FFN | SiLU、逐元素乘、残差 | Gate、Up、Down MatMul |
| 输出 | top-K 精排、采样、tokenizer | 词表头 Tile MatMul |

### 7.2 NPU context 和权重常驻

每个逻辑投影和切段有自己的 `rknn_matmul_ctx`。context 初始化时分配 A、B、C。Pack 路径把 B 上传一次并标记 `weight_uploaded`，Decode 复用同一份 B。`mcap` 为 Prefill 预留批量容量，`decode_m1` 额外建立 M=1 的 A/C context，避免每个 Token 重新创建大批量 context。

这种设计的核心是复用生命周期较长的设备权重。它降低了 Decode 中的上传和 context 创建成本，代价是设备内存和文件描述符数量增加。项目在启动阶段把 `RLIMIT_NOFILE` 提到 8192，以容纳大量 context 的设备内存句柄。

### 7.3 Gate/Up 的双核并行

当 `--split-cores` 开启时，Gate context 绑定 Core 0，Up context 绑定 Core 1。CPU worker 准备两份 A 并提交任务，两个 NPU 核可以同时执行。并行度取决于以下因素。

- 两个投影的输入准备是否重叠。
- NPU 驱动是否允许两个 context 同时驻留。
- CPU 是否在等待一个核完成时继续准备另一个核。
- C 输出读回和 SiLU 是否与下一次提交形成流水。

当前板端采样中，自研 Decode 运行约 63 至 66 ms/token，NPU Core 0 平均约 26% 至 27%，Core 1 约 15%。这些利用率来自驱动时间窗口，应用层的 `ATTN_NPU`、提交时标和 `wchan` 需要一起解读。它们可以显示 NPU 仍有空闲时间，优化方向应聚焦于减少同步空洞、扩大有效批量和把 Attention 矩阵乘接入同一条提交流水。

### 7.4 CPU 线程的取舍

CPU 线程用于输入量化、结果反量化、KV 写入、Softmax、词表精排和调度。当前主干矩阵乘由 NPU 负责时，增加 CPU worker 会引入线程唤醒、缓存竞争和内存带宽竞争。板端实测中 `--threads > 1` 的收益有限甚至变慢，因此默认保持单线程主路径，再对独立阶段采用定向并行。这个决策以实测为准，适合在不同板端频率、上下文长度和请求并发度下重新评估。

## 八、Attention 和原生 KV Cache

### 8.1 KV Cache 的两种组织

项目保留两类实现用于对照。

- Legacy 模式按 `[layer][position][kv_head][dim]` 保存普通 FP32 K/V。
- Native 模式按照 NPU MatMul B 的访问布局组织 K/V，并在设备缓冲区中长期复用。

Prefill 阶段把每个历史位置的 K/V 写入 Cache，并完成首次 Native 排布。Decode 阶段只为新位置追加一块 K/V，历史区域保持原样。这样可以消除“每个 Token 重新打包全部历史 K/V”的重复工作。

Native 常驻描述的是设备缓冲区生命周期内的复用关系。片上 SRAM 命中率需要结合内存容量、Cache 格式和 NPU kernel 的访问模式单独观测。GQA 让每个位置只保存 2 个 KV 头，进一步减少了写入和读取量。

### 8.2 PagedAttention 的实验边界

当前 paged 模式把 KV 划分成固定大小的逻辑 block，并用页表把逻辑位置映射到物理块。这个 block 概念服务于请求级 Cache 管理，与 Linux 4 KiB 虚拟内存页属于不同层次。单请求实验可以观察碎片和追加更新，多请求调度、前缀共享和跨请求回收属于后续 serving 扩展。

### 8.3 Attention 放到 NPU 的路径

NPU Attention 让 QK 和 PV 两个矩阵乘使用 NPU，CPU 处理 RoPE、缩放、mask 和 Softmax。完整路径需要同时观察 Q/K/V 的布局转换、KV Cache 读取、A/C 同步以及 Softmax 的 CPU 成本。它的收益来自矩阵乘的并行计算，代价来自小矩阵提交和 CPU/NPU 往返。实验应分别报告 `attention=cpu`、`attention=npu` 和 `attention=npu-resident`，并按上下文长度拆分 TTFT、TPOT、KV 搬运和矩阵乘时间。

## 九、如何测量项目的效果

### 9.1 端到端结果

`results/fieldbook/summary.csv` 的主对照如下。

| 配置 | Prefill | Decode | CPU 核当量 | 峰值 RSS |
|---|---:|---:|---:|---:|
| 自定义 resident pass1 | 843.69 ms | 65.90 ms/token | 0.779 | 895 MiB |
| 自定义 resident pass2 | 849.50 ms | 63.44 ms/token | 0.789 | 895 MiB |
| RKLLM W8A8 | 1463.84 ms | 71.01 ms/token | 2.092 | 889 MiB |

初始化阶段包含设备 context、权重上传、词表预读和锁页。自定义路径的首轮初始化约 7.7 s，第二轮约 3.4 s。预热后再测 Prefill 和 Decode，可以把一次性成本和稳定执行成本分开。报告指标时应始终同时给出初始化、TTFT、TPOT 和峰值 RSS。

### 9.2 证据链

| 问题 | 观察工具 | 关键输出 |
|---|---|---|
| 权重是否重复上传 | 应用 `Stats`、阶段时标 | `warm_upload_ms`、`npu_upload_ms` |
| 算子是否被 NPU 执行 | `rknn_submit_ioctl`、NPU debugfs | 提交次数、核利用率、频率 |
| CPU 是否空转等待 | `getrusage`、`/proc/<pid>/sched`、`wchan` | CPU 时间、阻塞点、上下文切换 |
| 内存是否受限 | `/proc/<pid>/status`、`smaps_rollup` | RSS、PSS、Anon、File、Locked |
| 词表精排是否缺页 | `getrusage`、`perf stat` | major/minor fault、cache-miss |
| 文件读是否成为瓶颈 | `strace -ttT -e trace=read,mmap,ioctl`、`iostat` | 读耗时、页缓存、磁盘吞吐 |
| 分块是否正确 | CPU FP32 reference、逐元素比较 | max abs error、错误元素数 |

NPU 利用率应解释为采样窗口内的驱动忙碌比例。它和应用层单个算子的精确耗时属于两种观测，二者结合才能定位空洞来自 CPU 准备、驱动排队、同步还是算子本身。

## 十、尝试过的方案和取舍

### 10.1 运行时量化改为离线 Pack

运行时逐层把 BF16 量化为 INT8 会把量化、Native 重排和设备上传放进启动或首次调用。离线 Pack 把这部分工作移出推理路径。实测历史阶段中，离线 Pack 让 TTFT 从约 11.9 s 降至约 4.8 s，预热后进一步降至约 0.5 s 量级。当前实现继续用预热把 context 创建和权重上传移到 load 阶段。

### 10.2 Gate/Up 融合

融合减少调用次数，实验同时带来更长尾段和双核并行机会损失。完整 Prefill 变慢，因此保留独立提交并继续研究同一投影的双核拆分。

### 10.3 词表头搬到 NPU

CPU 扫描完整词表会成为 Decode 瓶颈。NPU Tile 粗筛后，CPU 只精排 Top-K。词表页锁定后把 K 提高到 256，兼顾召回和质量。精排仍保留 BF16 权重，避免把最终质量完全交给 INT8 粗筛。

### 10.4 NEON 手写 RMSNorm

当前 RMSNorm 维度是 896。`-O2` 已能自动向量化，手写 NEON 版本的实测耗时增加约 7 ms，因此保留编译器向量化路径。这个结论来自同一输入、同一编译选项和端到端测量，后续可在不同编译器和频率下复验。

### 10.5 多线程 CPU 主干

主干大矩阵乘交给 NPU 后，CPU 主要处理较短的向量运算和同步。增加线程带来的调度与缓存开销抵消了收益，当前默认单线程并对独立阶段定向并行。多请求服务场景可以重新使用持久线程池，让线程切换成本分摊到多个请求。

### 10.6 对称与非对称量化

对称量化路径简单，零点为 0，NPU INT32 结果直接乘 scale。非对称量化扩大了可表达区间，尤其适合激活分布偏移明显的层，但需要保存 zero point、计算补偿和增加 CPU 后处理。Pack v3 把策略写进每段描述，便于做逐层混合量化消融。最终策略应由困惑度、Token 质量、TPOT 和补偿开销共同决定。

## 十一、工程取舍速查表

| 问题 | 当前方法 | 测量到的效果 | 代价和适用范围 |
|---|---|---|---|
| 权重如何进入 NPU | 离线 INT8 + 32×32 Native Pack，运行时 mmap 后上传一次 | 减少在线量化、转置和重复上传，Decode 只更新激活 | Pack 与 Qwen 物理分段绑定，换模型需重新生成描述符 |
| NPU context 如何复用 | 每个投影/分段持有独立 context，额外准备 M=1 decode context | 避免 Decode 反复创建大 M context，权重 B 常驻 | 常驻 context 增加设备内存和句柄数量 |
| Gate/Up 是否融合 | 保持两个投影独立提交，可绑定两个 NPU 核 | 保留算子间并行，当前 Decode 约 63–66 ms/token | 少不了两次提交，融合实验的 Prefill 约 3138 ms 增至 3929 ms |
| Gate/Up 的 4864 是否切开 | 实验结论采用单次 4864，旧 Pack 仍是 4096+768 | 算子微基准中单次 4864 约 538–541 μs，两段约 639–693 μs | 需要同步 Pack 段表、runtime key 和校验逻辑 |
| Attention 放在哪里 | QK/PV 可交给 NPU，Softmax、RoPE、mask 由 CPU 处理 | 999 token Prefill 的 Attention 实验从约 5.48 s 降到约 1.83 s | 小矩阵提交和同步成本需要按上下文长度评估 |
| KV 如何跨 Token 复用 | GQA + 原生 KV 常驻 + 增量追加 | Decode 阶段 `dec_moved=0`，减少历史 KV 重复打包 | 历史 K/V 仍需读取，常驻会提高 RSS |
| 词表头如何处理 | NPU 38 个 tile 粗筛，CPU 用 BF16 行精排 | 兼顾词表扫描速度和最终候选质量 | 保留约 260 MiB BF16 词表，依赖页缓存和预读 |
| CPU 线程如何增加 | 主路径保持轻量线程，Gate/Up 和独立阶段定向并行 | 减少唤醒和共享 DDR 竞争，板测中盲目加线程收益有限 | 多请求服务需要重新评估持久线程池和合批 |
| 文件访问如何观测 | `mmap`、`MADV_SEQUENTIAL`、可选 `mlock`，结合缺页统计 | 词表精排的随机缺页成本可单独分离 | 锁页占用内存，冷启动预读仍需要时间 |

## 十二、数据组织中的工程原则

### 原则一，逻辑形状和物理布局分开记录

PackDesc 保存逻辑 `n`、`k`，数据区保存 Native 字节。运行时先按逻辑形状验证段，再把物理字节交给 RKNN。这样可以用 CPU reference 检查逻辑结果，也可以独立替换 Native 排布。

### 原则二，按运行时调用组织文件段

`L0.qkv`、`L0.gate.nseg0`、`L0.down.kseg1` 和 `head.t0` 这些名称直接对应执行阶段。索引命中后，运行时只做定位和复制，减少再次切片和分支判断。

### 原则三，长期复用的数据进入设备常驻区

权重 B、原生 KV 和可复用的 NPU context 都属于跨 Token 数据。将它们放在稳定的生命周期中，可以把 Decode 变成“准备 A → 执行 → 读回 C”，减少重复分配和上传。

### 原则四，阶段边界用数据证明

预热、Prefill、Decode、词表精排和初始化分开计时。每个阶段同时记录 CPU 时间、页错误、RSS、NPU 提交和设备利用率。这样一个优化的收益可以归因到具体阶段。

## 十三、项目的当前边界和下一步

当前工程已经覆盖单请求、Qwen2.5-0.5B、W8A8 主路径、可选 W4A8、词表头粗筛、Native KV 和 NPU Attention 实验。下一步可以沿三个方向继续推进。

1. **算子调度**。把 Gate、Up、Down 和 Attention 的提交做成持久任务队列，减少 CPU 等待和同步间隙，并使用双核时间线验证重叠度。
2. **量化研究**。引入按层校准、SmoothQuant、异常通道保护和混合精度策略，记录每层误差、中文困惑度和 TPOT。
3. **服务化**。把 paged KV 扩展到多请求、前缀共享和回收策略，使用 batch size 1、2、4、8 观察 NPU 利用率和尾延迟。

## 十四、面试中可直接使用的工作描述

> 我负责在 RK3576 上搭建 Qwen2.5-0.5B 的自定义 INT8 推理链路。项目从 RKLLM 的成熟部署能力出发，把 HF 权重解析、量化、NPU Native Pack、矩阵分块、Attention、KV Cache 和 CPU/NPU 调度拆成可测量的模块。针对 Qwen 的 896 hidden、4864 FFN、14Q头和2KV头结构，我把 QKV 合并成 `[1152,896]`，把 Gate、Up 和 Down 按 N/K 维度分别切分，并将权重转换为 32×32 Native INT8 布局。运行时通过 mmap 索引 Pack，首次上传后让 NPU 常驻 B 权重，Decode 只更新 A 和 KV。Gate 与 Up 分别绑定两个 NPU 核，词表头由 NPU 做 Tile 粗筛，再用 BF16 词表在 CPU 上精排。
>
> 我为每个设计建立了正确性和性能证据。分块输出与 CPU FP32 reference 逐元素校验，Gate、Up 的两段、均分和单次提交均通过测试。实验显示当前算子条件下 4864 单次提交约 540 微秒，比两段方案低约 16% 至 22%，但 Gate/Up 独立提交仍能保留双核并行空间。完整测试中，自定义 W8A8 Decode 约 63 至 66 ms/token，RKLLM W8A8 对照约 71 ms/token。通过 `getrusage`、`/proc`、`strace` 和 NPU debugfs，我把瓶颈拆成权重上传、输入同步、NPU 执行、读回、词表精排和 KV 搬运几个阶段。这样后续可以直接替换量化算法或调度策略，并用同一套指标判断收益。

## 十五、推荐的代码阅读顺序

1. `src/cpp/main.cpp`。命令行、模型加载、预热、Prefill、Decode 和指标报告。
2. `src/cpp/model/qwen.hpp`。Qwen 结构、逐层前向、Gate/Up、Attention 和 KV 接口。
3. `src/cpp/npu/backend.hpp`。NPU context、Pack 上传、A 量化、GEMM、分块和统计。
4. `src/cpp/npu/pack_format.hpp`。QWPK Header、段描述、校验、mmap 和策略位。
5. `src/cpp/quantize.cpp`。HF key 映射、QKV 融合、段生成、Native 量化和 Pack 写出。
6. `src/cpp/model/kv_attention.hpp` 与 `src/cpp/npu/attention.hpp`。KV 格式、GQA、Paged 和 NPU Attention。
7. `results/fieldbook/summary.csv`、`results/fieldbook/gate-width.md`。端到端结果和算子级分块消融。
8. `docs/rkllm-internals.md` 与 `docs/rkllm-format.md`。官方工具链可见边界和容器结构。

## 十六、结论

这个项目的核心工作可以归纳为一句话。

> 把一个由厂商工具链封装的端到端部署过程，拆成“模型结构、量化数据、物理布局、设备执行和系统调度”五个可验证层次，并让每一层都能根据 RK3576 的硬件特性继续优化。

HF 提供语义完整的模型权重，QWPK 提供面向运行时的量化和物理布局，NPU 负责高密度矩阵乘，CPU 负责控制流和精细后处理，KV Cache 负责跨 Token 复用。项目的价值就在于把这些层次连接起来，并用实验数据指导每一次保留、调整和回退。
