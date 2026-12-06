# RKLLM 内部实现解剖（Internals）

> 目的：搞清"从 HF 模型到板端 tok/s"这条链上，**哪些步骤是真实源码、哪些是编译好的二进制**，
> 以及量化/部署在实现层面的具体做法。因为只有看懂实现，调参才不是盲试。
>
> 方法：读包内明文 Python、反汇编导出符号、扫描 `.rkllm` 容器、检查内置数据集。
> 全文区分 **[事实]**（有命令输出佐证）与 **[推断]**（由符号/结构合理外推）。

---

## 1. 先说结论：源码在哪、断在哪

| 层 | 位置 | 形态 | 能否读到实现 |
|---|---|---|---|
| Python API | `rkllm/api/rkllm.py`（**89 行**） | 明文 | ✅ 全量可读，纯转发 |
| pybind 绑定 | `rkllm/api/rkllm_base.cpython-38-*.so`（960 KB） | 二进制 | ❌ 只导出 `PyInit_rkllm_base` |
| 转换内核 | `rkllm/lib/librkllmc.so`（7.1 MB） | 二进制 | ❌ |
| 量化器 | `rkllm/base/quantizer.cpython-38-*.so`（903 KB） | 二进制 | ⚠️ 类名/字符串可见，逻辑不可见 |
| GGUF 支持 | `rkllm/base/gguf.cpython-38-*.so` | 二进制 | ⚠️ 可见全套 ggml 量化类型名 |
| 模型图 fbs | `rkllm/llmFbs/*.so`（20+ 个小模块） | 二进制 | ⚠️ 字段名全可见（flatbuffers schema） |
| 板端运行时 | `/usr/lib/librkllmrt.so`（6.2 MB） | 二进制 | ⚠️ 符号暴露了底层架构 |

**结论**：量化算法本身没有可跳转的源码，Rockchip 未开源。但通过
① 绑定层源码 ② 字符串/符号 ③ 容器结构 ④ 内置数据集，可以还原出**实现路线**，
并拿到足够做优化的信息。

---

## 2. 调用链

```mermaid
flowchart TB
    A["用户的 build()<br/>rkllm.py:89 行<br/>①可读"] --> B["rkllm_base.cpython-38.so<br/>pybind 转发<br/>②闭源"]
    B --> C["librkllmc.so<br/>图转换 + 权重打包<br/>③闭源"]
    C --> C1["quantizer.so<br/>Quantizer / QuantLinear<br/>④类名可见"]
    C --> C2["gguf.so<br/>Q4_0/Q8_0/Q4_K…<br/>④类型名可见"]
    C --> C3["converter.so<br/>LLMWriter / MatMulTensor<br/>④字段名可见"]
    C1 --> D[".rkllm 容器<br/>magic 0x36b3eeda<br/>⑤可扫描"]
    C2 --> D
    C3 --> D
    D --> E["板端 librkllmrt.so<br/>ggml 图执行 + RKNN matmul<br/>⑥符号可见"]
    E --> F["NPU: 27700000.npu<br/>300–700 MHz"]
```

关键点：**转换与运行时是两套东西**。`librkllmc.so` 只在上位机存在，
把权重变成"NPU 能吃的东西"；板端 `librkllmrt.so` 负责把这个东西跑起来。

---

## 3. 量化是怎么实现的（还原）

### 3.1 `build()` 的 9 个参数（源码级事实）

`rkllm.py` 的签名与文档字符串是完整可读的，暴露了所有量化开关：

```python
build(do_quantization=True, optimization_level=1, quantized_dtype='w8a8',
      quantized_algorithm='normal', target_platform='rk3588',
      num_npu_core=3, extra_qparams=None, dataset=None, hybrid_rate=0)
```

其中三个参数是**优化的钥匙**，此前完全没用上：

| 参数 | 含义（原文） | 用途 |
|---|---|---|
| `extra_qparams` | "用户提供的量化参数，或 gdq 缓存的 qparams（`gdq.qparams`）" | 量化一次、复用多次；也允许外部指定 scale |
| `dataset` | 校准集，json 格式 `[{"input":"","target":""}]` 或 `input_embed` | 用真实业务数据替代默认 wikitext |
| `hybrid_rate` | "block(group-wise quantization) ratio, 0~1，0 表示关闭混合量化" | **分层混合精度**：按比例保留部分层为高精度 |

### 3.2 量化器的类结构（字符串级事实）

`quantizer.so` 里能看到这些符号：

```
Quantizer.__init__ / Quantizer.quantize / Quantizer.quantize.<locals>.Catcher.forward
QuantLinear / QuantLinear.calc_qparams
ScaledActivation / ScaledActivation.forward
```

由此可还原算法骨架 **[推断]**：

1. `Quantizer.quantize` 用 PyTorch **forward hook**（`Catcher.forward`）挂在每个 `Linear` 上，
   跑校准集时**收集每层激活的输入张量**——这就是"激活统计"；
2. `QuantLinear.calc_qparams` 对权重按 `group_size` 分块算 scale（逐块 `absmax`）；
3. `ScaledActivation` 对激活做**平滑缩放**（SmoothQuant 那一类：把激活的离群值按通道搬到权重上，
   使 `diag(s)·W · diag(s)⁻¹·x` 等价变换后两边都好量化）；
4. 激活也有独立的分组尺寸 `group_size_a`（字符串可见），即权重/激活的粒度可以不同。

### 3.3 校准集是内置的 wikitext（事实）

```
rkllm/api/dataset/wikitext/test-00000-of-00001.parquet   732 610 B
pyarrow 读出: 4358 行，列 ['text']
```

这解释了两件事：
- W8A8 的激活 `min/max` 来自英文维基百科文本，**与中文任务分布不匹配** → 这是 W8A8 掉点的根因，
  也是 `dataset=` 参数存在的意义；
- 转换耗时 73 s 主要花在"跑 4358 条文本做统计"上，而不是权重计算。

### 3.4 与 ggml 量化格式的关系

`gguf.so` 中可见全套 llama.cpp 量化类型：`Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q6_K / Q8_0 / Q4_K / Q4_XS / Q3_XXS / Q4_0_4_4 / Q4_0_4_8 / Q4_0_8_8`。

**[推断]** 这说明工具链内部以 GGUF 作为中间表示（HF → GGUF 式图 → 量化 → rknn 打包），
`Q4_0_4_4` 这类"为 ARM 点积优化"的排列也被带到了板端——运行时字符串里的
`use the Q4_0_4_4 quantization format for optimal performance` 是同一套代码的血缘证据。

### 3.5 gdq 是什么

字符串里有 `gdq.qparams`、`hybrid_layer`、`hybrid_thresh`、`hybrid_topk`，以及报错
`hybrid optimization failed`、`hybrid quantization setting is not currently supported!`。

**[推断]** `gdq` 是在分组尺度上做误差引导搜索（相对 RTN 的改进），并把搜到的最优 qparams
落盘成 `gdq.qparams`，下次用 `extra_qparams` 直接复用——**省掉重复搜索的时间**。
`hybrid_*` 则是在层级别挑"哪些层值得保留高精度"，用 `hybrid_topk/thresh` 控制入选比例。

---

## 4. 运行时是什么（`librkllmrt.so`）

从符号可以确定它不是"从零写的推理引擎"，而是 **llama.cpp / ggml 的移植 + RKNN 矩阵乘后端**：

| 符号/字符串 | 说明 |
|---|---|
| `llama_build_graph`、`llama_build_graph_k_shift`、`llama_tensor_quantize_internal` | llama.cpp 的图构建与张量量化函数 |
| `ggml_rope`、`ggml_graph_dump_dot`、`ggml_backend_buffer_get_alloc_size` | ggml 的算子与内存管理 |
| `Q4_0_4_4`、`ggml_cpu_has_sve` | ARM 点积优化的量化排布 |
| `RKLLM_DUMP_LEVEL`、`RKLLM_LOG_LEVEL`、`--dump-kv-cache` | 调试开关（**实测本版本不打印图**） |
| `%s_rkllm_spilt_%d` | 张量分片命名（对应 `.rkllm` 里的 `_A/_B/_C`） |

**这解释了三个实测现象**：

1. **CPU 占 2.2 核**：ggml 图执行在 CPU 上跑 RoPE、softmax、KV cache 拼接、采样，
   只有大矩阵乘交给 NPU；`ggml_cpu_has_sve` 说明它会用 SVE 向量指令；
2. **NPU 利用率 <5%**：NPU 只被调用做大 matmul，层间同步与数据搬运占了大头；
3. **decode 带宽 11 GB/s**：权重按块流式读入，受 LPDDR4X 有效带宽限制，与实测一致。

> 这也指明了优化方向：**减少 NPU↔CPU 往返与数据搬运**，而不是调 NPU 频率。

---

## 5. `.rkllm` 容器结构（实测）

> **重要更正（2026-12-06 12:10）**：本节此前把"文件里能 grep 到的明文张量名"当成目录，
> 现已确认文件里有**两套独立结构**，完整规格见 [rkllm-format.md](rkllm-format.md)：
>
> 1. **目录（5.9 MB 处）**：291 项，名字是 **XOR 掩码**的 GGUF 命名，带 dims/type/offset —— 这才是存储目录；
> 2. **明文名字区（约 279 MB 处）**：679 个唯一名、带 `_A/_B/_C` 后缀 —— 这是**运行时算子表**（NPU matmul 三操作数）。
>
> 所以"没有 token_embd"只对算子表成立；目录里 `token_embd.weight` 明确存在。
> 下面 679/504/记录大小等数字描述的是算子表，不是存储目录。

> 原 `tools/rkllm_dump.py` 已删除：它扫的是运行时算子表的明文名，不是存储目录，
> 结论在下方"重要更正"里已校正。目录请用 `tools/rkllm_fmt.py`。
> 下表的 679/504/记录大小等数字仍成立，但描述对象是**算子表**。

```
头部: magic = 0x36b3eeda   version = 3
```

| 指标 | FP16 | W8A8 | W4A16 |
|---|---|---|---|
| 文件大小 | 1214.8 MiB | 747.1 MiB | 587.3 MiB |
| 名字出现次数 | 1420 | 1420 | **1708** |
| **唯一张量名** | **679** | **679** | **679** |
| 名字区跨度 | 0.58 MiB | 0.57 MiB | **1.93 MiB** |
| 平均每条记录 | 428.9 B | 422.4 B | **1182.8 B** |

三条硬结论：

1. **三档的张量名集合完全相同（679 个）** → 量化不改变图的拓扑，只改变每个张量的存储格式；
2. **每个权重被拆成 4 个张量**：`xxx.weight` + `_A` + `_B` + `_C`
   （对应 `MatMulParams` 的 `InputA / InputB / OutputC`，是 NPU matmul 的三操作数约定），
   24 层 × 7 个矩阵 × 4 = 672，加上 `matmul_qkv` / `matmul_qk` 等融合算子 = 679；
3. **W4A16 的元数据是 FP16 的 2.8 倍**（1183 B vs 429 B/条）——这就是 `group_size=128` 分组量化参数的体积：
   每 128 个权重一组 scale（+zero），组越小元数据越多。**组大小不是免费的**。

另外：
- 名字表里**没有 `token_embd.weight`**，只有 `output.weight` **[推断]**：词表检索在 CPU 侧完成，
  NPU 只负责 lm_head 计算；这也解释了 fp16 文件为何比源模型大（词表被展开/复制）；
- 命名沿用 **GGUF 风格**（`blk.N.ffn_gate.weight`），与 §3.4 的推断互相印证；
- 融合算子 `matmul_qkv`（Q/K/V 一次算）、`matmul_qk`（Q·Kᵀ）说明注意力做了专门优化，
  而不是逐个小 matmul 提交。

---

## 6. 发现的优化空间（按性价比排序）

| # | 发现 | 可操作项 | 预期效果 | 风险 |
|---|---|---|---|---|
| 1 | 校准集是英文 wikitext（4358 条） | `dataset=` 传中文业务语料 | W8A8 精度显著改善 | 需准备 json 校准集 |
| 2 | 支持分层混合精度 | `hybrid_rate`（0~1）+ `hybrid_thresh/topk` | 关键层保 FP16，精度接近 FP16 而体积仍接近 4bit | 本版本曾报 "hybrid not supported"，需实测 |
| 3 | 分组尺度可调 | `w4a16_g32/g64/g128`、`w8a8_g128~512` | g 越小精度越高、元数据越大 | 体积增加（见 §5 第 3 条） |
| 4 | gdq 结果可缓存 | `quantized_algorithm='gdq'` + `extra_qparams` 复用 | 一次搜索多次复用，精度优于 RTN | 首次转换慢 |
| 5 | NPU 只做大 matmul，层间 CPU 同步多 | 减少上下文长度、避免长 prompt 反复 prefill | TTFT 从 12.5 s 降下来 | 需改业务侧 prompt 策略 |
| 6 | 每权重拆 4 张量（A/B/C） | 合并 QKV（已由 `matmul_qkv` 做了）→ 可关注 MLP 是否可 fuse | 减少算子数 | 需改图，工具链不开放 |

**能立刻做的两条**：
- 用中文校准集重跑 W8A8，对比长文抽取任务的正确率（这是当前实验里 W8A8 漏答 FP16 的直接嫌疑）；
- 用 `w4a16_g64` 对比 `g128`，看 587 MiB → ? 与 tok/s 的变化，验证"元数据换精度"的拐点。

---

## 7. 工具

```bash
# 扫描任意 .rkllm 的张量表（纯标准库，VM/板端均可跑）
python3 tools/rkllm_fmt.py models/qwen2.5-0.5b_w4a16.rkllm     # 291 条目录 + 类型号
python3 tools/rkllm_map.py layout models/qwen2.5-0.5b_w4a16.rkllm   # 区段划分
```

输出字段：头部 magic/version、名字条目数、唯一张量数、名字区跨度、平均记录大小、按种类统计、逐层清单。

---

## 8. 尚未解开的（诚实标注）

1. **1164 B 记录的内部字段**：已确认是定长记录、内部为 32 字节步长的周期性小整数表，
   但字段语义（哪个是 scale、哪个是 group 索引）未解出——需要更多样本做差分或抓工具链内部写盘调用；
2. **权重 blob 的排布**：未定位"张量名 → 权重偏移"的映射；间接证据是名字区之后紧跟 fp32 数据；
3. **NPU job 的真实提交序列**：`llmFbs/JobSubmit` 表存在，但运行时未提供导出开关
   （`RKLLM_DUMP_LEVEL` 实测无效），只能靠 `RKLLM_LOG_LEVEL` 的零散日志。

要继续深挖，最省力的路径是：抓一次 `librkllmc.so` 的 `write` 系统调用（`strace -e write`）
看它按什么顺序把哪段内存写成文件——这样容器布局可以完全确定，而不必靠猜。

---

## 9. 一句话总结

"调库看不到实现"这件事只对了一半：**算法实现是闭源的，但它的产物是开放的**。
`.rkllm` 里的 679 个张量名、1183 B 的分组参数量、wikitext 校准集、ggml 符号，
已经足够回答"它到底量化了什么、怎么跑的、下一步该调哪里"——这些才是优化部署真正需要的信息。
