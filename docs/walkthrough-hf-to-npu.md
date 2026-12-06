# 从 Hugging Face 权重到 RK3576 NPU：端到端代码与数学走查

> 本文以 **Qwen2.5-0.5B-Instruct** 为例，把"HF 权重 → 我们自己的量化包 → 板端 CPU+NPU 推理"完整串起来。
> 每个变量、文件名、函数在**首次出现时给出定义**；每个矩阵标注维数与各维含义。
>
> **一处术语更正**：你提到"CPU+GPU 协同"。本工程面向 RK3576，**这块板没有可用的 GPU 推理路径**
> （Mali-G52 只做显示，RKNN 的 LLM 后端也只用 NPU）。真实的异构是 **CPU + NPU（RKNN，6 TOPS）**。
> 下文的"协同"一律指 CPU 与 NPU；若把 NPU 换成 GPU，数据流结构相同，只是 GEMM 的执行者换了。

---

## 0. 名词表（首次出现即解释）

| 名字 | 是什么 |
|---|---|
| `model.safetensors` | HF 的权重文件：一个 JSON 头 + 连续的张量数据块，**零拷贝**可 mmap；命名以 `.weight` / `.bias` 结尾 |
| `config.json` | 结构超参：层数、隐藏维、头数、eps、rope θ 等；**我们的 manifest 就是它的子集** |
| `tokenizer.json` | HF 的分词器：`model.vocab`（字符串→id）、`model.merges`（BPE 合并规则）、`added_tokens`（特殊符号） |
| `input_ids` | 分词结果，`int32[len]`，每个元素是词表下标（0…151935） |
| `hidden` / `H` | 隐藏维 `hidden_size = 896`；所有残差流向量长度 |
| `inner` / `I` | FFN 中间维 `intermediate_size = 4864` |
| `layers` / `L` | 解码层数 `24` |
| `heads` / `heads_q` | 查询头数 `14` |
| `kv_heads` | KV 头数 `2`（GQA：7 个 Q 头共享 1 个 KV 头） |
| `dim` / `D` | 单头维度 `head_dim = 64`（896 / 14） |
| `vocab` / `V` | 词表大小 `151936` |
| `eps` | RMSNorm 的 `rms_norm_eps = 1e-6` |
| `theta` | RoPE 基频 `rope_theta = 1e6` |
| `max_pos` | 最大位置 `32768` |
| `eos_id` | 结束符 `151645`（`<|im_end|>`） |
| `tile` | 我们把一个权重矩阵切成的子块；`Tile{row,col,n,k}` 记它的行偏移、列偏移、行数、列数 |
| `NATIVE` | 权重在设备侧的排布：按 **32×32 块**、块序 `[nb][kb]`、块内行优先；低半字节存偶列 |
| `pkg9` | 量化包目录（571 MB），我们自定义格式，命名 `qwen-w4a8-cpp-v1` |
| `A / B / C` | 一次矩阵乘的三方：`A` 激活、`B` 权重、`C` 结果（RKNN API 的命名） |
| `M / K / N` | 矩阵乘的 3 个维度：`C[M,N] = A[M,K] × B[K,N]` |

---

## 1. Hugging Face 的原始结构

### 1.1 目录

```
models/Qwen2.5-0.5B-Instruct/
├── config.json            # 结构超参（见 1.2）
├── model.safetensors      # 全部权重，bfloat16，约 976 MB
├── tokenizer.json         # BPE 词表 + 合并规则 + 特殊 token
├── tokenizer_config.json  # 含 chat_template（ChatML）
└── generation_config.json # eos、max_new_tokens 等
```

### 1.2 `config.json` 里真正决定尺寸的字段

| 字段 | 值 | 决定了什么 |
|---|---:|---|
| `hidden_size` | 896 | 残差流宽度 `H`；所有 norm/线性层的输入维 |
| `intermediate_size` | 4864 | FFN 中间宽度 `I`；`gate/up` 的输出维、`down` 的输入维 |
| `num_hidden_layers` | 24 | 重复的 Transformer 层数 `L` |
| `num_attention_heads` | 14 | Q 的头数；每头 `D = 896/14 = 64` |
| `num_key_value_heads` | 2 | KV 头数 → GQA 分组比 `14/2 = 7` |
| `vocab_size` | 151936 | 词表行数 `V`；embedding 的行数、logits 的长度 |
| `rms_norm_eps` | 1e-6 | RMSNorm 分母的稳定项 |
| `rope_theta` | 1e6 | RoPE 角频率基数 |
| `max_position_embeddings` | 32768 | 位置上限（决定 KV cache 的最大长度） |
| `tie_word_embeddings` | true | **词表头与 embedding 共用同一张矩阵**（这决定了我们只存一份表） |

### 1.3 `model.safetensors` 的张量表

| 张量名 | 形状 | 元素数 | 作用 |
|---|---|---:|---|
| `model.embed_tokens.weight` | `[151936, 896]` | 136,134,656 | 词嵌入表；也是词表头（tied） |
| `model.layers.i.input_layernorm.weight` | `[896]` | 896 | 注意力前 RMSNorm 的增益 |
| `model.layers.i.post_attention_layernorm.weight` | `[896]` | 896 | FFN 前 RMSNorm 的增益 |
| `model.layers.i.self_attn.q_proj.weight` | `[896, 896]` | 802,816 | Q 投影 |
| `.q_proj.bias` | `[896]` | 896 | Q 偏置 |
| `.k_proj.weight` | `[128, 896]` | 114,688 | K 投影（128 = 2 头 × 64） |
| `.v_proj.weight` | `[128, 896]` | 114,688 | V 投影 |
| `.o_proj.weight` | `[896, 896]` | 802,816 | 输出投影 |
| `model.layers.i.mlp.gate_proj.weight` | `[4864, 896]` | 4,358,144 | SwiGLU 的门 |
| `.mlp.up_proj.weight` | `[4864, 896]` | 4,358,144 | SwiGLU 的值 |
| `.mlp.down_proj.weight` | `[896, 4864]` | 4,358,144 | FFN 输出投影 |
| `model.norm.weight` | `[896]` | 896 | 最终 RMSNorm 增益 |

参数量核算：

```
每层 = q 802,816 + k 114,688 + v 114,688 + o 802,816 + 3×4,358,144 + 2×896
     = 14,909,440
24 层 = 357,826,560
+ embedding 136,134,656 + final norm 896
= 493,962,112  ≈ 0.494 B      （bf16 存储 ≈ 988 MB）
```

### 1.4 PyTorch 里的数据流（维度视角）

```
input_ids  [T]                      T = token 数
   │ embedding 查表
x  [T, 896]                         每行是一个 token 的残差流
   │ × 24 层
   │   h = RMSNorm(x)                [T, 896]
   │   q = h·Wqᵀ + bq                [T, 896]   （14 头 × 64）
   │   k = h·Wkᵀ + bk                [T, 128]   （2 头 × 64）
   │   v = h·Wvᵀ + bv                [T, 128]
   │   q,k ← RoPE(pos)               按位置旋转
   │   att = softmax(q·kᵀ/√64)·v      [T, 896]  （GQA：7 个 Q 头看同一个 KV 头）
   │   x = x + att·Woᵀ               [T, 896]
   │   h = RMSNorm(x)
   │   g = silu(h·Wgᵀ) ⊙ (h·Wuᵀ)      [T, 4864]
   │   x = x + g·Wdᵀ                  [T, 896]
   │ RMSNorm + 词表头
logits [T, 151936]  → 取最后一行 → argmax → next_id
```

---

## 2. 我们如何拆解它

### 2.1 三类算子，各归谁执行

| 类别 | 具体算子 | 执行者 | 理由 |
|---|---|---|---|
| **大矩阵乘**（占参数 99.9%） | `q/k/v/o`、`gate/up/down`、词表头 | **NPU**（`rknn_matmul`，`INT8×INT4`） | 只有它能吃下 178 MB 权重的带宽与 6 TOPS 算力 |
| **逐元素 / 小算子** | RMSNorm、RoPE、softmax、SiLU、残差加、argmax | **CPU**（标量 + NEON） | 数据量小（896~4864），搬去 NPU 的固定开销（≈70 µs/次）比计算本身还贵 |
| **状态** | KV cache、激活缓冲 | **CPU 内存** | 每步都要改，留在本地最省 |

**为什么不用 GPU**：RK3576 的 Mali-G52 没有可用的通用计算后端；RKNN 的 LLM 路径只走 NPU。

### 2.2 每个 HF 张量被改写成什么

| HF 张量 | 处理 | 落到包里的文件 | 谁读它 |
|---|---|---|---|
| `embed_tokens.weight [V,H]` | ① 原样存 **bf16**；② 按行量化成 **int8** 并分块 | `embedding.bf16`（272 MB）、`head.<i>.w8` + `head.<i>.scale`（136 MB） | ① CPU 查表；② NPU 词表头 |
| 7 个投影（`q/k/v/o/gate/up/down`） | **int4**，每输出行一个 scale，按 NATIVE 布局打包 | `model.layers.i.<proj>.<row>.<col>.w4` + `.scale` + `.bias.f32` | NPU |
| 两个 RMSNorm 增益 | 转 **fp32**，不量化 | `model.layers.i.input_layernorm.weight.f32` 等 | CPU |
| `model.norm.weight` | 转 fp32 | `model.norm.weight.f32` | CPU |
| `config.json` | 抽子集写 manifest | `manifest.json`（`format`、`rms_norm_eps`、`rope_theta`、`eos_token_id` 等） | 运行时校验 |
| `.ref` 文件 | 导出时算好的整数参考输出（用于 `check` 对拍） | `model.layers.i.<proj>.ref` | 仅自检 |

**量化公式**（int4，逐输出行）：

```
s_row = max_j |W[row, j]| / 7            # 每个输出行一个 fp16 scale
q     = clamp(round(W[row, j] / s_row), -8, 7)   # 4 bit 有符号
W'    = q · s_row                        # 反量化（NPU 不做，CPU 侧做）
```

**激活量化**（int8，逐 token 逐行）：

```
s_a = max_k |x[k]| / 127
x_q = clamp(round(x[k] / s_a), -127, 127)
y   = (Σ_k x_q[k] · q[k]) · s_a · s_row   # 整数累加在 NPU，两个 scale 在 CPU 乘
```

> 关键点：RKNN 的 `A` 只支持 **per-layer** 一个 scale，但**乘回哪个 scale 由我们决定**。
> 因此批量 prefill 时，每行各自归一化、CPU 侧按行乘回自己的 `s_a` —— 数学上等价 per-row 量化，
> 这是能把 `M` 做到 64 的原因。

### 2.3 包结构 `pkg9` 逐个文件

| 文件 | 大小 | 含义 |
|---|---:|---|
| `manifest.json` | <1 KB | 格式标签 `qwen-w4a8-cpp-v1` + 结构超参 + `clip` |
| `embedding.bf16` | 272,269,312 B | `[151936, 896]` bf16 词表，**mmap 只读**，CPU 查表用 |
| `model.norm.weight.f32` | 3,584 B | 最终 RMSNorm 增益 `[896]` fp32 |
| `model.layers.i.input_layernorm.weight.f32` | 3,584 B | 每层注意力前 norm |
| `model.layers.i.post_attention_layernorm.weight.f32` | 3,584 B | 每层 FFN 前 norm |
| `model.layers.i.self_attn.{q,k,v,o}_proj.<row>.<col>.w4` | 见下 | int4 权重块 |
| `model.layers.i.mlp.{gate,up,down}_proj.<row>.<col>.w4` | 见下 | int4 权重块 |
| `model.layers.i.<proj>.scale` | 4·n B | 每输出行一个 fp32 scale |
| `model.layers.i.<proj>.bias.f32` | 4·n B（仅 q/k/v） | fp32 偏置 |
| `model.layers.i.<proj>.ref` | 4·n B | 导出时的整数参考结果（自检用） |
| `head.<i>.w8` / `head.<i>.scale` | 4096×896 B / 16 KB | 词表头 int8 块（每 4096 行一块，共 38 块） |

**分块规则**（`tiles(n, k)`，`model.hpp`）：`max_rows = 8192`、`max_cols = 4096`。

| 投影 | n × k | 块数 | 文件名里的 `<row>.<col>` |
|---|---|---:|---|
| q / o | 896 × 896 | 1 | `0.0` |
| k / v | 128 × 896 | 1 | `0.0` |
| gate / up | 4864 × 896 | 1 | `0.0` |
| down | 896 × 4864 | 2 | `0.0`、`0.4096`（K 超过 4096 被切开） |
| 词表头 | 151936 × 896 | 38 | `head.<起始行>` |

> 为什么 `down` 要切、其它不切：K = 4864 放进单个 tile 时，NPU 的整数结果与参考不一致
> （实测 `integer reference mismatch`），而 K ≤ 4096 正常。这是**实测出来的硬约束**，不是猜测。

### 2.4 NATIVE 布局：为什么是 32×32 的块

NPU 的权重不是按行连续存的，而是按 **32×32 的子矩阵块**排布：

```
一块 tile（n 行 × k 列）的字节序 =
  for 行块 nb (32 行) :
    for 列块 kb (32 列) :
      for 行 r (32) :
        for 列 c (32, 每步 2) :
          一个字节 = 低半字节(偶列) | 高半字节(奇列)

每个 tile 的字节数 = n · k / 2      （4 bit = 半个字节）
```

32 这个数来自硬件 tile 粒度与对齐要求（`int4` 要求 K 按 32 B、N 按 64 B 对齐；896×4bit = 448 B，
4864 行 × 4 bit = 2432 B，均满足）。板端实测：按此布局喂数据，168 个投影的
**304,128 个 int32 输出与参考逐一相等**。

---

## 3. 数学与代码逐一对照

### 3.1 RMSNorm（`Decoder::norm` / `norm_rows`）

```
xᵢ' = xᵢ / sqrt( mean(x²) + eps ) · wᵢ
```

| 端 | 代码 | 维数 |
|---|---|---|
| 单 token | `Vec Decoder::norm(const Vec &x, const Vec &w)` | `x:[896] → out:[896]` |
| 批处理 | `norm_rows(float *x, int m, ...)` | `x:[m,896] → 原地` |

### 3.2 RoPE（`rotate`）

对每个头内 64 维，按 (d, d+32) 配对旋转：

```
θᵢ = pos · Θ^(-2i/64)               Θ = rope_theta = 1e6，i ∈ [0, 32)
q'[d]    = q[d]·cosθᵢ - q[d+32]·sinθᵢ
q'[d+32] = q[d+32]·cosθᵢ + q[d]·sinθᵢ
```

| 变量 | 维数 | 含义 |
|---|---|---|
| `q` | `[896]` = 14 头 × 64 | 单 token 的 Q |
| `cs, sn` | `[32]` | 半维度的 cos/sin（14 个头共用同一组，因为位置相同） |
| `rotate(q, cs, sn)` | 原地 | 每 64 维一段做上述旋转 |

### 3.3 GQA 注意力（`attend_head`）

```
scores[t] = ( q_h · K[t, h/7] ) / sqrt(64)          t = 0…pos
p         = softmax(scores)
out_h     = Σ_t p[t] · V[t, h/7]
```

| 变量 | 维数 | 含义 |
|---|---|---|
| `q_h` | `[64]` | 第 h 个查询头 |
| `K[t]` | `[2, 64]` | 第 t 个位置的 KV（两个 KV 头） |
| `koff = h/(14/2)·64` | 标量 | 第 h 个 Q 头对应的 KV 头偏移（0 或 64） |
| `scores` | `[T_cache]` | 该头对历史所有位置的打分 |
| `out` | `[896]` | 14 个头拼回 |

### 3.4 SwiGLU（`step` 内联）

```
g = gate_proj(h)                 [4864]
u = up_proj(h)                   [4864]
a = silu(g) ⊙ u                  [4864]     silu(v) = v / (1 + e^(-v))
x += down_proj(a)                [896]
```

### 3.5 一次 NPU 矩阵乘（`Backend::multiply`）

```
C[M, N] = A_int8[M, K] × B_int4[K, N]
y[r, i] = C[r, i] · s_a[r] · s_w[i] + bias[i]
```

| 变量 | 维数 | 含义 |
|---|---|---|
| `A` | `[M, K]` int8 | M 个 token 的激活（K = 该层的输入维） |
| `B` | `[K, N]` int4 | 权重块（N = 输出维） |
| `C` | `[M, N]` int32 | 未缩放的整数累加 |
| `s_a` | `[M]` | 每行的激活 scale |
| `s_w` | `[N]` | 每输出行的权重 scale |

调用序列（同步、无异步队列）：

```
memcpy(A 缓冲)  →  rknn_mem_sync(TO_DEVICE)  →  rknn_matmul_run  →  rknn_mem_sync(FROM_DEVICE)  →  读 C
```

---

## 4. 端到端：输入一句 prompt「你好」

### 4.1 分词：`main.cpp:run` → `Tokenizer::encode`

| 步骤 | 函数 | 做什么 | 维数/结果 |
|---|---|---|---|
| ① 套模板 | `Tokenizer::encode(text, raw=false)` | 拼 ChatML：`<|im_start|>system\n…<|im_end|>\n<|im_start|>user\n` + 原文 + `<|im_end|>\n<|im_start|>assistant\n` | 字符串 |
| ② 切出特殊 token | 同上（`added` 表扫描） | 找到 `<|im_start|>` 等 4 个特殊串，先取 id | 4 个特殊 id |
| ③ NFC 归一 | `encode_normal` → `g_utf8_normalize` | 统一 Unicode 组合形式 | 字符串 |
| ④ 正则分片 | `g_regex_match`（Qwen 的 `\p{L}+|\p{N}+|…`） | 切成"词块"（中文按字、英文按词、数字、符号） | 片段列表 |
| ⑤ 字节映射 | `encode_piece` → `byte_id[]` | 每个 UTF-8 字节 → 一个初始符号 id | `[len]` |
| ⑥ BPE 合并 | `encode_piece` 循环 | 反复找 rank 最小的相邻对合并，直到无可合并 | `[n_ids]` |
| 输出 | `encode` 返回 | `ids` | **`[30]`**（"你好" 2 个中文块 + ChatML 模板 28 个特殊 token；板端实测 `prompt_ids` 长度 = 30） |

> `ids` 的每一维含义：第 i 个 token 在 151936 词表里的下标。

### 4.2 构造：`Decoder::Decoder(dir, kv8, head_bits)`

| 步骤 | 代码 | 内存/设备变化 |
|---|---|---|
| 读 manifest | `json_file(dir/"manifest.json")` | 校验 `format`、取 `eps/theta/limit/eos` |
| mmap 词表 | `Mapped::open(dir/"embedding.bf16")` | `embed` 指针指向 `[151936, 896]` bf16，**不占匿名内存** |
| 读最终 norm | `read_array<float>(.../model.norm.weight.f32)` | `[896]` |
| 逐层建线性层 | `Fused qkv` + `Linear o/gate/up/down` | 先读 int4 载荷到 host，再 `upload()` 到设备，随后释放 host 副本 |
| 建词表头 | `Head(dir, vocab, hidden, 8, backend)` | 38 个 int8 tile 直接读包 → 上传设备 |
| 设备上下文 | `Backend::Context::init(k,n,bits,m)` | 每个 tile 建 **两个** context（`M=1` 与 `M=64`），A/C 各一套、**B 各一份** → 设备侧权重占两份：24 层 × 6 块 × 2 + 词表头 38 = **326 个 context** |

### 4.3 批量 prefill：`Decoder::prefill(ids)`

prompt 有 30 个 token，`kBatch = 64` → **1 个 chunk，`m = 30`**（不足 64 的行补零）。

先把 36 个 id 变成激活矩阵：

```
x[r, d] = bf16(embed[ ids[r], d ])          x: [64, 896]（r=0…29 有效，其余行补 0）
```

然后逐层（共 24 层）执行以下 8 步。右列是维数。

| # | 操作 | 代码 | 维数 |
|---|---|---|---|
| 1 | 注意力前 RMSNorm | `norm_rows(h, m, layer.attention_norm, eps)` | `h: [64,896]` |
| 2 | **QKV 融合投影** | `layer.qkv->forward(backend, h, m, fused)` | `fused: [64,1152]`（896+128+128） |
| 3 | 拆回三段 | `std::copy` 三段 | `q:[64,896]`、`k:[64,128]`、`v:[64,128]` |
| 4 | RoPE（逐行位置 `base+r`） | `rotate(qrow, cs, sn)`、`rotate(krow, cs, sn)` | 每行 `[896]` / `[128]` |
| 5 | 写 KV cache | `layer.cache.emplace_back(CachedTensor(k), CachedTensor(v))` | 每个位置 `[128]` |
| 6 | 注意力（逐行、因果） | `attend_upto(qrow, layer, base+r+1)` | 每行输出 `[896]` → `att:[64,896]` |
| 7 | 输出投影 + 残差 | `layer.linear[0].forward_batch(...)` | `[64,896]` |
| 8 | FFN：norm → gate/up → silu → down → 残差 | `norm_rows` + `linear[1]/[2]` + 内联 silu + `linear[3]` | `gate/up:[64,4864]`、`down:[64,896]` |

第 2 步内部（`Linear::forward_batch`，这是 CPU+NPU 交接的关键）：

```
① 每行求 scale：s[r] = max_j |h[r,j]| / 127                    O(m·896)
② 量化：q[r,j] = clamp(round(h[r,j]/s[r]), -127, 127)          q: [64, 896] int8
③ 逐个 tile 调 NPU：C = q × B                                 C: [64, 1152] int32
④ 反量化 + 加偏置：y[r,i] = C[r,i]·s[r]·s_w[i] + b[i]          y: [64, 1152]
```

第 6 步内部（纯 CPU）：

```
对 14 个头：
  scores[t] = (q_head · K[t]) / 8          t = 0…base+r      → [pos+1]
  p = softmax(scores)                                          → [pos+1]
  out_head = Σ p[t]·V[t]                                       → [64]
拼接 14 个头 → att 行                                          → [896]
```

### 4.4 词表头与选词

```
hidden_state = RMSNorm(x[最后一行], model.norm.weight)     [896]
logits       = Head::forward(backend, hidden_state)        [151936]
  内部：逐行量化 x → [896] int8；38 个 tile 各算 4096 行 → [151936] int32
        y[v] = C[v]·s_a·s_w[v]
next_id      = argmax(logits)                              int
```

### 4.5 解码循环：`Decoder::step(id)`

与 prefill 相同的 8 步，但 `m = 1`：`q:[1,896]`、`k/v:[1,128]`、`att:[1,896]`。
每步追加一个 KV 位置，`positions()` 从 36 → 37 → …；到 `eos_id` 或达到 `--steps` 停止。

### 4.6 全流程时序（一次生成 12 个 token）

| 阶段 | 调用数 | 说明 |
|---|---:|---|
| 构造 | 326 个 context、约 630 MB 上传（权重两份 + 词表头一份） | 启动 ≈ 4.2 s（读包 + mmap + 上传） |
| prefill（30 token，1 chunk） | 24 层 × 6 次 = **144** | 每次 64 行（含补零）；TTFT ≈ 0.60 s |
| 每个新 token | 24 层 × 6 次 + 38（词表头） = **182** | 每 token ≈ 60–68 ms |

---

## 5. 维度总表

| 张量 | 维数 | 每一维的含义 |
|---|---|---|
| `ids` | `[T]` | token 下标序列，`T` = prompt 长度 |
| `x` | `[T, 896]` | 每行一个 token 的残差流 |
| `q` | `[T, 896]` | 14 头 × 64 维，按头拼接 |
| `k`, `v` | `[T, 128]` | 2 个 KV 头 × 64 维 |
| `K_cache` | `[T_cache, 128]` | 历史所有位置的 K；行=位置，列=KV 维 |
| `scores` | `[T_cache]` | 某头对历史位置的打分 |
| `att` | `[T, 896]` | 注意力输出，按头拼接 |
| `gate`, `up` | `[T, 4864]` | FFN 中间表示 |
| `logits` | `[151936]` | 每个候选 token 的分数 |
| `W_q` | `[896, 896]` | 行=输出维，列=输入维（PyTorch 约定） |
| `W_k` | `[128, 896]` | 输出只有 128（2 头 × 64） |
| `W_down` | `[896, 4864]` | 行=输出 896，列=输入 4864 |
| `embed` | `[151936, 896]` | 行=词，列=隐藏维 |

---

## 6. 账本：字节、调用、耗时

| 项 | 数值 | 来源 |
|---|---:|---|
| 权重 int4 | 178.9 MB | 357,826,560 × 0.5 B |
| 词表头 int8 | 136.1 MB | 151,936 × 896 × 1 B |
| **每 token 必读字节** | **315 MB** | 178.9 + 136.1 |
| DRAM 带宽 | ≈ 11 GB/s | 微基准反解（`probes/mm_bench.cpp`） |
| 理论下界 | 28.6 ms/token | 315 MB ÷ 11 GB/s |
| 实测 decode | 60–68 ms/token（14.5–16.4 tok/s） | `tools/bench_external.py` |
| 单次 NPU 调用 | ≈ 70 µs + 字节/11 GB/s | 同上 |
| prefill 每 token 调用 | 2.25 次 | 144 次 / 64 token（按代码结构推算；程序内的 `tile_calls` 计数器口径待校准，勿直接引用） |
| RSS | 626 MiB | mmap 词表（按需驻留）+ 设备权重两份（356 MB）+ 词表头 136 MB |
| 启动 | 4.19 s | 读包 + 上传 |

---

## 7. 术语速查

| 名字 | 位置 | 一句话 |
|---|---|---|
| `run` | `main.cpp` | 解析命令 → 分词 → 构造 → prefill → 解码循环 |
| `Tokenizer::encode` | `tokenizer.cpp` | ChatML + 特殊 token + NFC + 正则 + BPE |
| `Decoder::prefill` | `decoder.cpp` | 批量（M=64）逐层前向，写 KV |
| `Decoder::step` | `decoder.cpp` | 单 token（M=1）逐层前向，写 KV |
| `Decoder::logits` | `decoder.cpp` | 词表头 → 151936 维打分 |
| `attend_head` | `decoder.cpp` | 单个注意力头：打分 → softmax → 加权求和 |
| `Linear::forward_batch` | `matmul.cpp` | 逐行量化 + 逐 tile 调 NPU + 反量化 |
| `Fused::forward` | `matmul.cpp` | q/k/v 一次调用算完（N=1152） |
| `Head::forward` | `matmul.cpp` | 词表头的 38 个 int8 tile |
| `Backend::multiply` | `matmul.cpp` | 一次 RKNN 调用：写 A → sync → run → 读 C |
| `tiles()` | `model.hpp` | 按 `max_rows/max_cols` 切块 |
| `Mapped` | `model.hpp` | 只读 mmap 包装（词表用） |
| `CachedTensor` | `decoder.cpp` | KV cache 的一个位置（fp32 或 int8+scale） |
