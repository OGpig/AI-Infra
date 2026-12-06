# 实验：自研转换链路与自研量化（own pipeline）

- **实验 ID**：`exp-20261206-own-quant`
- **日期**：2026-12-06
- **目标**：验证"不再只调库"——用我们自己的代码
  ① 从 HF 权重**写出**一个板端可加载的 `.rkllm`（FP16）；
  ② 用**自己的量化算法**量化权重，同样在板端跑起来，并给出可量化的质量指标。

> 前置：容器格式见 [rkllm-format.md](rkllm-format.md)；量化原理见 [quantization.md](quantization.md)。
>
> **注意**：本文记录的是"先打通链路"的阶段成果。其中的自研量化/评估脚本
> （原 `tools/rkllm_quant.py`、`tools/eval_quant.py`）已迁移并升级为
> [research/rkllm-codec](../research/rkllm-codec/) 下的 `quantize.py` / `sim_eval.py`；
> 下文命令保留原样以对应当时的实验记录。

---

## 0. 结论

| 项 | 结果 |
|---|---|
| 自研 fp16 写出器 | **与厂商产物 SHA256 完全相同**（`4df93987…`），且改写后仍能正常推理 |
| 自研 int4 量化（g128） | 板端可加载运行，但**质量明显下降**：PPL 22.11 → 29.21（+32%） |
| 最好配置（g64 + 裁剪搜索） | PPL 27.26（+23%），比 g128 好 9 个百分点，g32 不再提升 |
| 差距根因 | 厂商在量化前做了**按通道平滑变换**（norm / V bias 被改写，比值非恒定），我们没做 |

---

## 1. 自研 FP16 写出器

### 1.1 做法

`tools/rkllm_write.py` 把文件拆成两类区域：

| 区域 | 处理方式 | 大小 |
|---|---|---|
| 头部 + 28 条元数据 + 291 条目录 | 原样搬运（私有语义，不猜） | 5.95 MB |
| 词表副本 #1（行优先） | **自己从 HF 生成** | 272.27 MB |
| 121 个 1-D 张量 | 原样搬运（其中 72 个被工具链改过，无从重建） | 286 KB |
| 前缀 / 地址表 | 原样搬运（未解） | 7.34 MB |
| 168 个线性权重 | **自己分块生成**（16×32，K 每 4096 分段） | 715.65 MB |
| 词表副本 #2（分块） | **自己生成** | 272.27 MB |
| 尾注 | 原样搬运 | 28 B |

即 **1.26 GB / 1.27 GB 的字节由我们算出**，耗时 20 秒。

### 1.2 验证一：字节一致

```
模板 4df93987a77d6e70aa2e0a895a986728f6c9b5fc4d8fbcea9d8cc9d67f2c1313
新文件 4df93987a77d6e70aa2e0a895a986728f6c9b5fc4d8fbcea9d8cc9d67f2c1313
大小与模板一致: True
```

**完全相同**——说明 FP16 档的写盘逻辑已被完整复刻。

### 1.3 验证二：改一处，仍能正常推理

只做 SHA 相同只能证明"抄对了"，不能证明"我们写的文件运行时认"。于是做了一份**扰动版**：
把 `blk.0.attn_k.weight` 乘 0.5 后重新分块写入（SHA 变为 `42ce8334…`），推板上跑同一道题：

```
厂商原版 fp16 : 注意力机制是一种神经网络技术，用于在处理大量数据时，将输入信息分发到不同的处理节点上…
我们写出的文件: 注意力机制是一种神经网络技术，用于在处理大量数据时提高模型的性能和效率。
```

两份都能加载、都通顺，且措辞按扰动方向发生了变化 → **我们的写出器产出的是合法可运行模型**。

---

## 2. 自研量化算法

### 2.1 算法

`research/rkllm-codec/quantize.py`（原 `tools/rkllm_quant.py`）：分组对称仿射量化 + 裁剪搜索

```
s_g = α_g · max|x_g| / 7            (4bit)
q   = clip(round(x / s_g), −8, 7)
ẑ   = q · s_g
α_g ∈ {0.50, 0.55, …, 1.00}，逐组取使 MSE 最小的 α（"裁剪搜索"）
```

- 权重按输入维每 `g` 个一组，组内独立 scale；
- 词表与 norm 保持 FP16（与厂商一致）；
- 量化后**反量化回 FP16** 写入容器——因为 `type=112`（W4A16）的打包编码尚未破解（见 [rkllm-format.md §5](rkllm-format.md)）。

### 2.2 逐张量误差（g=128，168 个矩阵）

| 指标 | 均值 | 最差 |
|---|---|---|
| 相对 L2 误差 | **11.43%** | 17.44% |
| 余弦相似度 | **0.9934** | 0.9847 |

单张量看"很像"，但 24 层连乘后误差会累积——所以必须看 PPL（下一节）。

### 2.3 困惑度（客观指标）

在 wikitext 前 2 段 × 128 token 上算 next-token loss（CPU, fp32）：

| 配置 | PPL | 相对 FP32 |
|---|---|---|
| FP32 基线 | **22.11** | — |
| int4 g128 + 裁剪搜索 | 29.21 | **+32.2%** |
| int4 g64 + 裁剪搜索 | **27.26** | **+23.3%** |
| int4 g32 + 裁剪搜索 | 27.25 | +23.3% |
| int4 g128 纯 RTN（α=1） | 31.03 | +40.4% |

三条结论：

1. **裁剪搜索值 8 个百分点**（40.4% → 32.2%），是最便宜的收益；
2. **分组变细在 g=64 处饱和**（g32 无提升）——与"误差 ∝ 组内动态范围"一致，再细只是元数据变多；
3. 即使最优也有 **+23%**，说明**误差补偿或平滑是必需项**，而不是可选优化。

### 2.4 板端实测（同一道题，三方对比）

```
FP16 原始  : 注意力机制是一种神经网络技术，用于在处理大量数据时，将输入信息分发到不同的处理节点上…
厂商 W4A16 : 注意力机制是一种用于神经网络的机制，它通过分层和自适应地调整每个层的权重来学习复杂的特征表示。
我们 INT4  : 注意机制是一种在深度学习中用于捕捉不同层特征的结构，通常包括多个隐含层和显层。
```

我们的输出出现"注意机制"（掉字）与"显层"（生造词）—— 与 +32% PPL 吻合。
性能方面与 FP16 相同（8.5 tok/s / RSS 1368 MB），因为本版仍是 FP16 存储，**没有体积收益**。

---

## 3. 差距根因：厂商做了平滑变换

[rkllm-format.md §5](rkllm-format.md) 记录过：W4A16 里 121 个 1-D 张量有 **72 个数值被改**（V bias、attn_norm、ffn_norm）。
我们对比了"配置文件里的值 / HF 原值"：

| 张量 | 比值 min / 中位 / max | 比值标准差 |
|---|---|---|
| `blk.0.attn_norm.weight` | 0.5525 / 1.2780 / 1.8099 | 0.195 |
| `blk.0.ffn_norm.weight` | 0.5967 / 1.4177 / 1.6759 | 0.123 |
| `blk.0.attn_v.bias` | 0.6373 / 1.2516 / 1.6605 | 0.150 |

**比值不是常数**（跨度 0.55–1.81，标准差 0.12–0.19），而是**逐通道的平滑系数**：
把激活侧难量化的离群通道"搬"到权重侧（SmoothQuant 思路），norm 权重与 V bias 正是承担这个搬运的位置。
V bias 是 128 维（= V 的输出通道），也正好对上。

我们的量化是在**未平滑**的空间做的，所以离群通道把整组 scale 撑大，小权重被压成 0——
这就是 +23% 到 +32% 的来源，而不是分组或 alpha 的问题。

---

## 4. 下一步（明确可执行）

1. **把平滑补上**：从厂商文件里的 1-D 张量反推每层输入通道的 scale `s_i`，
   量化时用 `W·diag(s)`，同时用厂商已平滑的 norm 权重（我们容器里本来就是它们）保持数学等价；
2. **加误差补偿**：按 GPTQ 的列序逐列量化，把误差分摊到未量化列（目标是最小化 `‖WX−ŴX‖²`）；
3. **破解 type=112 打包**（受控小模型实验，见 [rkllm-format.md §5.3](rkllm-format.md)），
   才能把"量化后的 int4"真正写成 4bit，拿到 587 MiB 与带宽收益；
4. 每步都用 `tools/eval_quant.py` 的 PPL 做回归，避免"看起来通顺"的错觉。

---

## 5. 复现命令

```bash
# [VM] 自研 fp16 写出（字节校验）
python tools/rkllm_write.py --template build/rkllm/qwen2.5-0.5b_fp16.rkllm \
    --hf models/Qwen2.5-0.5B-Instruct --out build/rkllm/own_fp16.rkllm

# [VM] 扰动版（证明是另一份文件且可运行）
python tools/rkllm_write.py ... --out build/rkllm/own_fp16_pert.rkllm \
    --perturb blk.0.attn_k.weight=0.5

# [VM] 自研 int4 量化 → FP16 容器
python tools/rkllm_quant.py --template build/rkllm/qwen2.5-0.5b_fp16.rkllm \
    --hf models/Qwen2.5-0.5B-Instruct --out build/rkllm/own_q4_fp16.rkllm \
    --bits 4 --group 128 --stats build/rkllm/own_q4_stats.json

# [VM] PPL 评估（不同分组/策略）
python tools/eval_quant.py --model models/Qwen2.5-0.5B-Instruct --bits 4 --group 64 --seqlen 128 --samples 2

# [BOARD] 运行
sh /userdata/ai-infra/scripts/run_qwen_bench.sh   # 或单条 llm_bench
```

---

## 6. 数据文件

| 文件 | 内容 |
|---|---|
| `results/exp-20261206-own-quant.json` | 168 个张量的逐张量误差明细（rmse / rel_l2 / cos） |
| `results/exp-20261206-own-quant-ppl_g128.json` | PPL 评估结果与每层误差 |
| `tools/rkllm_write.py` | 自研写出器（可复现 fp16 容器） |
| `research/rkllm-codec/quantize.py` | 自研量化器（baseline/mse/awq/gptq） |
| `research/rkllm-codec/sim_eval.py` | PPL 评估（量化质量的客观尺子） |
