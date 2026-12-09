# 量化方法可行性评估：HQQ / DualQuant 在 RK3576 上能落地吗

> 结论先行：**两个都落不了地，但原因不同。当前硬件上 W8A8 per-row 是质量上限，W4 本质不可用。**

## 一、硬件先摆在这里

`rknn_matmul` 的量化能力：

| 项 | 约束 |
|---|---|
| 支持类型 | `INT8×INT8→INT32`（W8A8）、`INT8×INT4→INT32`（W4A8） |
| **scale 粒度** | **只能 per-row**（每个输出通道一个 scale） |
| group-wise | **不可用**。NPU 一次算完 K=896 只返回一个 int32；group-wise 要按 group 分别累加，除非把 K 切成 7 段跑 7 次 |
| `set_quant_params` | 注释写明 only support INT8×INT8，**不含 INT4 路径** |

**这一条就决定了：任何依赖 group-wise scale 的方法都用不了。**

## 二、两个方法的实际内容

### HQQ（Half-Quadratic Quantization）

- 半二次分裂：交替优化 scale 与 code，等价于解 `min ||W - diag(s)·Q||²`
- 免校准、支持 1-8 bit、量化耗时比 GPTQ 快约 15×
- 论文/社区数据：INT4 下 PPL +0.14（5.68→5.82），接近 GPTQ 的 +0.10

**落不了地的原因**：它的精度来自 **group-wise**（如 group=128）。硬件只给 per-row，HQQ 的核心优势用不上。

### DualQuant（d-Matrix, arXiv 2610.13767）

- 双尺度：per-row 权重 + **per-column 激活 rescale**
- 免校准，通过最小化权重重建 MSE 求 scale，per-column scale 作为副产品
- 目标场景是 **W4A4**（权重和激活都 4bit）

**理论上可以借用**：per-column rescale 是等比例变换
```
x @ Wᵀ  =  (x / s) @ (W · diag(s))ᵀ
```
不改变量化粒度，可以折进权重。

## 三、实测：三种方法全部否定

测试集：wikitext 512 token，window 256，Qwen2.5-0.5B-Instruct

| 方案 | PPL | 相对 FP32 |
|---|---:|---:|
| FP32 基准 | 19.366 | — |
| **W8A8 per-row（当前方案）** | **20.372** | **+5.2%** |
| W4 RTN 朴素 | 51.687 | +166.9% |
| W4 + DualQuant 式列缩放 | 168.161 | **+768.3%（更差）** |
| W4 + AWQ 式 per-channel（α=0.3） | 52.976 | +173.6% |
| W4 + AWQ 式 per-channel（α=0.5） | 59.329 | +206.4% |

**为什么 DualQuant 式反而更差**：
1. 它的 per-column scale 是为 **A4** 设计；我们激活是 **A8** 已经够准，做 rescale 只会破坏权重的 per-row 量化
2. 本实现用「列 absmax^0.5」近似，而论文的 scale 是解优化问题得到的，近似方向不对

**为什么 AWQ 式无效**：AWQ 的完整方法还包含 weight clipping 与 grid search；仅做 per-channel scale 不足以救 W4 per-row。

## 四、交叉验证

| 来源 | 数据 | 结论 |
|---|---|---|
| `exp-20261208-w4a8-vs-w8a8`（生成文本 PPL） | W4A8 12.76 vs W8A8 2.36（5.4×） | 方向一致：W4 per-row 不可用 |
| `exp-20261206-own-quant-ppl_g128`（per-group 128） | +32% vs FP32 | **group-wise 确实有效，但硬件用不了** |

**这组对比恰好说明：不是量化方法不行，是硬件粒度把有效方法挡在门外。**

## 五、那还能做什么

| 方向 | 收益 | 可行性 | 前置验证 |
|---|---|---|---|
| **词表头单独 W4 + 精排补偿** | 权重 473 → 403 MiB（-15%） | **较高**：head 粗筛允许误差，精排用 BF16 重算 top-K 可吸收 | 召回率（K=256 候选是否仍覆盖真 top-1） |
| W8 的 scale 改 MSE 最小化 | PPL +5.2% → 约 +4% | 高，per-row 约束不变 | 实测确认 |
| 逐层混合精度 | 取决于敏感层占比 | 低，需逐层扫描 | — |

**最值得先做的是词表头 W4**：它有 139 MiB（占权重 29%），且我们已经有两阶段精排兜底，是唯一"既减体积又不伤质量"的位置。

## 六、一句话

> **HQQ 因 group-wise 不可用而落空；DualQuant 的 per-column rescale 虽有理论可行性，但在 W4A8 场景实测负收益（+768%）。W4 per-row 在本硬件上本质不可用（朴素 RTN 已 +167%），W8A8 per-row + per-token 就是这块板子的质量上限。量化方法的扩展空间被硬件粒度锁死，这不是算法问题。**
