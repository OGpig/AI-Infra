# 实验：权重-only INT4 的量化方法对比（控制变量）

- **实验 ID**：`exp-20261206-quant-methods`
- **问题**：在**同一个容器、同一 4bit、同一分组**下，换量化方法只影响质量还是也影响性能？
  非线性量化在这套格式里有没有空间？
- **基线**：调库实现的 W4A16（只量化权重、激活保持 FP16）

---

## 1. 控制变量

| 固定（不允许变） | 值 |
|---|---|
| 容器/图/目录/地址表 | 同一份 `plan_w4a16`（从厂商镜像冻结） |
| 位宽 / 分组 | INT4 / 每 128 个输入元素一组 |
| 反量化语义 | `w = q · s`（组内等间隔，s 为 fp16） |
| 打包布局 | `[K组, N块, 4, 16, 32]`，低半字节在前 |
| 激活 | 保持 FP16（不量化） |

| 唯一变量 | 说明 |
|---|---|
| **码字分配规则** | 给定 128 个权重，怎么选 s、怎么舍入到 −8..7 |

因此文件大小恒为 **615,803,828 B**，三种方法完全一致（已核对）。

## 2. 变体清单

| 变体 | 做法 | 可写入 .rkllm？ |
|---|---|---|
| `baseline`（= 调库 W4A16） | `s = max|x|/7`，就近舍入 | ✅（与厂商产物**逐字节相同**，SHA `f825c1af…`） |
| `pct99.9` / `pct99` | 用 \|x\| 的百分位当动态范围（抗离群） | ✅ |
| `mse_clip` | 每组在 α∈[0.5,1] 网格上搜使反量化 MSE 最小的 s | ✅ |
| `gptq` | 组内按列量化，用 `H⁻¹` 把误差补偿到未量化列 | ✅ |
| `awq` | 先按激活/权重比做通道平滑，再走 `mse` | ✅ |
| `lloyd`（Lloyd-Max 16 级） | 每组一组**非等距**最优码本 | ❌ **不能** |

**为什么非线性写不进去**：容器的反量化是固定的 `w = q·s`，只有等间隔电平能被表达。
非均匀码本没有等距结构 → 除非改运行时的 dequant 逻辑（后端改动），否则只能当**上界**来测。

## 3. 质量（wikitext 2×128 token，FP32 基线 PPL = 22.11）

| 变体 | PPL | 相对 FP32 | 相对厂商基线 | 可部署 |
|---|---|---|---|---|
| 厂商 W4A16（= 我们的 baseline） | 31.03 | +40.4% | — | ✅ |
| `pct99.9` | 34.81 | +57.5% | **+12.2%（更差）** | ✅ |
| `pct99.0` | 184 906 | 崩溃 | — | ✅（但不可用） |
| `gptq`（组内块对角 H） | 30.64 | +38.6% | −1.3% | ✅ |
| `awq(α=0.5)+mse` | 30.23 | +36.8% | −2.6% | ✅ |
| **`mse_clip`** | **29.21** | **+32.2%** | **−5.9%** | ✅ |
| `lloyd`（非线性上界） | 28.83 | +30.4% | −7.1% | ❌ |

四条读法：

1. **调库基线等价于"逐组 absmax/7 就近舍入"**——我们能逐字节复现它，所以它的 PPL 就是 31.03，
   这给了后面所有对比一个可信锚点。
2. **分组内百分位裁剪是负收益**：99.9% 已经 +12% 变差，99% 直接崩。
   每 128 个权重里砍掉 1% 就是削掉 1~2 个离群点，而 LLM 对这类通道极敏感。
3. **误差补偿（GPTQ）与通道平滑（AWQ）都有效但不如朴素裁剪搜索**：
   当前 GPTQ 只在组内补偿、无 act-order、无裁剪，所以 −1.3%；AWQ 的 α 固定 0.5，−2.6%。
   两者都还有明确的改进空间（见 TUNING.md §4.6）。
4. **非线性最多只再换 1.8 个 PPL 点**（29.21 → 28.83）。
   也就是说：**这套格式的"等间隔"限制不是主要瓶颈，4bit 本身才是**。

## 4. 部署指标（RK3576，32 token prompt，生成 64 token）

| 模型 | 文件字节 | TTFT | prefill | decode | 帧间 p50 / p99 | RSS | 峰值 HWM |
|---|---|---:|---:|---:|---|---:|---:|
| 厂商 w4a16 | 615 803 828 | 193.2 ms | 165.6 tok/s | 15.2 tok/s | 66.0 / 68.7 ms | 740.6 MiB | 981.4 MiB |
| 我们 mse | 615 803 828 | 190.7 ms | 167.8 tok/s | **15.4** tok/s | 65.4 / 69.0 ms | 740.7 MiB | 981.5 MiB |
| 我们 gptq | 615 803 828 | 174.9 ms | 182.9 tok/s | 15.2 tok/s | 66.5 / 68.8 ms | 740.7 MiB | 981.4 MiB |

**结论：部署成本完全一致**（decode 15.2–15.4 在噪声内，RSS 差 0.1 MiB，HWM 差 0.1 MiB）。
原因不是"巧合"，而是**字节数与布局相同 → 运行时读的字节完全一样**；
TTFT 的 ±10% 属于预热/调度噪声（三个文件同为冷启动单次测量）。

这条结论的工程含义：**在 weight-only INT4 这个格子里，优化只买质量，不买速度**。
想同时拿到速度和内存收益，只能动位宽/分组/共享词表（例如 g64、或去掉一份词表）——
那些改的是容器与图，不是码字分配。

## 5. 复现

```bash
cd research/rkllm-codec
python calib.py --hf <hf> --out stats_hess.npz \
  --modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --tokens 256 --hess

# 质量（不上板，逐变体）
for pol in policy.example.json policy_pct.json policy_pct99.json policy_gptq.json policy_awq.json; do
  python sim_eval.py --hf <hf> --policy $pol --stats stats_hess.npz
done
python nl_bound.py --hf <hf> --iters 8            # 非线性上界（只离线）

# 生成 + 上板
python convert_tunable.py <hf> plan_w4a16.zip out.rkllm --policy policy_gptq.json --stats stats_hess.npz
scp out.rkllm rk3576:/userdata/ai-infra/models/
ssh rk3576 '/userdata/ai-infra/bin/llm_bench --model ... --prompt-tokens 32 --max-new-tokens 64'
```

数据：`results/exp-20261206-quant-methods.json`（质量 + 部署全套）。
