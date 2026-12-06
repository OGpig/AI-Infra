# 可插拔量化：HF → RKLLM（W4A16）

一个程序：输入 HF 目录，输出可上板的 `.rkllm`；**中间量化算法由你替换**，其余（图、目录、地址表、字节布局）保持官方结构。

```bash
python convert_tunable.py <hf_dir> plan_w4a16.zip out.rkllm \
    --policy policy_all_mse.json [--stats stats.npz] [--report "attn_q|attn_k"]
```

## 1. 分工：哪些是"我们"的，哪些是"官方"的

| 部分 | 来源 | 说明 |
|---|---|---|
| 外层 GGUF 式目录、元数据 | plan（从控制镜像冻结） | 不改 |
| RLLM 内块：编译图 + `PlanOffset/PlanSize` | plan | 不改；靠它定位每个张量在文件里的落点 |
| 词表 / 1-D 张量 | 从 HF 直写 | F16 分块 / F32 |
| **线性权重字节** | **本仓库代码** | W4A16 / INT8，量化 + 打包 |

所以"换量化算法"= 只换最后一行，NPU 后端不用动。

## 2. 三个可改点（对应三个研究方向）

| 想研究 | 改哪里 | 说明 |
|---|---|---|
| ① 权重量化误差 | `quantize.py: quantize_w4() / _mse_clip() / quantize_int8()` | 只改"怎么选 scale / 怎么舍入"；分组 128、FP16 scale、lane 排布保持不变 |
| ② 不同层不同策略 | `convert_tunable.py: pick(policy, key)` | 按张量名正则选策略（baseline/mse/awq/gptq），不改位宽、不改计算图 |
| ③ AWQ / GPTQ | `calib.py` + `quantize.py: awq_smooth() / _gptq_groups()` | 校准统计（逐通道 |x|、分组 X^T X）先采好，再传进量化器；输出仍是整数+scale，后端可复用 |

**硬限制**（换 Python 函数解决不了的）：3 bit、引入 zero-point、任意混合位宽、per-token scale ——
这些会改变内层张量的 `PlanSize`/布局，必须同时改编译图和运行时，超出本仓库范围。

## 3. 实测（Qwen2.5-0.5B，wikitext 2×128 token，CPU fp32 基线 PPL 22.11）

| 策略 | PPL | 相对 FP32 | 单张量 q_proj rel-L2 | 文件 SHA |
|---|---|---|---|---|
| baseline（absmax/7 直接舍入） | 31.03 | +40.4% | 0.1397 | `f825c1af…`（= 参考产物，逐字节一致） |
| **all-mse**（逐组裁剪搜索） | **29.21** | **+32.2%** | **0.1195** | 变化 |
| awq(q/k/v,gate/up) + mse(o,down) | 30.23 | +36.8% | — | 变化 |
| q/k/ffn 用 mse、v/o 用 baseline | 31.67 | +43.3% | — | 变化 |

三条结论（都有数据）：

1. **裁剪搜索是稳定收益**：+40.4% → +32.2%，且不改变任何字节布局（同样的字节数）。
2. **"直觉式分层"会反噬**：把 Q/K 用误差搜索、V/O 留基线，结果比全基线还差（+43.3%）。
   混合策略必须整体评估，不能按直觉切。
3. **AWQ 在本配置下不如全 mse**（+36.8%）：只用了 512 token 的 absmax 统计、α 固定 0.5、
   没有逐层搜索 α，也没做等价重参数到 o_proj/down_proj。要发挥 AWQ 需要逐层搜 α + 更多校准数据。
4. 顺带发现：4bit 补码的**下界 -8 可用**（参考实现卡在 -7）。基线 absmax 永远不命中 -8，
   所以字节不变；但裁剪搜索会用到，能多拿约 2 个 PPL 点。

## 4. 板端验证

```
厂商 w4a16 : RSS 740.7 MiB · 14.8 tok/s · 注意力机制是一种用于神经网络的机制…
我们 w4-mse: RSS 740.9 MiB · 15.3 tok/s · 注意机制是一种在深度学习中用于捕捉不同尺度特征的组件…
```

同一份 plan、同样的内存与速度，说明**我们自己量化并打包的 4bit 权重能被 NPU 正常执行**。
文本质量下降与 +32% PPL 一致，说明差距在量化策略（平滑/误差补偿），不在格式。

## 4.5 前置：生成 plan（只需一次）

plan 里是"非权重部分"（外层目录、编译图、内层 PlanOffset/PlanSize），从一份厂商镜像冻结而来，
不由我们生成；所以第一次跑要先做：

```bash
python fixed_plan.py <厂商w4a16.rkllm> <hf_dir> plan_w4a16.zip
```

之后 `convert_tunable.py` 只需要 plan + HF。仓库不提交这个 zip（由你的镜像生成）。

## 5. 复现

```bash
python quantize.py                       # 编解码自检（含 INT8 补偿项一致性）
python calib.py --hf <hf> --out stats.npz --tokens 512 [--hess]
python convert_tunable.py <hf> plan_w4a16.zip out.rkllm --policy policy_all_mse.json
python sim_eval.py --hf <hf> --policy policy_all_mse.json --stats stats.npz   # 不上板先看 PPL
```

`convert_tunable.py` 的基线模式与 `convert_fixed.py` **逐字节相同**（SHA 一致），
所以新增的策略不会破坏既有产物。
