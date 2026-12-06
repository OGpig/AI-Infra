# 审阅 + 实测：C++17 直连 NPU（HF → INT4/INT8 → rknn_matmul）

- **被审对象**：分支 `experiment/qwen-direct-matmul-dec06`，提交 `7daaeb8`，
  `research/qwen-direct-matmul/cpp`（不使用 `.rkllm`、不经 rkllm 运行时）
- **本报告立场**：独立复核（读代码 + 板上实测 + 与 rkllm W4A16 同题对照），不修改对方代码
- **结论**：**流程正确，且拿到了 rkllm 做不到的组合（W4A8）**；但性能只有 rkllm 的 1/6.8，
  质量明显更差——原因是可解释的，且都有明确修法

---

## 1. 流程正确性

### 1.1 数学层面（逐项对照 Qwen2 规范）

| 项 | 代码 | 判定 |
|---|---|---|
| RMSNorm | `sqrt(mean(x²)+eps)`，eps 来自 manifest | ✅ 与 HF 一致 |
| RoPE | `angle = pos·θ^(-2i/d)`，`(d, d+64)` 半拆分旋转 | ✅ GPT-NeoX 约定，θ=1e6 |
| GQA | `koff = h/(14/2)*64` → 7 个 Q 头共享 1 个 KV 头 | ✅ |
| 注意力缩放 | `dot/sqrt(64)` | ✅ |
| softmax | 减最大值再归一 | ✅ |
| SwiGLU | `silu(gate)*up` → down | ✅ |
| 残差 | 两次 `x += ...`，pre-norm | ✅ |
| 词表头 | 与 embedding 共享（tied），CPU 全词表点积 | ✅ |
| 解码 | 贪心 argmax + EOS 终止 | ✅（对照用途足够） |

### 1.2 数值层面（我复跑了它的自检）

```
./qwen-run check pkg
{"exact_projections": 168, "exact_values": 304128, "tile_calls": 288}
```

168 个投影 × 1812 个输出 = **304,128 个 int32 与导出端参考完全一致**。
也就是"NPU 读到的权重布局 + 整数累加"是对的，不是"看起来能跑"。

### 1.3 一个值得记下的技术事实

`matmul.cpp` 里：

```cpp
info.type = RKNN_INT8_MM_INT4_TO_INT32;   // 枚举 11 = INT8×INT4
```

**这是真正的 W4A8（4bit 权重 + 8bit 激活）**——上一轮我们确认过 rkllm-toolkit 不暴露这个组合。
所以这条路线不是"重复造轮子"，它已经拿到了工具链给不了的东西。

---

## 2. 实测（RK3576，与既有实验同口径）

用 `tools/bench_external.py` 外部采样（程序本身只报总秒数），
TTFT 与"每 token"用两点差分法（steps=6 与 26，确认没有提前 EOS）：

| 配置 | TTFT | decode | 每 token | RSS | 峰值 HWM | NPU | 温度 |
|---|---:|---:|---:|---:|---:|---|---:|
| **直连 W4A8 + FP32 KV** | **6 727 ms** | **2.23 tok/s** | 447.5 ms | **457 MiB** | 458 MiB | 700 MHz / 5–7% | 45.3 °C |
| 直连 W4A8 + INT8 KV | 6 784 ms | 2.22 tok/s | 450.8 ms | 457 MiB | 457 MiB | 700 MHz / 5–7% | 46.2 °C |
| 同板纯 CPU 整数路径 | 25 122 ms | 1.12 tok/s | 895.1 ms | 448 MiB | 449 MiB | — | 46.2 °C |
| **rkllm W4A16（对照）** | **193 ms** | **15.2 tok/s** | 65.8 ms | 740.6 MiB | 981.4 MiB | 700 MHz / 17–25% | 52.7 °C |

三句话读这张表：

1. **NPU 确实在起作用**：同板 CPU 整数路径 895 ms/token，NPU 路径 447 ms，**正好省掉一半**——
   省下的 448 ms 就是 222 M 次整数 MAC 从 CPU 搬到 NPU 的收益。
2. **但主耗时不在 GEMM**：按 0.5 GMAC/s 的实测 CPU 速率反推，词表头
   （151 936×896 = 136 M MAC）约占 **240–340 ms**，即单 token 的 **55–75%**。
   它在 CPU 上跑，还逐元素做 bf16→f32 转换。
3. **KV 精度不影响速度**（2.23 vs 2.22 tok/s）：attention 在这个规模下不是瓶颈，
   INT8 KV 只省内存（86 MB → 23 MB）。

RSS 457 MiB 比 rkllm 低 38%：没有重复的词表副本、词表保持 BF16、权重只有一份 INT4。

---

## 3. 质量对照（同题）

```
rkllm W4A16 : 1. 边缘计算是一种新型的计算模式，它将数据处理和应用部署集中在设备或终端附近，以
直连 clip=1.0: 1. 5G网络： 边缘计算： 2. 人工智能： 3. 机器学习： 4.
直连 clip=0.75: Edge computing is a high-tech solution that integrates the latest in technology, data management, and data security...
```

质量明显更差，原因不是格式，而是**量化更激进**：

| 维度 | rkllm W4A16 | 直连 W4A8 |
|---|---|---|
| 权重粒度 | **每组 128 个一个 scale** | **每输出行一个 scale**（896 个/矩阵） |
| 激活 | FP16（不量化） | **INT8，且每层一个 scale**（896 通道共用一个） |
| 效果 | 31.03 PPL | 应更差：激活侧离群值用单一 scale 会被压平 |

激活 int8 用"每层一个 scale"是最容易掉点的配置（Qwen 的激活有强离群通道）。
这正好对应我们前面的结论：**要救它必须做 SmoothQuant/AWQ 那类通道平滑**。

---

## 4. 性能瓶颈与修法（按收益排序）

| # | 问题 | 证据 | 修法 | 预期 |
|---|---|---|---|---|
| 1 | **词表头在 CPU 上逐元素 bf16→f32 点积** | 136 M MAC 占 55–75% 单 token | 把 lm_head 走同一个 `rknn_matmul`（N 分块，如 4096/块 ≈ 37 次调用）；或将词表转 fp16 并用 NEON dot | 447 → ~150 ms，**≈ 5.7 tok/s** |
| 2 | **每次调用都重拷权重并两次 sync** | `multiply()` 里 `memcpy(B)` + `sync(B)` 每 tile 一次；单 token 累计 ~110 MB | 权重常驻设备内存（按 (k,n) 建 context 后只拷一次） | 省 20–40 ms/token，且 NPU 占空比上升 |
| 3 | **prefill 逐 token** | TTFT 6.7 s ≈ 44 token × 152 ms | M=32/64 批处理（`create_dynamic_shape`） | TTFT 进 1 s 内 |
| 4 | tile 数偏多 | 288 次调用/token（168 投影 + 120 拆分） | 合并 K 方向 tile（K≤10240 可一次），或 dynamic shape 批量提交 | 调用开销线性下降 |
| 5 | 激活量化粒度粗 | 每层单一 scale | 通道平滑后再 int8；或退回 FP16 激活（枚举 7/8 = W4A16） | 质量显著回升，代价是带宽 |

其中 **#1 和 #3 是把"能用"变成"能比"的关键**：#1 决定 decode， #3 决定 TTFT。

---

## 5. 与 rkllm 路线的定位

| 维度 | rkllm W4A16 | 直连 W4A8（当前） | 直连（按 §4 修完） |
|---|---|---|---|
| 依赖 | 厂商工具链 + 编译图 | 只要 `librknnrt` | 同左 |
| 量化自由度 | 位宽/激活被图锁死 | **位宽、激活、分组全自由** | 同左 |
| 质量 | PPL 31.03 | 明显更差（int8 激活） | 可做平滑后接近或更好 |
| decode | 15.2 tok/s | 2.23 | 预计 8–15 |
| TTFT | 193 ms | 6 727 ms | 预计 <1 s |
| 内存 | 740 MiB | **457 MiB** | 同左 |
| 温度 | 52.7 °C | 45.3 °C | 会升 |

一句话：**这条路线的价值是"拿到自由度"，目前还没换来"可比性能"**；两者差距是工程量，不是原理问题。

---

## 6. 复现

```bash
# 板端（对方已部署）
cd /userdata/ai-infra/research/direct-matmul-dec06/cpp
./qwen-run check pkg                       # 数值自检
./qwen-run generate pkg --prompt 你好 --kv fp32 --steps 6

# 指标（本仓库新增工具）
scp tools/bench_external.py rk3576:/tmp/
ssh rk3576 "cd .../cpp && python3 /tmp/bench_external.py --repeats 6,26 -- \
  ./qwen-run generate pkg --prompt '请用五句话介绍边缘计算' --kv fp32 --steps {n}"
```

> 说明：`bench_external.py` 每 20 ms 采 `VmRSS/VmHWM`、NPU 频率与负载、SoC 温度；
> 程序只报总秒数，因此 TTFT/每 token 用两次运行差分得到（已确认两次都不触发 EOS）。
