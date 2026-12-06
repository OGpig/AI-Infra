# 调试方法论：为什么我们的 TTFT 慢（以直连 NPU 为例）

> 本文不是结论汇总，而是**定位过程**。问题：同一块板、同一个模型，rkllm 的 prefill 是
> 5.3 ms/token，我们的是 27 ms/token。差 5 倍。怎么找出原因、怎么证明、代码里该有什么。

---

## 0. 先把"慢"写成可测的式子

不要一上来就说"prefill 慢"。先定义：

```
TTFT = 固定开销 + Σ(每个 token 的处理成本) + 最后一次 lm_head
```

于是第一步不是看代码，而是**测两条斜率**（同一 prompt 文本按 1×/2×/4×/8× 复制，`--steps 1` 只出首 token）：

| prompt tokens | 我们 TTFT | rkllm TTFT |
|---:|---:|---:|
| 49 | 909 ms | 193 ms |
| 69 | 1 233 ms | 309 ms |
| 109 | 2 215 ms | 474 ms |
| 189 | 4 692 ms | 933 ms |
| **斜率** | **27.0 ms/token** | **5.3 ms/token** |

**判据**：两条线都近似过原点 → 差距在"每 token 成本"，不在固定开销（模型加载、NPU 初始化）。
这一步就排除了"我们启动慢/编译慢"这类猜测。

> 工具：程序自己输出的 `seconds` + 外部 `bench_external.py` 取 prompt_ids 长度与耗时。
> 注意不要用 `steps=N` 的差值当斜率——第一版就栽在这（两次都触发 EOS，斜率算成 5.4 ms）。

---

## 1. 逐层剥离：给 prefill 加相位计时

在 `Decoder::prefill` 的每个阶段放 `steady_clock` 计时（`QWEN_PROFILE=1` 打开，不设环境变量时零开销）：

```
[prefill] chunks=14 tokens=109 per-chunk(ms):
  norm=0.90  qkv=14.80  rope=1.84  attn=59.35  o_proj=5.96  mlp=63.38(其中 silu 15.16)
  => 18.78 ms/token
```

**读法**：attn（59）与 mlp（63）占 85%，因此不用再管 norm/rope/o_proj。

> 这里踩过一个坑：第一次加计时，打印代码的 `str.replace` 没匹配上，**静默通过**，
> 编译出的二进制里根本没有那条格式化字符串。教训：**每次文本替换后 `assert old in s`**，
> 并用 `strings binary | grep <特征串>` 确认它真的进了二进制。

---

## 2. 校准单次调用的真实价格（微基准）

写一个只调 API 的小程序（`mm_bench.cpp` / `mm_bench_m.cpp`），扫 k/n/M：

| k × n | M=1 | M=8 | M=32 |
|---|---:|---:|---:|
| 896×4864 | 272 µs | 327 µs（40.9/token） | 548 µs（17.1/token） |
| 896×896 | 65 µs | 71 µs（8.8/token） | 162 µs（5.1/token） |

拟合出：**单次调用 ≈ 70 µs 固定 + 权重字节 × 0.09 µs/KB（≈11 GB/s）**。

于是可以"不跑整模型"就预测：
```
每 token 成本 = 调用次数 × 70 µs + 每 token 权重字节 / 11 GB/s
```

**这一步的价值**：把"感觉慢"变成"两者相乘"。我们 192 次调用 + 314 MB → 16 + 28.5 = 44.5 ms 下界。

---

## 3. 假设 → 证伪：不是 NPU 降频

观察到每 chunk 的 mlp 比微基准预测高 2.5×，第一个假设是"调用之间有 CPU 工作 → NPU 降频"。
写 `mm_bench_gap.cpp`，在两次调用间插入 200 µs / 1000 µs 空转：

| 间隙 | 单次总耗时 | 扣掉间隙后的 NPU 时间 |
|---|---:|---:|
| 0 | 330.9 µs | 330.9 µs |
| 200 µs | 573.9 µs | 373.9 µs（+13%） |
| 1000 µs | 1393.9 µs | 393.9 µs（+19%） |

**假设不成立**（只有 13–19% 惩罚，不足以解释 2.5×）。这类"证伪"比"找到原因"更省时间，
因为它把 09:00 就该排除的分支排除了，避免后面在错的方向优化。

---

## 4. 内核侧：用 strace 数系统调用

`perf` 在本板不存在（`perf/strace/gdb` 里只有后两个可用，另可用 ftrace）。那就用 strace：

```
strace -c -f ./qwen-run generate pkg8n --prompt 你好 --steps 2 --head w8 --prefill batch >/dev/null

% time   seconds  usecs/call   calls   syscall
75.47    0.828        34       23759    ioctl
10.67    0.117        86        1357    read
 7.68    0.084        39        2121    munmap
 4.34    0.048        22        2146    mmap
```

**关键数字**：23 759 次 ioctl / 约 1 152 次 matmul 调用 ≈ **每次 matmul 20 个 ioctl**，
占系统调用总时间的 75%。

于是"每 token 调用次数"这个变量被确认为主导：

| | 我们 | rkllm（推断） |
|---|---|---|
| 每 token 调用数 | 192/8 = **24** | 168/64 ≈ **2.6** |
| 每次调用固定开销 | ~70 µs + ~20 ioctl | 同量级 |
| 每 token 固定开销 | ~17 ms | ~1.8 ms |

**结论**：TTFT 的 5 倍差距，主要不是"我们算得慢"，而是**每 token 发起了约 9 倍的 NPU 调用**。
rkllm 用大 M 批处理一次算几十个 token，我们只有 M=8（因为激活只支持 per-layer 量化）。

---

## 5. 还有多少没解释（诚实的余额）

按 §2 模型，mlp 每 chunk 应为 ~25 ms（NPU）+ 15 ms（silu），实测 63 ms，仍有 ~23 ms 未归因。
下一步按优先级：

1. **给每次 multiply 计数与累计字节**（代码里加 `calls/uploaded` 计数器，已有雏形），
   与 strace 的 ioctl 数做除法，确认"每调用多少 ioctl、每个多少 µs"；
2. **gdb 采样**：`gdb -p <pid>` 连续 `bt` 10 次，看时间落在 `memcpy`/`ioctl`/`exp` 哪一侧（无需 perf）；
3. **ftrace**：`/sys/kernel/debug/tracing` 可写，若内核开了 `function_graph`，
   可看 rknpu 驱动里哪个函数吃时间（`echo rknpu* > set_ftrace_filter`）；
4. **二分法**：把 `silu` 换成表查/近似、把 `attention` 换成只算前 8 个位置，测时间差，
   验证"这 23 ms 属于 CPU 还是 NPU"。

---

## 6. 代码里该常备的调试设施（本次已落地）

| 设施 | 位置 | 用法 |
|---|---|---|
| 相位计时（零开销） | `Decoder` 里的 `Profile` 结构 | `QWEN_PROFILE=1` 才打印；普通运行无额外成本 |
| 单调用微基准 | `mm_bench.cpp`、`mm_bench_m.cpp`、`mm_bench_gap.cpp` | 扫 k/n/M/间隙，得到成本模型 |
| 调用计数 | `Backend::calls`、`uploaded` | 输出到 JSON，可与 strace 对照 |
| A/B 开关 | `--prefill token|batch`、`--head cpu|w4|w8`、`--kv fp32|int8` | 单变量对比 |
| 数值自检 | `qwen-run check <pkg>` | 304 128 个 int32 与导出参考逐值比对；任何布局改动后必跑 |
| 外部采样 | `tools/bench_external.py` | TTFT/decode/RSS/HWM/NPU 频率与负载/温度 |

纪律三条：

1. **一次只改一个变量**，改了先跑 `check`（数值）再跑 `bench`（性能）；
2. **替换必须断言**（`assert old in s`），并 `strings` 复核；
3. **负结果要留档**（P4 在 P2 前是负收益、DVFS 假设被证伪），否则下一个人会重做。

---

## 7. 这套方法的通用形式

```
① 量化现象      → 斜率/分布，而不是"感觉慢"
② 逐层剥离      → 相位计时，找占比最大的两项
③ 建立成本模型  → 微基准，把"次数×单价"写出来
④ 证伪假设      → 每个假设都设计一个能杀死它的实验
⑤ 内核/系统侧   → strace（ioctl/mmap/read）、ftrace、/proc
⑥ 留余额        → 明确写"还有多少没解释"，并给出下一步实验
```

本次按这套流程，最终把"TTFT 慢 5 倍"定位为**"每 token 发起的 NPU 调用数是 rkllm 的约 9 倍"**，
而根因是**激活只支持 per-layer 量化 → 批大小被迫压到 8**。
这直接决定了下一步：修通 F16 激活（type 7）或改用整批共享 stride 的方案，把 M 推到 32/64。
