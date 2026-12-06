# 实验：Qwen2.5-0.5B 在 RK3576 上的量化、推理与端侧指标

- **实验 ID**：`exp-20261206-qwen05b`
- **日期**：2026-12-06
- **目标**：在 2 GB 内存的 RK3576 开发板上跑通 0.5B 级 LLM，回答三个问题：  
  ① 三档量化（FP16 / W8A8 / W4A16）的实际体积与内存占用是多少；  
  ② 板端 tok/s、TTFT、CPU、NPU、温度的真实水平；  
  ③ 2 GB 内存的边界在哪一档、哪一档是可持续的工程选择。
- **技术路线**：Qwen2.5-0.5B-Instruct → `rkllm-toolkit 1.1.4`（VM）→ `.rkllm` → `librkllmrt.so 1.1.4` + 自写 C++（BOARD）

> 量化数学原理单列一篇：[quantization.md](quantization.md)。  
> 所有原始数据在 [`results/qwen05b_*.json`](../results/)，逐 token 延迟在 `results/*_tokens.csv`。

---

## 0. 结论先行

| 档位        | 文件体积          | 进程 RSS        | 峰值 HWM         | decode tok/s | TTFT(30 tok) | 系统剩余内存       | 判定                |
| --------- | ------------- | ------------- | -------------- | ------------ | ------------ | ------------ | ----------------- |
| FP16      | 1214.8 MiB    | 1366.5 MiB    | **1609.0 MiB** | 8.7          | 192 ms       | **39.8 MiB** | 能跑，但贴着 OOM 走钢丝    |
| W8A8      | 747.1 MiB     | 901.0 MiB     | 1141.8 MiB     | 14.7         | 175 ms       | 516 MiB      | 可用，余量 500 MB      |
| **W4A16** | **587.2 MiB** | **740.9 MiB** | **981.7 MiB**  | **17.3**     | 168 ms       | **660 MiB**  | **推荐：唯一有舒适余量的档位** |

三句话总结：

1. **体积不是线性的**：W4A16 只有 FP16 的 48%，不是 25%——因为 embedding / lm_head / 归一化等张量被豁免（见 [quantization.md §6](quantization.md)）；
2. **decode 是带宽墙**：三档的"有效带宽"都落在 **10.6–11.5 GB/s**，证明 60 ms/token 的瓶颈是读权重而不是算力；
3. **2 GB 内存的真实边界**：FP16 能加载（峰值 1.61 GB），但只剩 40 MB，任何额外分配都会触发 OOM-killer——**W4A16 是唯一工程可用的选择**。

---

## 1. 环境与版本（均已实测）

| 项       | 值                                                                                                             |
| ------- | ------------------------------------------------------------------------------------------------------------- |
| 开发板     | RK3576 / TL3576-MiniEVM，8 核，**1954 MB** 内存，Buildroot，kernel 6.1.115-rt16                                      |
| NPU     | RKNPU driver **v0.9.8**，可调频 300–700 MHz，实测全程 **700 MHz**                                                      |
| LLM 运行时 | `/usr/lib/librkllmrt.so` **1.1.4**（6 239 192 B）                                                               |
| 转换环境    | VM（Ubuntu 22.04 / x86_64），conda `RKLLM-Toolkit`：Python 3.8.20 + rkllm-toolkit **1.1.4** + transformers 4.45.0 |
| 交叉编译    | `aarch64-linux-gnu-g++` **11.4.0**（本次新装 `g++-aarch64-linux-gnu`）+ `-lrkllmrt`                                 |
| 模型下载    | VM 无法直连 huggingface.co，走 `HF_ENDPOINT=https://hf-mirror.com`                                                  |

---

## 2. 阶段一：模型评估（先算清体积）

### 2.1 下载结果

```
Qwen/Qwen2.5-0.5B-Instruct   954 MB
  model.safetensors          988 097 824 B   ← BF16 权重
  + tokenizer / config 等     ~6 MB
```

### 2.2 结构（`config.json` 原值）

| 项        | 值                  | 项           | 值                              |
| -------- | ------------------ | ----------- | ------------------------------ |
| 架构       | `Qwen2ForCausalLM` | 层数          | **24**                         |
| hidden   | **896**            | 注意力头 / KV 头 | **14 / 2（GQA 7:1）**            |
| head_dim | 64（896/14）         | FFN 中间维     | **4864**                       |
| 词表       | **151 936**        | 权重共享        | **tie_word_embeddings = true** |
| RoPE θ   | 1e6                | 原始精度        | BF16                           |

### 2.3 参数量核算（手算，用于解释体积）

```
embedding        151 936 × 896              = 136.1 M   （共享，仅存一份）
每层 QKV         (896×896 + 896×128×2) + bias =   1.03 M
每层 o_proj      896 × 896                  =   0.80 M
每层 MLP        3 × 896 × 4864              =  13.07 M
每层 norm        2 × 896                    ≈   0.002 M
—— 每层合计                                  ≈  14.91 M
24 层                                        = 357.9 M
final norm                                   ≈   0.001 M
总计                                         ≈ 494.0 M   （对得上 "0.5B"）
```

FP16 理论体积 = `494.0 M × 2 B = 988 MB`，与 safetensors 大小一致。

---

## 3. 阶段二：三档量化（转换、体积、耗时）

### 3.1 方法

统一用 `scripts/convert/hf2rkllm.py`，`target=rk3576`、`num_npu_core=1`，唯一变量是 `build()` 的量化配置：

| 档位    | `do_quantization` | `quantized_dtype` | 算法                        |
| ----- | ----------------- | ----------------- | ------------------------- |
| FP16  | `False`           | —                 | 不量化，权重直出 FP16             |
| W8A8  | `True`            | `w8a8`            | 权重+激活 INT8，工具内部校准         |
| W4A16 | `True`            | `w4a16_g128`      | 权重 4bit 分组（g=128），激活 FP16 |

### 3.2 结果

| 档位    | 文件字节          | 体积             | 相对 FP16 | 有效位宽*           | 转换耗时(load/build/export) | SHA256 前 16 位      |
| ----- | ------------- | -------------- | ------- | --------------- | ----------------------- | ------------------ |
| FP16  | 1 273 770 236 | **1214.8 MiB** | 100%    | 20.63 bit/param | 1.74 / 2.23 / 5.14 s    | `4df93987a77d6e70` |
| W8A8  | 783 394 556   | **747.1 MiB**  | 61.5%   | 12.69 bit/param | 1.43 / 73.09 / 6.80 s   | `8a6bcf7ee2465a14` |
| W4A16 | 615 803 828   | **587.2 MiB**  | 48.3%   | 9.97 bit/param  | 1.16 / 71.94 / 5.50 s   | `b6512fd9c68d905d` |

\* 有效位宽 = 文件位 ÷ 494 M 参数，用来衡量"体积被非量化张量稀释"的程度。

### 3.3 为什么不是 1/2 和 1/4

以 W4A16 为例，理论下限是 `494 M × 0.5 B ≈ 247 MiB`，实测 587 MiB，多出 **340 MiB**：

- **embedding / lm_head**：Qwen2.5-0.5B 是 tied embedding，但导出时 RKLLM 把它展开成两份张量；  
  仅这一项在 FP16 下就占 `136 M × 2 B ≈ 260 MiB`，构成不可压缩的地板；
- **RMSNorm / bias / KV 相关常量**：体量小但保留 FP16；
- **分组量化的元数据**：每 128 个权重一个 FP16 scale，约 `+0.016 B/weight`（≈ 8 MiB）；
- **张量对齐与 rkllm 头部**。

因此"0.5B 模型 → 587 MiB"是**结构性正确**的：可压缩的部分已经压到 4bit，不可压缩的部分（词表）挡在前面。

> 这也解释了 W8A8 → W4A16 只再省 21%：从 8bit 到 4bit 只作用在 357 M 的层内权重上，  
> 而 272 M 的 embedding/lm_head 一直按 FP16 计费。

### 3.4 转换期踩的坑（保留现场）

| 现象                    | 原因                                        | 处置                                                         |
| --------------------- | ----------------------------------------- | ---------------------------------------------------------- |
| `w8a8` 转换进程被 `Killed` | VM 只有 7.9 GB 内存 + 已用 3.8 GB，W8A8 校准需要额外缓冲 | 给 VM 加 8 GB swap（`/swapfile2`），重跑成功；W8A8/W4A16 转换耗时 ≈ 73 s |
| FP16 文件比源模型大 27%      | tied embedding 被展开 + 元数据                  | 属正常行为，不是转换出错                                               |

---

## 4. 阶段三：Qwen 推理过程（读代码 + 画流程）

### 4.1 模型侧：一次前向在算什么

```mermaid
flowchart TB
    A["input_ids<br/>prompt tokens"] --> B["embedding<br/>151936 × 896"]
    B --> C{"24 × Transformer Block"}
    C --> D["final RMSNorm"]
    D --> E["lm_head (tied)<br/>logits 151936"]
    E --> F["采样<br/>top_k=1 贪心"]
    F --> G["next token"]
    G -->|"append 到序列<br/>KV cache 复用"| C

    subgraph L["单层内部"]
        L1["RMSNorm"] --> L2["QKV 投影<br/>896 → 896+128+128"]
        L2 --> L3["RoPE 旋转位置编码<br/>θ = 1e6"]
        L3 --> L4["写入 KV cache<br/>2 头 × 64 维（GQA）"]
        L4 --> L5["缩放点积注意力<br/>softmax(QKᵀ/√64)·V"]
        L5 --> L6["o_proj 896 → 896"]
        L6 --> L7["残差相加"]
        L7 --> L8["RMSNorm"]
        L8 --> L9["SwiGLU<br/>gate/up: 896→4864<br/>down: 4864→896"]
        L9 --> L10["残差相加"]
    end
```

三个与性能强相关的结构事实：

1. **GQA 7:1**：14 个 Q 头共享 2 组 KV，KV cache 只有 `2×64` 维/层 → 长上下文时 KV 内存压力小；
2. **词表巨大**：151 936 词表使 embedding/lm_head 占 28% 参数，是"压不下去"的主因；
3. **SwigLU 占层内参数 88%**：MLP 的 13.07 M 里绝大部分是 `gate/up/down`，所以 4bit 量化的收益主要落在 MLP 上。

### 4.2 运行时侧：RKLLM 的四段管线

```mermaid
flowchart LR
    A["rkllm_init<br/>读权重→NPU 可见内存"] --> B["prefill<br/>整段 prompt 一次前向<br/>填充 KV cache"]
    B --> C["decode<br/>逐 token 前向<br/>1 token/次"]
    C -->|"callback(RKLLM_RUN_NORMAL)<br/>每 token 回调一次"| C
    C --> D["EOS / max_new_tokens<br/>rkllm_destroy"]
```

实测各段耗时（W4A16，30 token prompt）：

```
init ──2.33 s──▶ prefill ──0.168 s──▶ decode ──57 ms/token × 18──▶ 结束
      RSS 741 MiB        TTFT 168 ms        17.3 tok/s
```

**prefill 与 decode 的瓶颈完全不同**：

- prefill 是**计算密集**（一次算 30~~1164 个 token 的矩阵乘），NPU 负载 9~~17%，吞吐 145~178 tok/s；
- decode 是**带宽密集**（每 token 都要把全部权重读一遍），NPU 负载只有 20~~29%，单 token 57~~60 ms。

### 4.3 一个必须自己处理的坑：Chat 模板

`rkllm 1.1.4` **不会自动套 ChatML 模板**。首版程序直接把用户文本喂进去，模型把 prompt 原样续写，  
输出是 `/API/` 这类乱码，TTFT 只有 1.7 ms（因为真实 prefill 只有 2 个 token）。

修正：在调用前自己拼

```
<|im_start|>user\n{用户输入}<|im_end|>\n<|im_start|>assistant\n
```

之后输出连贯（"你好！很高兴为你服务…"），TTFT 也回到真实的 168 ms。  
这段逻辑固化为 `llm_bench.cpp` 的 `apply_qwen_chat_template()`（`--no-chat` 可关闭）。

---

## 5. 阶段四：C++ 推理程序

### 5.1 文件与接口

| 文件                                            | 作用                                                           |
| --------------------------------------------- | ------------------------------------------------------------ |
| `src/cpp/llm_bench.cpp`                       | 单文件 C++17，调用 rkllm C API，内置遥测采样线程                            |
| `third_party/rkllm/include/rkllm.h`           | Rockchip 官方 1.1.4 头文件（从 `airockchip/rknn-llm` tag 取，见台账 T35） |
| `third_party/rkllm/lib/aarch64/librkllmrt.so` | 从板端 `/usr/lib` 取回，保证链接与运行同版本                                 |
| `scripts/build/build_cpp_aarch64.sh`          | 交叉编译 + 依赖检查                                                  |

核心调用序列（与官方 demo 一致，但加了计时与采样）：

```cpp
RKLLMParam p = rkllm_createDefaultParam();
p.model_path = model; p.max_context_len = 2048; p.max_new_tokens = 64;
p.top_k = 1; p.temperature = 0;          // 贪心，保证可复现
rkllm_init(&handle, &p, on_result);      // ← 阶段 LOAD 计时开始

RKLLMInput in{}; in.input_type = RKLLM_INPUT_PROMPT; in.prompt_input = templated_prompt;
RKLLMInferParam ip{}; ip.mode = RKLLM_INFER_GENERATE;
rkllm_run(handle, &in, &ip, &ctx);       // ← PREFILL，回调里切到 DECODE
```

### 5.2 分阶段硬件采集（每 20 ms 一次，独立线程）

| 指标              | 来源                                                      | 单位            |
| --------------- | ------------------------------------------------------- | ------------- |
| 进程 RSS / 峰值 HWM | `/proc/self/status` → `VmRSS` / `VmHWM`                 | kB            |
| 进程 CPU 占用       | `/proc/self/stat` 的 utime+stime 差分 ÷ 采样间隔               | %（可 >100，多线程） |
| 系统可用内存          | `/proc/meminfo` → `MemAvailable`                        | kB            |
| NPU 频率          | `/sys/class/devfreq/27700000.npu/cur_freq`              | MHz           |
| NPU 负载          | `/sys/kernel/debug/rknpu/load`（Core0/Core1 平均）          | %             |
| CPU 频率          | `/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq` | MHz           |
| SoC 温度          | `/sys/class/thermal/thermal_zone0/temp`                 | °C            |

采样点按 `phase` 打标签（LOAD / PREFILL / DECODE），阶段统计在程序内完成，  
因此"prefill 期间 NPU 多少负载""decode 期间 CPU 多少"是可分离的，不是全程平均。

> 实现细节：sysfs/debugfs 伪文件用 `std::ifstream` 偶发打开失败，改为 `open()/read()`；  
> `<sys/kernel/debug/rknpu/load>` 的解析曾因 `string::compare(pos, 5, "Core")` 长度不匹配恒返回 -1，已修正为 `compare(pos, 4, ...)`。

### 5.3 指标定义（端侧常用）

| 指标                            | 定义                           | 为什么重要                  |
| ----------------------------- | ---------------------------- | ---------------------- |
| **TTFT**（Time To First Token） | `run` 开始 → 第一个 token 回调      | 交互体感；prefill 能力的直接体现   |
| **prefill tok/s**             | `prompt_tokens / TTFT`       | 长文档问答、RAG 场景的核心指标      |
| **decode tok/s**              | `(n-1) / (t_last − t_first)` | "吐字速度"，用户感知最强          |
| **e2e tok/s**                 | `n / (t_end − t_run_start)`  | 含 prefill，衡量整体吞吐       |
| **inter-token p50/p90/p99**   | 相邻 token 到达间隔分位数             | 抖动比均值更重要，p99 决定卡顿感     |
| **RSS / HWM**                 | 稳态驻留 / 历史峰值                  | 决定"能不能装下"与 OOM 风险      |
| **MemAvailable min**          | 全流程系统可用内存最低点                 | 真实余量，比 RSS 更能反映 OOM 风险 |
| **CPU %（分阶段）**                | 进程 CPU 时间 / 墙钟               | 判断 CPU 是否成为瓶颈、是否挤占其它业务 |
| **NPU freq/load（分阶段）**        | 频率与利用率                       | 判断是算力不足还是带宽不足          |
| **SoC 温度**                    | 全流程最高                        | 被动散热下的降频风险             |

---

## 6. 阶段五：实测结果

### 6.1 九组数据（贪心解码，max_new_tokens=64，每档先跑一轮预热不计入）

| 精度    | prompt | P.tok | gen | TTFT (ms) | prefill (tok/s) | decode (tok/s) | e2e (tok/s) | p50 (ms) | p90   | p99   |
| ----- | ------ | ----- | --- | --------- | --------------- | -------------- | ----------- | -------- | ----- | ----- |
| W4A16 | p1 短   | 30    | 18  | **168.2** | **178.4**       | **17.3**       | 15.6        | 57.4     | 61.7  | 69.3  |
| W4A16 | p2 中   | 44    | 64  | 303.5     | 145.0           | 16.4           | 15.4        | 59.1     | 71.2  | 77.5  |
| W4A16 | p3 长   | 1164  | 63  | 12516.9   | 93.0            | 12.2           | 3.6         | 77.5     | 94.9  | 124.9 |
| W8A8  | p1 短   | 30    | 13  | 174.9     | 171.5           | 14.7           | 13.1        | 67.6     | 69.7  | 77.1  |
| W8A8  | p2 中   | 44    | 64  | 347.3     | 126.7           | 14.3           | 13.5        | 67.8     | 82.2  | 89.1  |
| W8A8  | p3 长   | 1164  | 62  | 13327.9   | 87.3            | 9.1            | 3.1         | 105.4    | 131.0 | 194.9 |
| FP16  | p1 短   | 30    | 9   | 191.8     | 156.4           | 8.7            | 8.1         | 112.8    | 117.8 | 125.6 |
| FP16  | p2 中   | 44    | 64  | 393.7     | 111.8           | 8.6            | 8.3         | 113.0    | 126.8 | 136.8 |
| FP16  | p3 长   | 1164  | 62  | 13766.3   | 84.6            | 6.3            | 2.7         | 152.5    | 176.3 | 304.9 |


### 6.2 硬件占用（同批次）

| 精度    | load (ms) | RSS (MiB) | 峰值 HWM (MiB) | 系统可用最低 (MiB) | CPU% load/pre/decode    | NPU load pre/decode | 温度峰值 (°C) |
| ----- | --------- | --------- | ------------ | ------------ | ----------------------- | ------------------- | --------- |
| W4A16 | 2332–2375 | 740.9     | 981.7        | 658.9        | 101 / 200–207 / 213–217 | 9–17% / 20–29%      | 52.7      |
| W8A8  | 4618–4675 | 901.0     | 1141.8       | 516.4        | 67 / 184–198 / 204–207  | 11–17% / 16–29%     | 53.6      |
| FP16  | 6852–7083 | 1366.6    | 1609.4       | **39.8**     | 62 / 113–140 / 139–142  | 17% / 21–36%        | 53.6      |

### 6.3 结论一：decode 是带宽墙（可量化验证）

假设 decode 每 token 必须把权重全读一遍，则

```
有效带宽 = (模型体积 × decode tok/s) / 1024³  GB/s

W4A16: 615.8 MB × 17.3 = 10.65 GB/s
W8A8 : 783.4 MB × 14.7 = 11.52 GB/s
FP16 : 1273.8 MB × 8.7 = 11.08 GB/s
```

**三档落在同一个区间（10.6–11.5 GB/s）**。这不是巧合：它说明瓶颈在 LPDDR4X 的有效带宽  
（理论 25–30 GB/s，实际约 40% 效率），而不是 NPU 算力或量化位宽。  
于是 4bit 相对 FP16 的 `2.0×` 提速（17.3 vs 8.7）恰好等于体积比 `2.07×`——**省下的字节直接变成速度**。

### 6.4 结论二：NPU 利用率极低（<5%）

以 p3 长 prompt 为例：

```
prefill FLOPs ≈ 2 × 494 M × 1164 = 1.15 TFLOP，耗时 12.5 s → 0.092 TFLOPS
板端 NPU 标称 6 TOPS(INT8) → 利用率 ≈ 1.5%
```

即使在最好的 p1 短 prompt 上也只有 ~3%。原因：batch=1 的 GEMV 形状极不友好  
（矩阵乘退化成向量乘，NPU 的 MM 单元大面积闲置）+ 层间调度与 DDR 往返。  
**这解释了为什么"6 TOPS 的板子只能跑 17 tok/s"**——大模型推理拼的是带宽和访存效率，不是峰值算力。

### 6.5 结论三：长上下文让 prefill 坍塌

prompt 从 30 token 涨到 1164 token，prefill 吞吐从 178 降到 93 tok/s（−48%），TTFT 从 168 ms 涨到 12.5 s。  
两条原因：① 注意力是 `O(n²)`；② KV cache 从 0.3 MB 涨到 ~16 MB，每层都要读写。  
对于"长文档问答"类场景，**1164 token 就要等 12 秒**，这是 0.5B + 2 GB 平台的硬约束，  
工程上必须限制上下文长度（建议 ≤1024）。

### 6.6 结论四：CPU 也吃了 2 个核

decode 期间进程 CPU 稳定在 200–220%，即约 **2.2 个核**常驻。RK3576 只有 8 核（4×A72 + 4×A53），  
意味着跑一个 LLM 就吃掉 ~27% 的整机 CPU——如果板上还有视频/音频业务，必须预留。  
FP16 档反而只有 140%（数据量更大，NPU 侧等待更多，CPU 空转少）。

### 6.7 结论五：FP16 处于 OOM 边缘

FP16 峰值 HWM 1609 MiB / 1954 MiB 总量，系统可用内存最低只剩 **39.8 MiB**。  
本实验能跑通是因为采样线程与 KV cache 都很小；一旦上下文加长（KV 线性增长）、  
或系统里多一个常驻进程，就会触发 `OOM-killer`。**2 GB 板子上 FP16 不可用于生产**。

### 6.8 质量侧观察（定性，非基准）

- W4A16 回答条理正常，能正确抽取长文中的"INT4/INT8/INT16/FP16"；
- W8A8 与 W4A16 输出基本等价；
- 三档都会**中途截断**（64 token 上限），不是量化问题；
- 长 prompt 下 W8A8/W4A16 均把 FP16 漏掉了一项（答"INT4/INT8/INT16"），  
  说明 0.5B 模型本身的长文能力有限，量化的边际影响小于模型能力上限。

---

## 7. 工程建议

1. **默认选 W4A16**：587 MiB / 741 MiB RSS / 17 tok/s / 余量 660 MB，是 2 GB 板上唯一舒适的档位；
2. **W8A8 仅在需要更高数值保真时使用**：代价是 +160 MiB 体积、−2.6 tok/s、余量少 140 MB；
3. **FP16 只用于对照实验**，不要上生产；
4. **上下文 ≤1024 token**：超过之后 TTFT 的绝对值（>8 s）已经破坏交互体验；
5. **并发=1**：单核 NPU + 2.2 核 CPU 的现实下，多路并发只会互相拖慢；
6. 若要进一步提升 tok/s，优先方向是**降低每 token 的字节数**（更激进的量化 / 更小词表模型），  
   而不是调 NPU 频率（实测已固定 700 MHz 顶格，且温度仅 53 °C，没有降频）。

---

## 8. 复现步骤

```bash
# 0) VM 上准备（一次性）
export HF_ENDPOINT=https://hf-mirror.com           # VM 无法直连 huggingface.co
# 下载见 results 记录；转换脚本支持 DTYPES 选择

# 1) 三档转换（VM，约 3 分钟）
bash scripts/convert/convert_rkllm_all.sh          # 输出 build/rkllm/*.rkllm

# 2) 交叉编译 C++（VM）
bash scripts/build/build_cpp_aarch64.sh            # 输出 build/out/bin/llm_bench

# 3) 部署（WIN → BOARD）
bash scripts/sync/deploy_to_board.sh

# 4) 板端批量实测（BOARD）
sh /userdata/ai-infra/scripts/run_qwen_bench.sh 64

# 5) 取回结果（WIN）
bash scripts/sync/fetch_results.sh
```



---

## 9. 数据文件索引

| 文件                                                                | 内容                                 |
| ----------------------------------------------------------------- | ---------------------------------- |
| `results/exp-20261206-qwen05b_conversion.json`                    | 三档体积/耗时/SHA256/有效位宽                |
| `results/qwen05b_{fp16,w8a8,w4a16}_p{1_short,2_part,3_long}.json` | 9 组完整指标（含分阶段采样）                    |
| `results/qwen05b_*_tokens.csv`                                    | 逐 token 到达时刻与间隔（可复算 p50/p99）       |
| `src/prompts/p{1_short,2_part,3_long}.txt`                        | 三组 prompt 原文（30 / 44 / 1164 token） |
| `docs/quantization.md`                                            | 量化数学原理与位宽核算                        |
