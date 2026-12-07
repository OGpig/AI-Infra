# 端侧 LLM 推理工程手册：发现问题 → 分析问题 → 解决问题

> 场景：RK3576（8×A-core，2 GB，Buildroot）+ Qwen2.5-0.5B + 自建 C++ 驱动，
> 权重 INT4、激活 INT8、KV 可 FP32/INT8，矩阵走 `rknn_matmul`（W4A8）。
> 本文所有数字来自本仓库 2026-12-06/07 的实测，不是通用建议。

---

## 0. 先建立"四本账"

任何一次"慢/卡/糊/爆内存"，先归到下面四本账之一。归错账，后面所有优化都会打偏。

| 账本 | 公式 | 在当前栈里的对应 | 判据 |
|---|---|---|---|
| 算力账 | `C = FLOPs / 峰值算力` | NPU 6 TOPS；CPU 标量 attention/SiLU | 只有 `C` 接近实测耗时才是 compute-bound |
| 带宽账 | `T = 搬运字节 / 有效带宽` | 权重 178 MB/token + 词表 136 MB/token；实测 ~11 GB/s | decode 的 DRAM 地板 ≈ 28.5 ms/token |
| 容量账 | `RSS/HWM ≤ 可用内存` | 权重常驻 + 双 context + KV + 临时缓冲 | FP16 rkllm HWM 1605 MiB，可用只剩 37 MiB → 贴 OOM |
| 调度账 | `T = 调用次数 × 固定开销 + gaps` | 每次 `rknn_matmul_run` ≈ 70 µs + 字节×0.09 µs/KB | prefill 144 次/36 token；decode 182 次/token |

**先算地板，再看差距。** 例如 decode 实测 55–68 ms/token，而带宽地板 28.5 ms：
差距 2 倍，说明一半时间不在 DRAM，而在调用固定开销和 CPU 侧量化/反量化/attention。
如果不先算地板，很容易把"带宽受限"误判成"NPU 没跑满"，然后去做无效的多线程。

---

## 1. 板上到底能观测什么

### 1.1 系统计数器

| 想看什么 | 文件/命令 | 注意 |
|---|---|---|
| 进程内存 | `/proc/PID/status` 的 `VmRSS`/`VmHWM` | HWM 是峰值，OOM 看它；RSS 是当前 |
| 内存分项 | `/proc/PID/smaps_rollup` | 匿名 vs 文件映射，判断 mmap 是否真省 |
| CPU 时间 | `/proc/PID/stat` 的 utime/stime，或 `getrusage` | 100% = 一个逻辑核；多线程会超过 100% |
| NPU 频率 | `/sys/class/devfreq/27700000.npu/cur_freq` | 700 MHz 是当前档 |
| NPU 负载 | `/sys/kernel/debug/rknpu/load` | 驱动窗口统计，不是本进程硬件计数器；短请求可能采到 0% |
| eMMC 读 | `/sys/block/mmcblk0/stat` 第 3 列（扇区） | 两次采样差值；`/proc/PID/io` 板上没有 |
| 温度 | `/sys/class/thermal/thermal_zone0/temp` | 长时间跑会掉频，A/B 要交替顺序 |
| 缺页 | `getrusage` 的 `ru_majflt` | major fault 才代表真读盘；minor 是 page cache |
| 系统调用 | `strace -f -tt -T -c` | 看 ioctl/munmap/close 的次数与单次耗时 |

采样工具：`tools/bench_external.py`（20 ms 采 RSS/HWM/NPU/温度）、
`tools/ttft_board.py`（15 ms 采样 + `TTFT_PHASE` 标记）、`tools/stage_compare_board.py`
（阶段对比 + ftrace）。采样本身有开销，只用于定位，不用来报最终吞吐。

### 1.2 代码内打点

- `QWEN_PROFILE=1`：每个 chunk 打 `norm/qkv/rope/attn/o_proj/mlp/silu` 的毫秒；
- `TTFT_PHASES=1`：`ready / prefill_math_done / cleanup_done / first` 四个 `CLOCK_MONOTONIC`
  时间戳，同时带 `getrusage` 的 user/sys、major faults、HWM；
- 逐 token 时间戳：decode 的每个 token 打一次，才能区分首 token 和后续 token。

**打点原则**：时间戳用 `steady_clock`（对应 Linux `CLOCK_MONOTONIC`），不要用 `system_clock`；
打点本身要能在关闭时零开销（`std::getenv` 只读一次，分支可预测）。

---

## 2. 七步定位法

### Step 0：定义指标和基线

一次只认四个数：TTFT、TPOT/decode tok/s、RSS/HWM、PPL（质量）。
先把当前 commit、包、prompt、steps、温度记下来。没有基线的优化都是猜。

### Step 1：分阶段，先把"哪一段"找出来

```
进程启动 → 模型加载 → prefill 数学 → 清理 → 首 token → decode → 结束
```

用 `TTFT_PHASE` 四个标记切。典型结果：

- 短 prompt "你好" 533 ms：模型就绪→prefill 数学结束 324 ms，**清理 188 ms**，head 21 ms；
- 长 prompt 229 IDs：prefill 4.14 s，其中 **attention 2.34 s、MLP 1.32 s**。

如果清理占 35%，你去优化 attention 是白费；如果 attention 占 56%，你去优化加载也是白费。

### Step 2：建成本模型，算"应该多久"

```
单次 matmul ≈ 70 µs + 权重字节 × 0.09 µs/KB      （≈ 11 GB/s）
prefill 36 token：144 次调用 → 固定开销 ≈ 10 ms；权重字节 178 MB → 16 ms
decode：182 次调用 → 12.7 ms；字节 314 MB → 28.5 ms
```

把实测和模型对齐，差值就是"CPU 侧"或"调度空洞"。例如 prefill 实测 405 ms，
模型只解释 26 ms，剩下 379 ms 必然在 CPU 标量算子（实测 attention 52.7 + SiLU 94.4 +
量化/反量化/拷贝）。

### Step 3：微基准/探针，一次只改一个变量

仓库里已有的探针：

| 探针 | 回答什么问题 |
|---|---|
| `probes/mm_bench.cpp` | 单次调用成本、M 扫描 |
| `probes/mm_bench_gap.cpp` | 调用间隙是否导致降频 |
| `probes/mm_probe_dyn3.cpp` | 动态 shape 能否共享 B |
| `probes/mm_f16_numeric.cpp` | type 7 与 type 11 的真实权重数值是否一致 |
| `probes/mm_f16_synth.cpp` | 合成 B/A 下 type 7 的布局/编码语义 |

原则：**合成数据正确不代表真实数据正确**。FP16 探针就是合成全对、真实 tile 全错，
如果只跑合成就会误判"能用"。

### Step 4：A/B，同二进制、同输入、交替顺序

- 同一份二进制用环境变量切（`QWEN_OVERLAP`、`QWEN_ACT_CLIP`），避免编译差异；
- 同一批 token ID（`--ids`），避免 tokenizer/模板差异；
- 交替顺序（A,B,B,A），至少 2 轮，报中位数和范围；
- 温度、page cache、NPU ondemand 都会漂，单轮数字不下结论。

### Step 5：正确性验证，先于性能结论

- `./qwen-run check pkg`：168 投影 / 304,128 个 int32 与导出参考逐值一致；
- 首 token 完整 151,936 维 logits 对比（`--dump`），算 corr / maxdiff；
- 新量化方案先做 `alpha=0` 恒等性（见第 4 节）。

### Step 6：决策与记录

保留/回退只看三件事：质量是否等价、端到端指标是否改善、代价（内存/CPU/复杂度）是否可接受。
每次实验落 `results/*.json`、`docs/commands.md`、一次 commit。失败也记录，否则下一轮会重复踩。

---

## 3. CPU + NPU 协同：先判"谁在等谁"

### 3.1 机制

- `rknn_matmul_run` 是**同步**的：调用线程在 NPU 跑完前阻塞；
- 每个 tile 一个持久 context，A/B/C 各一块设备内存；权重只在加载时 `memcpy + sync` 一次；
- 同一 tile 建两个 context（M=1 和 M=64），decode 用 M=1，prefill 用 M=64；
- 激活量化在 CPU：每行求 peak → `s=peak/127` → int8 码；NPU 出 int32 累加，CPU 再乘回
  `s × 权重行 scale + bias`。

### 3.2 观察

```
QWEN_PROFILE=1 ./qwen-run generate pkg9 --prompt ... --steps 6
# [profile] steps=5 per-step(ms): norm/qkv/attn/o_proj/mlp/head
# [prefill] chunks=1 tokens=36 per-chunk(ms): norm/qkv/rope/attn/o_proj/mlp(silu)
```

配合 `/sys/kernel/debug/rknpu/load`：如果 NPU 负载 0–3%、prefill 却 11 ms/token，
说明**不是 CPU 在等 NPU，而是 NPU 在等 CPU**。

### 3.3 判据

| 现象 | 结论 | 下一步 |
|---|---|---|
| NPU load 低 + CPU 相位高 | CPU-bound | 削 CPU 标量算子，别加线程 |
| NPU load 高 + 调用次数多 | 调用开销/带宽 | 合并 tile、增大 M、减少字节 |
| 两者都低 + gap 大 | 调度/同步空洞 | 查 strace、看是否在等 ioctl/清理 |
| 加线程后更慢 | 带宽/功耗竞争 | 回退，先减数据量 |

### 3.4 案例：为什么线程重叠失败

E1/E2 把 `sync A → run → sync C → 累加` 放进工作线程，主线程继续准备下一个 tile。
结果 TTFT 585→670 ms（+15%）。原因不是"重叠没用"，而是：

1. P4/P10 的 tile 合并让每个算子只剩 1 个 tile，"下一个 tile"根本不存在；
2. 每层是严格依赖链：norm→qkv→RoPE→attention→o_proj→gate/up→SiLU→down，没有可并行的独立算子；
3. NPU 只占 prefill 的 ~7%，理论上限就小，跨线程调用 RKNN 的开销却达 15–17%。

对比 DeepInfer 的 zero-overhead scheduling：它重叠的是**上一步已经算完的 CPU 后处理**
（`forward(N) → post_process(N-1) → sample(N)`），不是依赖当前结果的下一步准备。
**可重叠的必须是"已就绪、与当前设备计算无关"的工作。**

### 3.5 正确的协同优化

- **双 NPU 核分词表头**：151,936 行分 38 个 tile，两个核各 19 个，提交线程在 C 同步后
  本地反量化+选局部最大，最后按词表序合并；实测 head 窗口 11.177 ms，两核作业窗口相交 6.121 ms。
- **CPU 预算**：`taskset` 把推理放 4–7 大核（dedicated）、允许等待休眠（passive）、
  或只给 4–5 两核（shared，配合业务）；实测 30 IDs TTFT 321/324/342 ms，
  229 IDs 1675/1685/2135 ms，TPOT 55–70 ms。
- **不要**在没有异步 API 的前提下，用线程去"假装"重叠有依赖的算子。

---

## 4. 量化补偿：把"糊"拆成三层误差

### 4.1 三层误差

| 层 | 误差来源 | 观测/隔离方法 |
|---|---|---|
| 权重 | INT4 per-row scale，行内列共用步长 | 换 group=128 / AWQ；看 `.ref` 与 FP32 的 rel_L2 |
| 激活 | INT8 per-row scale，outlier 压平正常通道 | SmoothQuant；对比 `--head cpu`、clip、alpha=0 |
| KV / head | KV INT8、head INT8 | `--kv fp32` vs `int8`；`--head cpu` vs `w8` |

一次只换一层。比如文本变差，先 `--kv fp32`（排除 KV），再 `--head cpu`（排除 head），
再 `--head w8`，最后才动主干。

### 4.2 数值验证链（顺序不能反）

1. **导出参考**：`export.cpp` 用确定性输入 `x_j=(j*117+19)%255-127` 写 `<key>.ref`；
2. **整数自检**：`qwen-run check` 比对 304,128 个 int32；
3. **恒等性**：新方案先做一个"不改变数学"的版本（SmoothQuant 的 `alpha=0`），
   与基线比首 token 完整 logits，必须 `corr=1, maxdiff=0`；
4. **端到端质量**：条件 PPL（见 4.3）；
5. **逐 prompt 胜负**：平均 PPL 会掩盖单条回退。

### 4.3 质量指标：条件 PPL

把生成文本接在 ChatML prompt 后，用 HF 参考模型只对 response token 计 NLL：

```
PPL = exp(mean(-log p(y_t | prompt, y_<t)))
```

12 条 prompt、32 token 贪心。结果：

| 方案 | PPL |
|---|---:|
| 基线 W4A8 | 15.95 |
| SmoothQuant α=0.15 | **4.64** |
| rkllm W4A16 | 3.37 |

12 条里 11 条下降，唯一回退是短诗（3.35→9.51）。这比"看起来通顺"可靠得多。

### 4.4 SmoothQuant 的具体算法

校准（VM，FP32 HF 模型）：

```
hook 输入 [1,S,K] → amax(dim=(0,1)) → [K] 逐通道历史最大
q/k/v 共用 s_attn；gate/up 共用 s_mlp；o、down、head 各自
s_j = clamp(act_j^α / wmax_j^α, 0.5, 2.0)，再除以 exp(mean(log s))
```

导出：

```
W'[i,j] = W[i,j] * s_j
peak_i = max_j |W'[i,j]|
scale_i = peak_i / 7
q[i,j] = round_half_even(W'[i,j] / scale_i)，clamp ±7
```

运行时：

```
x'_j = x_j / s_j
a = max_j |x'_j| / 127
q_j = round(x'_j / a)
acc = Σ q_j * q_w[i,j]
y_i = acc * a * scale_i + bias_i
```

浮点上 `(x/s)·(W·s)=xW`；量化后误差重新分配。α=0.15 是实测平衡点：
α 太小不迁移（0.05→PPL 11.79），太大伤 INT4 权重（0.3→5.82）。

### 4.5 FP16 激活为什么被否决

- 合成 B/A：type 11 与 type 7 逐值一致（N=128/4864、M=1/4、全 nibble、onehot 各列）；
- 真实 q_proj tile、同一整数 A：type 11 `C[0]=4356` 与 `.ref` 完全一致，type 7 `C[0]=-4053`，
  rel_L2=1.48；
- 排除 A normal/native 布局、A 缩放 1/8–1/64、B 编码/布局、M 大小；
- 结论：该驱动组合下 type 7 不可用。**合成正确不代表真实正确**，这是探针设计的教训。

### 4.6 调参顺序

1. 先 `alpha` 扫描（0/0.05/0.1/0.15/0.2/0.3），看 PPL 曲线；
2. 再 `clamp` 收紧（如 0.5–2.0），防止单通道撑爆行 scale；
3. 再分组消融（attention-only / MLP-only），确认收益来源；
4. 最后逐层 α 或 AWQ group=128。

---

## 5. 内存瓶颈：容量账怎么算

### 5.1 账本

```
总 RSS ≈ 权重（磁盘映射/匿名） + KV + 激活临时缓冲 + 双 context + 运行时/库
```

Qwen2.5-0.5B 实测：

- `pkg9`：权重 INT4 178.9 MB + 词表 272 MB（mmap）+ 预量化 head 136 MB；RSS 622 MiB；
- `pkg_sq_a015`：多 0.6 MB smooth 向量，RSS 622 MiB；
- rkllm W4A16：RSS 741 / HWM 982 MiB；W8A8：901/1142；FP16：1365/1605，加载期系统可用最低 37 MiB。

### 5.2 观测

```
python3 tools/bench_external.py --repeats 1,16 -- ./qwen-run generate ...
# RSS=622MiB HWM=623MiB

cat /proc/PID/smaps_rollup     # Anonymous / file-backed 分项
free -m                        # 系统可用；低于 100 MiB 就要警惕 OOM
```

### 5.3 优化手段与代价

| 手段 | 效果 | 代价/坑 |
|---|---|---|
| embedding `mmap` 只读 | RSS −258 MB（P9） | 文件页仍计入 RSS，但可回收；不要整表量化 |
| 权重上传后释放 host 副本 | 省一份 178 MB | 不能再从 host 重传；context 要常驻 |
| 预量化 head 入包 | 启动 −1.3 s，省运行时 136 MB 临时 | 包 +136 MB；tile 必须按 native 布局 |
| `drop_batches()` | prefill 后释放 M=64 context | 下次 prefill 要重建/重传 |
| KV INT8 | KV 86→23 MB | 速度不变，精度略降 |
| 双 context 共享 B | 理论省 178 MB | 实测 RSS 没降，库内另有拷贝 → 回退 |

### 5.4 判据

- HWM 与系统可用内存的差值 < 10% → 先降峰值，不要谈吞吐；
- RSS 稳定但 HWM 很高 → 看加载期临时缓冲（词表量化、context 创建）；
- RSS 随上下文线性涨 → KV；按 `2·L·d_kv·b_e` 算，别猜。

---

## 6. IO 瓶颈：先证明"真的是 IO"

### 6.1 观测

```
# 两次采样差值（512B 扇区）
cat /sys/block/mmcblk0/stat

# 系统调用/单次耗时
strace -f -tt -T -c ./qwen-run generate ...

# 缺页
grep VmHWM /proc/PID/status；getrusage 的 ru_majflt
```

### 6.2 案例：188 ms 的"清理"不是 IO

短 prompt 533 ms 里，prefill 数学结束到进程退出有 188 ms。strace 显示这段是
**864 次 ioctl、720 次 munmap、720 次 close**——逐 tile 销毁 A/B/C 和 matmul context，
不是读模型文件。`mmc_read_sectors` 为 0、major faults 为 0，直接排除 IO。
修法：最后一次用完、同步好 C 后交给后台线程回收，保留 decode context，首 token 前 join；
末尾等待 188→约 1 ms，但前面计算+重叠回收窗口 324→403 ms，净收益约 130 ms。

### 6.3 IO 优化

- 包内文件多（~230 权重 + 38 head + 169 smooth），每次 open/read/close 有 syscall 开销；
  可打成单 blob + offset 表，减少文件数；
- `mmap` + 顺序读，避免随机小读；冷启动与热启动分开报；
- 预量化 head，避免启动时重新量化 1.4 亿次；
- 用 `posix_fadvise`/readahead 只在确定顺序读时有效，别盲目加。

### 6.4 判据

| 信号 | 结论 |
|---|---|
| `mmc_read_sectors` 接近 0、major faults 0 | 不是 IO，查计算/同步 |
| 加载期 major faults 高、扇区大 | 真 IO，冷启动 |
| 运行期 RSS 不涨但延迟周期性尖峰 | 可能是 page cache 回收/内存压力 |
| `close/munmap/ioctl` 占 sys 时间高 | 资源销毁，不是 IO |

---

## 7. 实验设计规范

1. **同输入**：用 `--ids` 固定 token 序列，避免 tokenizer/模板差异；
2. **同二进制**：用环境变量切开关，避免编译差异；
3. **交替顺序**：A,B,B,A；至少 2 轮；报中位数和范围；
4. **单变量**：一次只改 alpha、只改线程数、只改 KV 精度；
5. **先正确后性能**：check / logits / alpha=0 恒等性通过，再谈毫秒；
6. **记录原始输出**：`results/*.jsonl` 保留 argv、env、逐采样；`commands.md` 追加命令；
7. **失败也提交**：负收益写清原因，避免下一轮重复。

噪声源：温度（长时间跑掉频）、page cache（冷/热启动）、CPU governor（performance）、
NPU ondemand、背景业务。A/B 必须轮换，不能先跑 A 再跑 B。

---

## 8. 案例库（按"现象→测量→根因→修法"）

| 现象 | 测量 | 根因 | 修法/结果 |
|---|---|---|---|
| TTFT 6.7 s，decode 2.2 tok/s | 相位：head 占 55–75% | 词表头在 CPU 逐元素 bf16 点积 | head 上 NPU INT8：decode 2.52→7.43 tok/s |
| 每次调用都重拷权重 | 微基准：单次 70 µs + 字节 | B 每 tile 重传 | 持久 context：固定成本 100→38.7 ms |
| prefill 逐 token | M 扫描：M=32 每 token 降 15.9× | 无批处理 | M=64 批处理：TTFT 1.73 s→0.62 s |
| 288 次调用/token | 成本模型 | tile 太碎 | max_rows 2048→8192：288→192 次 |
| 线程重叠更慢 | A/B：585→670 ms | 依赖链 + 线程开销 | 回退；改做双核 head/CPU 预算 |
| 文本糊 | 同 ID 文本 + PPL 15.95 | 激活 INT8 单 scale | SmoothQuant α=0.15：PPL 4.64 |
| FP16 激活"看起来能跑" | 合成正确、真实 tile rel_L2 1.4 | 驱动 type 7 不可用 | 否决，保留探针 |
| 短 prompt 末尾 188 ms | strace：864 ioctl/720 munmap | 逐 tile 销毁 context | 异步回收，末尾 1 ms |
| 长 prompt attention 2.34 s | 相位 + OpenMP 4 线程 | CPU 因果 attention | attention 1.34 s，MLP 1.50 s，净省 0.81 s |
| FP16 rkllm 贴 OOM | HWM 1605 MiB，可用 37 MiB | 容量账 | 不部署 FP16；W4A16 982 MiB |

---

## 9. 每轮实验 checklist

- [ ] 基线 commit / 包 / prompt / steps / 温度记下
- [ ] 先算四本账，写"预期耗时"
- [ ] 分阶段标记，定位到 load/prefill/decode/head/cleanup
- [ ] 一次只改一个变量，同二进制、同 IDs、交替顺序
- [ ] 先过 check / logits / alpha=0，再看毫秒
- [ ] 报中位数 + 范围，不报单轮最好值
- [ ] `results/` 落原始 JSONL，`commands.md` 追加命令
- [ ] commit 信息写清"改了什么/前后数字/结论"

---

## 10. 面试怎么讲（一条主线 + 三个数字）

主线：**先算地板，再定位阶段，再证伪假设，最后只改一个变量。**

三个数字：

1. prefill 36 token 的 NPU 固定开销约 10 ms、带宽 16 ms，实测 405 ms → 瓶颈在 CPU 标量，
   不是 NPU；
2. decode 314 MB/token ÷ 11 GB/s = 28.5 ms 地板，实测 55–68 ms → 一半在调用开销和 CPU；
3. SmoothQuant 把 12 prompt 条件 PPL 从 15.95 降到 4.64，代价 decode −19%，
   并用 alpha=0 恒等性证明实现正确。

一句收尾：**端侧推理不是"把模型跑起来"，而是持续维护四本账的平衡；
每次优化都要能回答"省的是字节、调用、CPU 周期，还是峰值内存"。**
