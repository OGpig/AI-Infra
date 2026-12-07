# 主线路线图：C++ 直连 NPU 的调度与性能优化

> 2026-12-06 起，项目主线从"用 rkllm 跑模型"切换为"**自己组织 HF → 量化 → NPU 执行**"。
> rkllm 路线保留为**对照基线与格式参考**，不再作为交付路径。

---

## 0. 现状基线（已实测，见 exp-direct-matmul-review.md）

| 指标 | 直连（当前） | rkllm W4A16（对照） | 差距 |
|---|---:|---:|---:|
| TTFT（~44 token prompt） | 6 727 ms | 193 ms（32 token） | 35× |
| decode | 2.23 tok/s（447 ms/token） | 15.2 tok/s（65.8 ms） | 6.8× |
| RSS | **457 MiB** | 740.6 MiB | 优 38% |
| 温度 | 45.3 °C | 52.7 °C | 更低 |
| 质量（同题文本） | 明显更差（激活 INT8 单 scale） | 通顺 | 需修 |

已确认正确性：24 层数学逐项符合 Qwen2；168 投影 / **304,128 个 int32 与导出参考完全一致**；
`info.type = RKNN_INT8_MM_INT4_TO_INT32` = 真 W4A8（rkllm 不暴露）。

瓶颈已定位：**词表头在 CPU 上逐元素 bf16 点积 ≈ 单 token 的 55–75%**；权重每 tile 重拷 + 双 sync；
prefill 逐 token（无批处理）。

---

## 1. 优化 backlog（按收益/成本排序，每项都有验收口径）

> **P1 实测（2026-12-06 17:50）**：见 `results/exp-20261206-p1-headnpu.json`。
> 顺带确认了一件此前未知的事：**INT8 权重的 NATIVE 布局与 4bit 同构**（32×32 块、块内行优先），
> 因为按这个顺序打包后 qwen-run（NPU）与 qwen-board-cpu（CPU 整数回退）**逐 token 完全一致**。
> 数值差异仅来自词表头被量化成 INT8（不再用 BF16 点积），文本级别影响很小。

| # | 阶段 | 做什么 | 验收（在同一 prompt 上） | 预估收益 |
|---|---|---|---|---|
| **P1** ✅ 已完成 | 词表头上 NPU | `lm_head` 走 `rknn_matmul`（INT8×INT8，N 分块 4096 → 38 次调用）；BF16 词表在启动时按行量化成 INT8 | **decode 2.52 → 7.43 tok/s（2.95×）**，TTFT 4523 → 4277 ms；RSS 457 → 593 MiB | 396.6 → 134.5 ms/token |
| **P2** ✅ 已完成 | 权重常驻 | 每 tile 一个持久 context；加载时上传一次并**释放 host 副本**；run 只写 A、读 C | 每步固定成本 ~100 → **38.7 ms**；decode 7.43 → **12.4 tok/s**（同上下文）；RSS 593 → 619 MiB | 省掉 110 MB/token 的拷贝 |
| **P3/P6** ✅ 已完成 | prefill 批处理 | `Decoder::prefill` 批量前向（M=8；attention 按行因果、KV 按块写入） | TTFT 1.73 s → **0.683 s**；decode 13.7 → **16.5 tok/s**（首次超过 rkllm 15.2）；输出通顺 | — |
| **P4** ✅ 已完成（P2 后反转） | 调用合并 | `max_rows` 2048→8192，gate/up 由 3 块并为 1 块；**P2 后重测转为正收益** | 288→192 次调用；75.8→**72.7 ms/token（13.8 tok/s）**；mlp 相位 35.5→27.7 ms | 印证成本模型：少一次调用省 70µs |
| **P5** ✅ 首版完成 | 量化质量 | 逐线性 SmoothQuant（α=0.15，s clamp 0.5–2，离线折进 INT4 权重列，运行时按通道除 s） | **12 prompt 条件 PPL 15.95 → 4.64（−71%）**；rkllm W4A16 为 3.37；decode −19% | 质量大幅接近 rkllm，仍需逐层 α/AWQ |

P1/P3 决定"能不能比"，P2/P4 决定"能比多少"，P5 决定"敢不敢用"。

**P2 后的定量模型（微基准 + 相位计时）**：

```
单次 rknn_matmul 调用 ≈ 70 µs 固定 + 权重字节 × 0.09 µs/KB   （即 ~11 GB/s，LPDDR4X 带宽）
单步 ≈ 230 次调用 × 70 µs (16 ms) + 314 MB/11 GB/s (28.5 ms) + attention/silu
```
实测分相位（59 步平均）：`norm 0.32 · qkv 9.47 · attn 4.35 · o_proj 3.52 · mlp 35.51 · head 6.89 ms`。
**结论：已进入 DRAM 带宽约束**，继续提速只能"少读字节"或"少发调用"。

**P2 后新的两个瓶颈**：

1. **调用次数**：230 次/步 → 16 ms。合并 qkv（3→1）与 gate/up（2→1）可减约 120 次 ≈ 8 ms，需重导包。
2. **attention 随上下文线性增长**：实测 ~0.1 ms/位（512 上下文 ≈ 50 ms/步）。长上下文场景必须向量化（NEON/多线程），
   或把 QKᵀ、PV 交给 NPU。
3. **词表头 136 MB/token** 是最大单项字节；改 int4 只省 1 ms 且质量明显下降（实测 `你好： 你好：`）→ 保留 int8。

### 哪些矩阵还值得搬到 NPU（用实测成本判据）

| 候选 | 搬到 NPU 的成本 | 现在（CPU）的成本 | 判据 |
|---|---|---|---|
| 168 个线性投影 | **已在 NPU** | — | — |
| 词表头 | **已在 NPU**（int8） | 136 M MAC ≈ 300 ms | 已赚到 2.95× |
| Attention 的 QKᵀ / PV | 672 次调用/步 × 70 µs ≈ **47 ms** | ≈ 0.1 ms × 上下文（t=176 时 17.6 ms） | **盈亏平衡 t≈470**，短上下文搬过去是亏的 |
| Prefill 批处理（M=32） | **实测 M=32 可行**：4864 矩阵 272→17.1 µs/token（15.9×），896 矩阵 64.8→5.1 µs/token（12.7×） | 逐 token，M=1 | **该做**：TTFT 1.9 s → ~0.3 s，NPU 占空比 6% → 30%+ |

结论：**"把矩阵交给 NPU"的正确形态不是把 attention 也塞进去，而是把 M 做大**（prefill 批量），
因为单次调用有 70 µs 固定成本，M=1 的 GEMV 无法摊薄它。

### P6 实测结果（已完成）

| 项 | 结果 |
|---|---|
| TTFT（36 token prompt） | 1 725 ms → **683 ms（2.5×）** |
| decode（t≈50） | 13.7 → **16.5 tok/s**（rkllm 15.2） |
| RSS / 峰值 | 802 MiB（两套 context 各 178 MB 权重） |
| 批大小 | **M=8**；M=32 会退化（A 只能 per-layer 量化，整批共用一个 scale） |
| 已修 bug | 偏移重复（tile.row/col）、Up 输出越界、末块 last_state 取补零行、K 切块需行跨度 |

### P8：五个候选项逐个实测（2026-12-06）

| 选项 | 结果 | 数字 |
|---|---|---|
| ① attention 向量化 | ✅ 采用 | attn 410→254 ms/chunk；prefill 14.87→**12.88 ms/token**；decode **17.17 tok/s** |
| ② 融合 qkv / gate+up | ❌ 负收益，回退 | prefill 13.15 ms/token，decode 15.76，RSS 932（拷贝与 tile 效率吃掉收益） |
| ③ M=128 | ❌ 负收益，回退 | 12.01 ms/token 但 TTFT 794 ms（短 prompt 被 pad） |
| ④ 流水线双缓冲 | ⏸ 未实施 | 需线程模型改造；先做"attention 按 head 多线程"更划算 |
| ⑤ attention 搬 NPU | ❌ 成本模型否决 | 672 次/步×70µs≈47 ms，盈亏平衡 t≈470 |

结论：**"减少调用"的空间已经基本吃完**（prefill 3 次/token），剩下的在 CPU 侧的 attention/SiLU，
以及 NPU 与 CPU 的重叠（④）。

### P11：CPU 准备 / NPU 计算重叠（2026-12-07，实测否决）

④ 双缓冲在 P8 被搁置，本轮补做并给出实测结论：**负收益，已回退**。

| 版本 | 做法 | TTFT | decode |
|---|---|---:|---:|
| 基线（同步） | memcpy A → sync A → run → sync C → 累加，全串行 | **578–585 ms** | 14.7–17.0 tok/s |
| E1 每 tile 一个工作线程 | 主线程只写 A 并入队，线程做 sync/run/读 C/累加 | 670 ms | 16.8 tok/s |
| E2 每算子只唤醒一次 | E1 + 合并条件变量通知 | 672–679 ms | 15.7–17.0 tok/s |

三点原因：

1. **方向反了**：外部采样 NPU 负载只有 0–3%，是 NPU 在等 CPU；`QWEN_PROFILE` 显示
   prefill 每 chunk 中 attention 52.7 ms + SiLU 94.4 ms 合计占 36%，NPU 矩阵时间按微基准估算仅约 7%。
2. **没有可并行的独立算子**：每层内 norm → qkv → RoPE/KV → attention → o_proj → gate/up → SiLU → down
   是严格数据依赖链；tile 又在 P4/P10 被合并到每算子 1 个，双缓冲最适用的"下一 tile"粒度已不存在。
3. **线程开销超过理论上限**：即使完美隐藏 NPU 时间也只省约 7%，实测跨线程调用 RKNN 倒退 15–17%，
   与 attention 8 线程实测变慢（254→584 ms）一致——8 核共享 LPDDR4X 上增加活动线程普遍负收益。

保留的副产物：修复 `decoder.cpp` 未使用 lambda 导致的 `-Werror` 失败、QWEN_CPU 构建屏蔽 FP16 接口、
部署脚本 `du` 容错。下一步若要压 prefill，应直接削减 CPU 标量成本（SiLU 查表/NEON），而不是引入线程。

### P5 首版：带校准的 SmoothQuant（2026-12-07）

做法：HF 参考模型上 12 条 prompt 采逐层逐通道激活峰值；`s = clamp(act^α / w_max^α, 0.5, 2)`，
几何均值归一；离线把 s 折进 INT4 权重列并重算行 scale；运行时把该层输入按通道除以 s。
α=0 对照包与基线 151,936 维 logits 逐值一致（corr=1、maxdiff=0），证明接线正确。

| 方案 | 条件 PPL（12 prompt） | decode |
|---|---:|---:|
| 基线 W4A8 | 15.95 | 17.4–18.4 tok/s |
| SmoothQuant α=0.15 | **4.64** | 14.6–15.0 tok/s |
| rkllm W4A16 | 3.37 | 15.9 tok/s |

12 条里 11 条下降，唯一回退是短诗 prompt。α 扫描非单调（0.05→11.79，0.1→5.54，0.15→5.14，
0.2→6.71，0.3→5.82），0.15 最好。下一步：把 s 折进 RMSNorm 权重与 V 投影行 scale，
消掉 5/6 的运行时除法；再考虑逐层 α 或 AWQ group=128。

### P7 已完成：批大小从 8 提到 64（关键突破）

**绕过"A 只能 per-layer 量化"**：NPU 只要求 A 侧有一个 scale，但**这个 scale 不必共享**——
每行各自归一化，NPU 出原始累加，CPU 再按行乘回各自的 scale，数学上等价于 per-row 量化。
于是不需要 FP16 激活（那条路径本来也没调通）。

| 批大小 | ms/token | 文本质量 | 备注 |
|---:|---:|---|---|
| 8（共享 scale） | 18.78 | 一般 | 旧方案 |
| 32（per-row） | 15.50 | 好 | — |
| **64（per-row）** | **14.87** | 好 | 采用 |

- **每 token NPU 调用：24 → 3**（192 次/64 token），与 rkllm 的 ~2.6 持平；
- TTFT 1 725 → **620 ms**；decode 16.96 tok/s；RSS 619 → 884 MiB（两套 context + C 缓冲 M×N×4）；
- **瓶颈转移**：attention 410 ms/chunk（50%，O(t²) 标量）、SiLU 104 ms（13%，标量 exp）。
  NPU 调用已不是瓶颈。

### P6 遗留（P7 原计划）

1. **F16 激活（type 7）数值不对**：同输入与 int8 路径差异过大，未定位；修好后可放大 M、且无共享 scale 问题。
2. **两套 context 重复占权重**：需用 `create_dynamic_shape` 让 M=1 与 M=8 共享 B，或 prefill 后卸载 M=8 再装载 M=1。
3. TTFT 仍 683 ms（rkllm 193 ms）：剩余在"每块 192 次调用"的固定开销与 CPU 侧 attention/norm。

### P6 原设计（存档）

| 步骤 | 内容 | 风险 |
|---|---|---|
| 1 | `Backend` 增加 M 参数与 `upload_batch/run_batch`；A 改 FP16（type 7 `F16×INT4`），避免"A 只能 per-layer 量化"的粒度冲突 | 需确认 type 7 在本平台可用（探针里未测 A=FP16 组合） |
| 2 | `Decoder::prefill(ids)`：按 32 切块，块内做带因果掩码的注意力，写入 KV | 批量 attention 要正确处理块内因果 + 历史 KV |
| 3 | 数值校验：与逐 token prefill 的 KV 比对（应逐位一致，除 fp16 A 的舍入差） | 若 A 改 FP16，KV 会有微小差异，需要接受或改用 int8 整批 scale |
| 4 | 测 TTFT 与 NPU 占空比 | — |

---

## 2. 度量口径（与既有实验一致，不另立标准）

- **TTFT**：prompt 跑完并算出第一个 token 的时间。当前程序只报总秒数，
  用 `tools/bench_external.py` 两点差分（steps=6 与 26）得到，
  已确认两次都不触发 EOS（否则斜率无效——这是第一次测量踩过的坑）。
- **decode tok/s**：`1 / 每 token 秒`，每 token 含 lm_head。
- **RSS / HWM**：外部 20 ms 采样 `/proc/<pid>/status`。
- **NPU**：`/sys/class/devfreq/27700000.npu/cur_freq` 与 `/sys/kernel/debug/rknpu/load`。
- **质量**：同一 prompt 与 rkllm W4A16 并排看文本；量化对比用 wikitext PPL（research/rkllm-codec）。

所有结果写 `results/`，每轮记录 commit + 参数（kv 精度、clip、steps）。

---

## 3. 代码与同步（唯一事实源）

```
repo  research/direct-matmul-dec06/cpp/        # 源码（唯一事实源，入库）
VM    ${VM_DIR}/research/direct-matmul-dec06/  # 编译 + 权重包 pkg / pkg75
BOARD ${BOARD_DIR}/research/direct-matmul-dec06/{cpp,pkg,pkg75}
```

```bash
bash scripts/sync/sync_direct_npu.sh push     # 仓库 → VM 源码
bash scripts/sync/sync_direct_npu.sh build    # VM make（qwen-run / qwen-board-cpu / qwen-export）
bash scripts/sync/sync_direct_npu.sh deploy   # VM → 板端（二进制；包已存在则跳过，FORCE=1 重传）
bash scripts/sync/sync_direct_npu.sh check    # 板端数值自检 + 一次生成
bash scripts/sync/sync_direct_npu.sh all
```

约定：
- 相对路径在 repo 与 VM 完全一致（`research/direct-matmul-dec06/cpp`），
  Makefile 里的 `../../../third_party/rknn/{include,lib}` 在两端都能解析；
- 权重包（各 ~380 MB）、`build-local/`、`*.npy` 不入库（见 `.gitignore`）；
- 原始实现仍在分支 `experiment/qwen-direct-matmul-dec06`（提交 `7daaeb8`），**不回改该分支**；
  主线修改只发生在 `main` 的这份拷贝上，需要时再合并回去。

---

## 4. 边界与风险

| 风险 | 说明 | 应对 |
|---|---|---|
| M=1 的 GEMV 效率 | 字符串里有 `need kernel tile for M=%d`，小 M 可能被 pad | P3 用 M=32 批处理，顺带解决 |
| 注意力仍在 CPU | O(t) 标量，长上下文会变主导 | 上下文 ≥512 时再评估是否上 NPU |
| 质量与性能耦合 | 激活 INT8 省带宽但掉点 | P5 用平滑；不行就退回 FP16 激活 |
| 单一模型结构 | 目前只支持 Qwen2.5-0.5B 单轮贪心 | 先不做通用化，等性能达标 |

---

## 附：对瓶颈清单（16/17）的逐条实测回应

| 条目 | 实测结论 | 关键数字 |
|---|---|---|
| 16.1 每层同步 | API **无异步**：`rknn_matmul_run` 同步返回；每次调用约 20 个 ioctl | strace：23,759 ioctl/运行，占系统调用时间 75%，34 µs/次 |
| 16.2 M=1 利用率 | M=1 是 GEMV，成本由权重字节决定 | M=1 272 µs vs M=64 888 µs（**13.9 µs/token，19.6×**）；NPU load 0–1% |
| 16.3 动态 shape 共享 B | **API 层可共享，端到端无收益** | 三档 B.size 均为 2,179,072；M=1 252.5 µs、M=64 888.1 µs、切换 0.7 µs（rc=0）；但 RSS 仍 884 MiB、decode 14.6/15.1/16.4（噪声 ±6%）→ 已回退 |
| 17.1 attention 长上下文 | 确实会成为绝对瓶颈 | 实测 ~0.1 ms/位置：t=512≈50 ms/步，t=32768≈3.3 s/步 |
| 17.2 标量循环 | 已加 fp32 快路径，仍无多线程/FlashAttention | attn 410→254 ms/chunk（−40%），prefill 14.87→12.88 ms/token |
| 17.3 临时 vector | 暂非主要成本 | step 的 norm 相位仅 0.32 ms（含分配） |
| 17.4 INT8 KV | 只省内存，不改速度 | 2.22 vs 2.23 tok/s；KV 86→23 MB |
| 17.5 词表头 | NPU 比 CPU 快 2.95×，但启动要重新量化词表 | CPU 396.6 vs NPU 134.5 ms/token；启动 wall 4.22 s（无头）→ 5.91 s（有头） |

### P10：qkv 融合（已验证等价，耗时中性）

| 项 | 前 | 后 |
|---|---:|---:|
| 每层 NPU 调用 | 8 | **6** |
| qkv 相位 | 47.0 ms/chunk | 47.8 ms/chunk |
| TTFT | 620 ms | 601 ms |
| 输出文本 | — | **逐字一致** |

结论：融合把 3 次调用并成 1 次，但 qkv 相位是 **CPU 主导**（逐行量化 64×896 + 拆回 q/k/v 拷贝 + acc 清零），
省下的 ~190 µs/层被抵消。保留（等价、不变差、调用数下降），但不算性能优化。

### P9：启动与内存（已完成）

| 项 | 前 | 后 | 备注 |
|---|---:|---:|---|
| 启动 wall | 5.49 s | **4.19 s** | 词表头预量化进包（省 1.3 s 的重新量化） |
| RSS | 884 MiB | **626 MiB** | embedding 改 mmap + 不再整表量化 |
| 包大小 | 441 MB | 571 MB | +136 MB（head.*.w8）换 258 MB 常驻内存 |

踩坑：预量化 tile 必须按 **NATIVE 布局（[nb][kb] 的 32×32 块）** 打包；第一次写成行优先，
生成结果是乱码，而 `--head cpu` 正常 —— 这个对照迅速把问题锁在"tile 字节序"而非权重。

attention 多线程（8 线程）实测更慢：attn 254→584 ms/chunk。原因是内存带宽与功耗/温度受限，
不是线程本身的错。已回退，保留串行 + fp32 快路径。

### 关于 16.3 的方法学备注

三轮探针才拿到可用配置，过程本身值得记录：

1. 第一版把 A/C 按"最大 M"分配后绑定给所有档位 → M=1 也被当作 64 行计算（923 µs vs 272 µs，3.4× 劣化）；
2. 第二版在 `run` 之后再调 `set_dynamic_shape` → 库内部抛 `std::out_of_range`；
3. 第三版：**每档独立 A/C + 只共享 B**，`set_dynamic_shape` 在首次使用前调用 → 全部 rc=0，速度正常。

但端到端跑下来，RSS 没降（884 MiB）、decode 落在噪声带内 —— 说明"共享 B"省下的 178 MB
并没有体现在进程 RSS 上（很可能 rknn 运行库内部另有一份拷贝）。
**结论：不为这点不确定收益引入动态 shape 的复杂度，保留双 context 实现。**
