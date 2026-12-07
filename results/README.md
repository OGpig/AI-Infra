# 实验结果索引

命名：`exp-YYYYMMDD-<主题>.json`。每个文件都含"改了什么 / 前后数字 / 结论"，可直接复算。

## 直连 NPU 主线（HF → 自己的量化 → rknn_matmul）

| 文件 | 主题 | 关键数字 |
|---|---|---|
| `exp-20261206-p1-headnpu.json` | 词表头上 NPU（CPU bf16 点积 → INT8×INT8） | decode 2.52 → **7.43 tok/s**；RSS 457 → 593 MiB |
| `exp-20261206-p2-resident.json` | 权重常驻（每 tile 一个 context，上传后释放 host 副本） | 每步固定成本 ~100 → **38.7 ms**；decode 7.43 → 12.4 |
| `exp-20261206-p2b-profile.json` | 微基准 + 分相位 | 单次调用 = 70 µs + 字节/11 GB/s；mlp 占 59% |
| `exp-20261206-p4-tilemerge.json` | N 方向 tile 合并（288→192 调用） | **负收益**（P2 前 memcpy 主导）；K=4864 单 tile 被 NPU 拒绝 |
| `exp-20261206-p5-tilemerge2.json` | 同上，P2 后重测 | **转正**：75.8 → 72.7 ms/token；mlp 35.5 → 27.7 ms |
| `exp-20261206-mbatch-probe.json` | M>1 探针 | 896×4864：M=1 272 µs → M=32 **17.1 µs/token（15.9×）** |
| `exp-20261206-p6-batch-prefill.json` | 批量 prefill（M=8） | TTFT 1725 → **683 ms**；decode 16.5（首超 rkllm 15.2） |
| `exp-20261206-p7-batch-scale.json` | 按行归一绕过 per-layer 限制 | 调用/token 24 → **3**；prefill 15.5 → 14.87 ms/token |
| `exp-20261206-p8-options-sweep.json` | 五个候选逐个实测 | attention 向量化 ✅（attn −40%）；融合 ❌；M=128 ❌；双缓冲 ⏸；attention 上 NPU ❌（t>470 才划算） |
| `exp-20261206-p9-startup-mem.json` | 词表头预量化入包 + embedding mmap | 启动 5.49 → **4.19 s**；RSS 884 → **626 MiB** |
| `exp-20261206-p10-fuse-qkv.json` | qkv 融合验证 | 输出逐字一致；耗时**中性**；每层调用 8 → 6 |
| `exp-20261206-bottleneck-response.json` | 瓶颈清单 16/17 逐条核对 | 见文档 `docs/roadmap-direct-npu.md` 附录 |
| `exp-20261207-cpu-npu-overlap.json` | P11：CPU 准备/NPU 计算重叠（E1 线程 + E2 合并通知） | **负收益已回退**：TTFT 585→670 ms；NPU 负载 0–3%，瓶颈在 CPU 标量 attention/SiLU |

## 量化工具体系（research/rkllm-codec）

| 文件 | 主题 | 关键数字 |
|---|---|---|
| `exp-20261206-own-quant.json` | 自研 int4 + 逐字节复现厂商产物 | rel-L2 11.4%，cos 0.9934；SHA 与厂商一致 |
| `exp-20261206-own-quant-ppl_g128.json` | PPL 基准 | FP32 22.11 → 29.21（+32.2%） |
| `exp-20261206-quant-methods.json` | 7 种 weight-only INT4 方法（控制变量） | mse 29.21 最优；lloyd 上界 28.83；pct99 崩溃；部署成本三者相同 |

## 早期基线（rkllm 路线，保留作对照）

`qwen05b_{fp16,w8a8,w4a16}_p{1_short,2_part,3_long}.json`：三档模型在三种 prompt 长度上的
TTFT / prefill / decode / RSS / HWM。对照值：w4a16 decode 15.2 tok/s、RSS 741 MiB、TTFT 193 ms。
`exp-20261206-qwen05b_conversion.json`、`exp-20261206-smoke_latency.json`：转换与冒烟记录。
