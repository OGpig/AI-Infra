# 探针（一次性实验程序，不参与主构建）

这些程序只用来**测某个具体假设**，各自对应一条结论。改动引擎前先用它们确认成本模型。

| 文件 | 回答什么问题 | 结论（实测） |
|---|---|---|
| `mm_bench.cpp` | 一次 `rknn_matmul` 调用花多久？ | **≈70 µs 固定 + 权重字节 × 0.09 µs/KB**（≈11 GB/s，即 DRAM 带宽）；`sync` 仅 4–35 µs |
| `mm_bench_m.cpp` | M 从 1 加到 32/64 能摊薄多少？ | 896×4864：M=1 272 µs → M=64 **17.1 µs/token（15.9×）** |
| `mm_bench_gap.cpp` | 调用间隙会不会导致 NPU 降频？ | 只有 **13–19%** 惩罚，不足以解释 2.5× 偏差（假设被证伪） |
| `mm_probe_dyn3.cpp` | 动态 shape 能否让 M=1 与 M=64 共享权重？ | **能**（三档 B.size 相同、切换 0.7 µs），但端到端 RSS 与耗时无收益 → 未采用 |
| `mm_probe_f16.cpp` | FP16 激活（type 7）可用吗？快吗？ | 可用，但比 int8 慢 6–17%，且实现后数值不对（未解决） |

构建（在 VM 上，需要 rknn 头与库）：

```bash
aarch64-linux-gnu-g++ -std=c++17 -O2 probes/mm_bench.cpp \
  -I../../../third_party/rknn/include -L../../../third_party/rknn/lib/aarch64 -lrknnrt -o mm_bench
```

已删除的两个探针：`mm_probe_dyn.cpp` / `mm_probe_dyn2.cpp`（前者参数不被库接受、后者在 run 之后切换
shape 会抛 `std::out_of_range`），其失败细节记在 `docs/roadmap-direct-npu.md` 的 16.3 备注里。
