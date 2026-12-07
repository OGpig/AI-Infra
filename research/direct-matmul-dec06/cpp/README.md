# C++17: Qwen2.5-0.5B 从 HF 到 RK3576

这一版的转换、分词、推理、KV 缓存和板端数值检查都不启动 Python，也不读取 .rkllm。保留父目录的 Python/HF 程序作外部参考。针对已验证的 BF16 单文件 Qwen2.5-0.5B-Instruct、单轮文本、贪心生成、batch=1，不是通用 HF 执行器。

## 推荐阅读顺序

| 想弄明白什么 | 从哪里读 |
|---|---|
| 输入“你好”后到底执行什么？ | [main.cpp](main.cpp) 的 `run`：encode → 对每个输入调用 step → 对最后状态算 logits → 选最大值 → 把这个 ID 送入下一步。 |
| 第一个 token 在模型里怎么走？ | [decoder.cpp](decoder.cpp) 的 `Decoder::step`：查共享 embedding 表，逐层 RMSNorm、Q/K/V、RoPE、带历史缓存的分组查询注意力、输出投影、残差、SwiGLU、残差。 |
| HF 的浮点权重怎么变成 NPU 要的字节？ | [export.cpp](export.cpp) 的 `SafeTensors::read`、`export_linear`：从张量名定位数据，逐输出行求 scale、截断、取整、拆块，将每两枚 4 位有符号码合成一字节。示例 `model.layers.0.self_attn.k_proj.weight` 是 128 行 × 896 列。 |
| 如何改激活量化？NPU 何时运行？ | [matmul.cpp](matmul.cpp) 的 `Linear::forward` 把一条激活按 token 量化为 INT8；`Backend::multiply` 把输入与权重同步到设备并调用 `rknn_matmul_run`。INT32 分块结果求和后再乘激活与权重的尺度、加偏置。 |
| 如何改 KV 精度？ | [decoder.cpp](decoder.cpp) 的 `CachedTensor`：分别缓存每层每个位置的 K/V；FP32 保留原值，INT8 按 KV 头存码和 scale。attention 读取时还原。换模式无需重新导出。 |
| 分词是否还依赖 Python？ | [tokenizer.cpp](tokenizer.cpp)：读 tokenizer.json，匹配 added tokens，NFC 归一化、正则分片、字节映射、BPE 合并、ID 解码。GLib 提供 Unicode/正则。模板仅实现该 checkpoint 的单轮分支，模板指纹不匹配直接报错。 |
| 怎样排查板端布局？ | `qwen-run check` 对照 HF 逻辑行序导出的整数参考；[fp16_check.cpp](fp16_check.cpp) 用 one-hot 直接选取未量化 k_proj 的列；`qwen-board-cpu` 在同板执行相同整模型，但用 C++ 整数循环代替 NPU。 |

## 复跑与构建

从 Windows 调用已部署的板端程序：

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-run generate pkg --prompt 你好 --kv fp32 --steps 6'
```

换为 `--kv int8` 即替换缓存。换 `pkg75` 即替换权重量化阈值。支持 `--raw`、`--ids 108386`、`--out NAME.json`；`--dump NAME` 可按步导出完整词表 logits 为 NPY。模型包装在独立目录，只支持小端机器。manifest 最后写入；不覆盖已有包。包格式与父目录 Python 的容器不同，不能混用。

VM 目录为 `/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp`。需要 C++17 g++、aarch64-linux-gnu-g++、nlohmann-json、GLib 开发头、对应的板端 GLib/RKNN 动态库和 RKNN 头。测试 VM 无需 sudo；依赖实际下载、解包和传输命令见 [commands.md](commands.md)。已准备好的 VM 在上述目录执行：

```bash
make -j2 all qwen-board-cpu
./qwen-export ../../../models/Qwen2.5-0.5B-Instruct new-package 1.0
./qwen-cpu check new-package
```

上板需要 `qwen-run` 和整个包，系统自带 librknnrt、GLib 与 C++ 运行库。Windows 工作树的 build-local/ 留有编译产物（不入 Git）。embedding 与词表头共用原 BF16 表，归一化和偏置以 FP32 保存。NPU 只执行七种线性投影，attention、KV、词表输出等在 CPU 上执行。没有把所有算子迁到 NPU。

## 验证

| 检查 | 结果 |
|---|---|
| C++ 导出 vs Python 导出，clip=1 和 0.75 | 每套 168 个权重尺度数组和 288 个打包块逐字节相同，覆盖 357,826,560 个 INT4 码。不是整个文件夹逐字节相同。 |
| RK3576 真实权重 | 两种包各 304,128 个 INT32 输出与导出端独立行点积精确相同；未量化 k_proj 的 FP16 one-hot 另有 1,152/1,152 个输出正确。 |
| C++ 分词 vs HF | 16 种文本分别以 raw/chat 两种方式测试，32 例 ID 和解码均一致。含中英文、组合音标、表情、多语言、特殊 token 和空串。 |
| C++ 板端 CPU vs NPU | 默认包 + FP32 KV，“你好”聊天模板，6 步 × 151,936 个 logits 的 NPY 全文件逐字节一致。 |
| C++ vs 原 Python 贪心输出 | 同一提示上，默认包 + FP32 KV 前 5 个 ID 相同、第 6 个不同；clip=0.75 + FP32 KV 六个相同；默认包 + INT8 KV 前 2 个相同、第 3 个不同。生成分叉后不再是同前缀比较。未逐层定位 Python 浮点差异，不承诺跨实现逐值等价。 |
| KV 有效负载 | 同样 35 个缓存位置，FP32 860,160 B，INT8 含尺度 228,480 B。 |

[板端原始 JSON](evidence/)；以上是短提示的功能验证，不是质量或性能基准。板端同一后端仍依赖 Rockchip 的运行库和驱动。

---

## 附录：本仓库后续改动（2026-12-06，主线优化）

原始实现来自分支 `experiment/qwen-direct-matmul-dec06`（提交 `7daaeb8`）。此后在本仓库 `main` 上做了
调度与性能优化，**数值等价性每次都跑 `qwen-run check`（304,128 个 int32）验证**。

### 新增命令行开关

| 开关 | 取值 | 作用 |
|---|---|---|
| `--head` | `cpu` / `w4` / `w8` | 词表头实现：CPU BF16 点积 / NPU INT4 / NPU INT8（默认 w8） |
| `--prefill` | `token` / `batch` | 逐 token 前向 / 批量前向（默认 batch；总输入 ≤32 用 M=32，否则 M=64） |
| `--kv` | `fp32` / `int8` | KV 缓存精度（速度不变，int8 省内存） |
| `QWEN_PROFILE=1` | 环境变量 | 打印分相位耗时（`[profile]` 与 `[prefill]`），不设则零开销 |

### 结构性改动

1. **权重常驻**：每个 tile 一个持久 context，加载时上传一次并释放 host 副本；`run` 只写 A、读 C。
2. **批量 prefill**：`Decoder::prefill(ids)` 按 `kBatch=64` 整块前向；attention 按行做因果掩码，
   KV 按块写入。**关键技巧**：A 侧只支持 per-layer 量化，但每行可各自归一化、CPU 侧按行乘回 scale
   —— 数学上等价 per-row 量化，因此 M 可以做到 64。
3. **词表头**：默认从包内预量化 tile（`head.<i>.w8` / `.scale`）加载；旧包没有这些文件时回退到运行时
   从 `embedding.bf16` 量化。`embedding.bf16` 改为 **mmap 只读映射**。
4. **qkv 融合**：`Fused` 类把 q/k/v 载荷按 nb 块序拼接，一次调用算完（N=1152）；实测耗时中性，
   但每层调用数 8 → 6。
5. **包格式**：新包 `pkg9`（571 MB = 权重 178 MB + 词表 272 MB + 预量化头 136 MB）。旧包仍可用，
   只是启动时会重新量化词表（多 ~1.3 s）。

### 度量与探针

- 分相位：`QWEN_PROFILE=1`；成本模型：单次调用 ≈ **70 µs + 权重字节 × 0.09 µs/KB（≈11 GB/s）**。
- 探针源码在 `probes/`（微基准、M 扫描、间隙/DVFS、动态 shape、FP16 激活），各自对应一条结论。
- 外部采样用仓库根目录的 `tools/bench_external.py`（TTFT/decode/RSS/HWM/NPU 频率与负载/温度）。
- 2026-12-07：[同输入 TTFT 对照、Linux 采样和回归验证](../../../docs/ttft-rk3576-dec07.md)。短输入交叠释放批处理资源，长输入按 query 行并行 attention；板端 `qwen-run` 需 `libgomp.so.1`。
