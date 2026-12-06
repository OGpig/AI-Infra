# 直接驱动 NPU：rknn_matmul API（而不是 rkllm 的编译图）

## 1. 三层可得性

| 层 | 形态 | 能否改 | 说明 |
|---|---|---|---|
| 内核驱动 | **内建**（`CONFIG_ROCKCHIP_RKNPU=y`，`/sys/kernel/debug/rknpu/version` = v0.9.8） | 源码可得（Rockchip 内核树），但改它没收益 | 只是 ioctl + 命令队列；没有 .ko 可替换 |
| 用户态运行时 | `/usr/lib/librknnrt.so`、`librkllmrt.so`（闭源） | ❌ 不能改 | 但 **API 完整公开**：`rknn_api.h` / `rknn_matmul_api.h` |
| 编译器/工具链 | rknn-toolkit2 / rkllm-toolkit（闭源） | ❌ | 生成静态图，我们绕开它 |

结论：**不需要驱动源码**，只要用 `librknnrt` 的 matmul API，就能自己定义"权重格式 + 激活位宽 + 调度"。

## 2. 已在本仓库落地的验证

- 头文件：`third_party/rknn/include/{rknn_matmul_api.h, rknn_api.h}`（取自 airockchip/rknn-toolkit2）
- 运行库：`third_party/rknn/lib/aarch64/librknnrt.so`（从板端取回，不入库）
- 冒烟程序：`src/cpp/rknn_matmul_smoke.cpp`，交叉编译后链接成功，**在板上实跑**：

```
E RKNN: rknn_matmul_create_dynamic_shape: pointer is nullptr, please check parameters.
create ret=-5
```

`-5` 是因为故意没传 `io_attr`（非法参数），说明符号真实可用、参数校验生效。

## 3. 关键：API 支持的 dtype 组合（决定能不能自定义 W4A8）

`rknn_matmul_type` 枚举（`rknn_matmul_api.h:45`）：

| 值 | 类型 | 含义 |
|---:|---|---|
| 1 | F16 × F16 → F32 | 全 FP16 |
| 2 | INT8 × INT8 → INT32 | 全 INT8（W8A8） |
| 4 | F16 × F16 → F16 | 全 FP16 |
| 5 / 6 | **F16 × INT8** → F32/F16 | 权重 8bit + 激活 FP16 |
| 7 / 8 | **F16 × INT4** → F32/F16 | 权重 4bit + 激活 FP16（= rkllm 的 W4A16） |
| 9 | INT8 × INT8 → F32 | W8A8 |
| 10 | INT4 × INT4 → INT16 | 全 4bit |
| 11 | **INT8 × INT4** → INT32 | **权重 4bit + 激活 8bit（= W4A8）** |

也就是说：**W4A8 在 NPU 层面是支持的**（枚举 11），只是 `rkllm-toolkit` 没把它暴露出来。
这正是"自己定义流程"能拿到的第一个、也是最实质的收益。

## 4. 硬约束（都写在头文件与运行时字符串里）

| 约束 | 值（RK3576） |
|---|---|
| K 对齐 | int8 / fp16 / int4 均需按 **32 B** 对齐 |
| N 对齐 | int8 32 B、fp16 16 B、**int4 64 B** |
| B 的 quant type | per-layer / per-channel / **per-group（枚举 4）** |
| A/C 的 quant type | **只能 per-layer** |
| per-group 的布局 | 只支持 `B_layout = NATIVE`、`AC_layout = NATIVE` |
| zero-point | 运行时只接受 **zp = 0**（对称） |

这解释了 rkllm 的两个设计：为什么按 128 分组、为什么 tile 是 16×32（对应上面的字节对齐）。

## 5. 若走这条路，需要自己补什么

| 模块 | 难度 | 备注 |
|---|---|---|
| GEMM 调度（M=1 的 GEMV） | 低 | `rknn_matmul_create/run` + io 内存管理 |
| 布局转换到 NATIVE | 中 | 我们已解出 tile 规则，可直接复用 |
| Attention / KV cache / RoPE / softmax | 中 | CPU 侧（NEON），rkllm 也是这么做的 |
| Sampling / tokenizer / 调度 | 低 | 现成算法 |
| 量化格式自定义 | 低 | 自己定包与 scale；W4A8 可用枚举 11 |

代价：等于写一个微型 llama.cpp 后端；性能上限约等于 rkllm（它走同一条路），
收益是**格式与激活位宽不再受工具链限制**。

## 6. 建议的落地顺序（最小验证优先）

1. 用 `rknn_matmul` 复现**单层 GEMM**：喂我们已经解出的 q_proj 权重字节（NATIVE 布局），
   输入一个已知向量，与 CPU 参考结果对拍；
2. 换成 W4A8（枚举 11）再对拍，确认 4bit 权重 + 8bit 激活的端到端误差；
3. 接管一层 attention（CPU 做 softmax/RoPE + NPU 做 QKᵀ / PV），与 rkllm 的输出对拍；
4. 全模型替换后再谈 tok/s——此时优化变量（位宽、分组、激活）才真正握在自己手里。
