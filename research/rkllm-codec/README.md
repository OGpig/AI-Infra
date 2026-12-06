# 从 RKLLM 文件还原 Q/K 的 INT4 编解码

研究对象：同一 Qwen2.5-0.5B-Instruct 检查点、RK3576、RKLLM-Toolkit 1.1.4 转出的 FP16、W8A8、W4A16。**这是与样本行为比对的独立 Python 实现，不是瑞芯微源码，也不能由 HF 单独导出能上板的完整模型。** 身份校验见文末。

- [独立读取器与权重编解码器](rkllm_codec.py)：主程序只依赖 Python、NumPy 和开源 flatbuffers，不导入 RKLLM。
- [每层实测及差异计数](w4-qk-results.json)、[合成测试](test_codec.py)、[与 SDK 元数据读取器交叉核验](check_sdk.py)、[实验命令](commands.md)。
- [后续实验：从 HF 写出完整文件，与 SDK 导出逐字节比较](WHOLEFILE.md)。区分来自另一检查点的预编译方案和自行生成的权重。

## 1. GitHub 检索结果

在本次 GitHub 检索范围内，没有找到可直接替代 RKLLM 1.1.4 量化器、或能从 HF 独立导出此 RK3576 文件的开源实现。实际看过的几类工程不要混为一谈：

| 源码入口 | 对这次分析的帮助与限制 |
|---|---|
| [datakurre/rkllm-toolkit-cli](https://github.com/datakurre/rkllm-toolkit-cli/blob/7027d36f3bed716a0144948fe811c1985479326b/src/rkllm_toolkit_cli/__init__.py) | 该 CLI 导入厂商 RKLLM 并调用 load_huggingface。可以参考入口，但这不是公开的量化实现。 |
| [ggml 的 GGUF 规范](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | 对照外层的计数、键值和张量目录。不能把 GGUF 相对偏移当成 RKLLM 的 NPU 矩阵位置。 |
| [Google FlatBuffers 的底层 Table](https://github.com/google/flatbuffers/blob/master/python/flatbuffers/table.py) | 本实现实际用到的工具。给定字段槽号，可直接走 vtable、对象向量和字符串，不必调用厂商量化器。 |
| [Netron 的 RKNN 读取器](https://github.com/lutzroeder/netron/blob/main/source/rknn.js) | 参考二进制模型容器如何分层解析。RKNN 不是 RKLLM，未将其格式定义套用到本项目。 |
| [mtx512/rk3588-npu 的 INT8 矩阵测试](https://github.com/mtx512/rk3588-npu/blob/472394787d3ff5ac62dc0f02095d672712301b9d/tests/matmul_int8.c) | 社区对 Rockchip NPU 原生权重排列的实践，有可读矩阵与硬件布局的对应代码。它针对 RK3588，不能用来证明 RK3576 的 INT4 顺序。 |
| [Rockchip 开源矩阵布局示例](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknpu2/examples/rknn_matmul_api_demo/src/matmul_utils.cpp) | 有普通布局转硬件布局及半字节处理。用来构造候选假设；以下顺序以实际模型字节核验，而不是引用示例宣布相同。 |

## 2. 在文件中定位真权重

外层目录之后出现 `RLLM` 内块。在三个样本中，此块的前 256 字节是头，偏移 16 处依次放三个小端 u64 段长度。第一个段是 FlatBuffer：段内前 4 字节给根表偏移，后 4 字节标识为 `RKRK`。枚举模型的张量表可读到例如 `blk.0.attn_q.weight_B` 的名字、原始维度、打包维度、类别、PlanOffset 和 PlanSize。不要把 A/C 的激活工作区当成落盘常量。

对这三个文件验证的定位式：

```text
main_pool = RLLM 块绝对偏移 + 256 + 三个段长度之和
category 4 的主权重 = main_pool + 该张量 PlanOffset
aux_pool = main_pool + 主权重池长度
category 5 的辅助表 = aux_pool + 该张量 PlanOffset
```

| 文件 | main_pool（十进制字节偏移） | 已用 SDK 独立核对的记录数 | 第一层 Q 矩阵字节数 |
|---|---:|---:|---:|
| FP16 | 285847776 | 169 | 1605632 |
| W8A8 | 289433312 | 169 | 802816 |
| W4A16 | 295164824 | 337（169 主权重 + 168 辅助表） | 401408 |

第一层 Q 都有 896×896 = 802816 个数。在 W4 文件里，主权重大小正好是每字节两个编码；该层还有一个名为 `weight_Bias` 的 **12544 字节**辅助表。它正好装下 896×(896/128) 个 FP16 值。对 Q/K，这些值在数值上与分组量化 scale 对应；不要因名字含 Bias 就把它当成 HF 的 Q/K 线性层偏置。W4 输出头不使用相同的 4-bit 主体布局。

## 3. 近似重建：HF → 有效权重 → INT4 → 字节

**关键前提：使用了导出物中可读的一维 norm 向量。** 对每层的 Q 和 K，用逐输入通道比值校正 HF 权重。数学上，若输入通道在前一层乘以正数 s，线性层相应列除以 s，乘积不变。本实验对照的是这种等价变换的结果，没有还原校准时如何选择 s。

```python
factor = hf_input_layernorm / exported_attn_norm     # 每个输入通道一个值
effective = hf_projection * factor[None, :]
groups = effective.reshape(N, K // 128, 128)
scale32 = max(abs(groups), axis=-1) / 7              # 伪代码，逐组
q = clip(round_to_nearest_even(groups / scale32[..., None]), -7, 7)
```

编码时用 FP32 scale，辅助表落盘时才转为小端 FP16。第一层 Q 如果反过来用已经截到 FP16 的 scale 重算，会出现 171 个整数不一致；用未截断的 scale 则为 0。全零组的防除零处理是参考实现的约定，没有从样本推断厂商对所有边界输入的行为。

以逻辑坐标 `[N,K]` 表示权重。物理顺序是 **K 的 128 列组 → N 的 16 行块 → 组内 32 列块 → 块内行 → 块内列**。相邻两个有符号整数以 4 bit 补码存储，第一个放低半字节，第二个放高半字节；第 0 层 Q 前两字节是 `f0 22`，解出 `[0,-1,2,2]`。scale 顺序是 `[K 组, N 行]`。反向恢复的是已经重缩放、已经损失精度的有效矩阵，不是原始 HF 浮点权重。

## 4. 证据与尚未还原的部分

- 24 层 × Q、K = 48 个矩阵：**22,020,096 个整数编码中差 3 个；172,032 个 FP16 scale 的位模式中差 3 个**。第 0 层 Q 和 K 全部一致。按层误差见 JSON，包括 5 个未完全匹配的矩阵；未掩盖或手工修补这些差异。舍入和因子重建误差是可能解释，并未确诊。
- 反量化与等价浮点权重比较，各矩阵的相对 L2 误差约 **0.126–0.219**；按位复现量化编码不等于无损，不等于模型输出精度也有这个百分比误差。
- 两个不同性质的验证：独立读取器在三个文件上与已安装的官方 schema 访问器比对名称、类型、形状、大小和位置；编码/比例因子的正确性另由实际落盘字节检验。测试没有运行开发板推理。
- 未还原：校准数据如何产生缩放因子、所有算子的完整图编译、激活量化、V/MLP/输出头的等价变换、其他架构或 Toolkit 版本。当前工具仅针对受信任的这组离线研究样本。

## 5. 复现（VM）

在本目录内，用带 NumPy、flatbuffers 的 Python；独立读取与重编码不依赖 RKLLM，最后一条 SDK 交叉校验才需要 RKLLM 1.1.4 的 Python 环境。模型不入库。

```bash
p='/home/tronlong/Desktop/AI Infra'
py=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python
export OPENBLAS_NUM_THREADS=1
"$py" -B -m unittest -v test_codec
"$py" -B rkllm_codec.py "$p/build/rkllm/qwen2.5-0.5b_w4a16.rkllm" --hf "$p/models/Qwen2.5-0.5B-Instruct/model.safetensors"
"$py" -B rkllm_codec.py "$p/build/rkllm/qwen2.5-0.5b_w4a16.rkllm" --directory
"$py" -B check_sdk.py "$p"/build/rkllm/qwen2.5-0.5b_*.rkllm
```

样本 SHA-256（先前读取同组样本时已记录）：

```text
fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  model.safetensors
4df93987a77d6e70aa2e0a895a986728f6c9b5fc4d8fbcea9d8cc9d67f2c1313  qwen2.5-0.5b_fp16.rkllm
b6512fd9c68d905d5a16df04309856c8ad6057dc1b5da3d4540c94fb0e75338d  qwen2.5-0.5b_w4a16.rkllm
8a6bcf7ee2465a14aeddab00cbd2da40be14bf6cba9032a95af3e4884d383ba2  qwen2.5-0.5b_w8a8.rkllm
```
