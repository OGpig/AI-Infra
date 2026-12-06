import json
import textwrap
from pathlib import Path

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(s).strip("\n").splitlines(True)}

def py(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": textwrap.dedent(s).strip("\n").splitlines(True)}

cells = [
md("""
# Qwen2.5-0.5B：从 Hugging Face 到量化推理输出

这个 notebook 用一条具体输入“你好”，按当前 C++ 目录的逻辑复刻：

~~~text
safetensors BF16
  -> 逐行 W4 量化和 32x32 NPU native 打包
  -> INT8 激活 x INT4 权重 -> INT32 累加
  -> scale、bias、RMSNorm、RoPE、Attention、SwiGLU
  -> KV Cache
  -> 词表 Head
  -> greedy 选择下一个 token
~~~

打开即可阅读已保存的实测输出。要重新执行，请选择能读取本地 HF 模型的 Python 内核，在本项目 Linux VM 中为 RKLLM-Toolkit 环境（NumPy、Transformers 4.45）。也可以设置环境变量 QWEN_MODEL_DIR 后在其他机器 Run All。转换结果为内存中的模型包，不生成 .rkllm，不会改原模型。

主线选择 C++ 支持的逐 token prefill（M=1）、INT8 KV 和 W8 Head，便于跟踪同一位置。NumPy 模拟 rknn_matmul_run() 的数学运算，不测板端性能，不保证跨浮点实现逐值相同。另有一格演示当前源码的 M=64 补齐和融合 QKV，区分数学计算与设备调度。
"""),
py("""
from dataclasses import dataclass
from pathlib import Path
import json, math, os, struct, time
import numpy as np
from transformers import AutoTokenizer

CANDIDATES = [
    Path("/home/tronlong/Desktop/AI Infra/models/Qwen2.5-0.5B-Instruct"),
    Path(r"F:/ToolsForFuture/AI Infra/models/Qwen2.5-0.5B-Instruct"),
]
if "QWEN_MODEL_DIR" in os.environ:
    CANDIDATES.insert(0, Path(os.environ["QWEN_MODEL_DIR"]))
MODEL_DIR = next((p for p in CANDIDATES if (p / "model.safetensors").exists()), None)
if MODEL_DIR is None:
    raise FileNotFoundError("请把 MODEL_DIR 改为模型目录")

PROMPT = "你好"
CLIP = 1.0
KV_MODE = "int8"       # 改为 fp32 可观察 KV 量化误差
HEAD_BITS = 8          # 0=BF16 CPU，4=W4A8，8=W8A8
MAX_NEW_TOKENS = 2     # 第一个输出来自 prefill；第二个输出需要一次 decode

config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
L, D, I = config["num_hidden_layers"], config["hidden_size"], config["intermediate_size"]
H, HKV, V = config["num_attention_heads"], config["num_key_value_heads"], config["vocab_size"]
DH = D // H
assert (L, D, I, H, HKV, DH, V) == (24, 896, 4864, 14, 2, 64, 151936)
print("model:", MODEL_DIR)
print({"layers": L, "hidden": D, "intermediate": I, "q_heads": H,
       "kv_heads": HKV, "head_dim": DH, "vocab": V})
"""),
md("""
## 1. 读取 safetensors：BF16 位模式转成 FP32

SafeTensors 数据由 8 字节 header 长度、JSON header 和二进制数据区组成。offset 是相对于数据区起点的偏移。当前 checkpoint 的张量是 BF16；下面的转换只把 BF16 放到 FP32 的高 16 位。
"""),
py("""
class SafeTensorsReader:
    def __init__(self, path):
        self.path = Path(path)
        self.fp = self.path.open("rb")
        self.header_len = struct.unpack("<Q", self.fp.read(8))[0]
        self.header = json.loads(self.fp.read(self.header_len))
        self.data_base = 8 + self.header_len

    def read_bits(self, name):
        meta = self.header[name]
        assert meta["dtype"] == "BF16", (name, meta["dtype"])
        start, end = meta["data_offsets"]
        self.fp.seek(self.data_base + start)
        raw = self.fp.read(end - start)
        return np.frombuffer(raw, dtype="<u2").copy().reshape(tuple(meta["shape"]))

    def read_f32(self, name):
        return bf16_to_f32(self.read_bits(name))

    def close(self):
        self.fp.close()

def bf16_to_f32(bits):
    wide = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16
    return wide.view(np.float32)

reader = SafeTensorsReader(MODEL_DIR / "model.safetensors")
sample_bits = reader.read_bits("model.layers.0.self_attn.k_proj.weight")
sample_f32 = bf16_to_f32(sample_bits)
print("k_proj BF16 bits:", sample_bits.shape, sample_bits.dtype)
print("k_proj FP32 view:", sample_f32.shape, sample_f32.dtype)
print("first row:", sample_f32[0, :8])
print("tensor count:", sum(k != "__metadata__" for k in reader.header))
print("BF16 位模式 -> FP32:", hex(int(sample_bits[0,0])), "->", float(sample_f32[0,0]))
"""),
md("""
## 2. 权重量化和 NPU native 分块

HF 线性层保存为 W[N,K]。当前量化是每个输出行一个 scale：

~~~text
scale[i] = max(abs(W[i,:])) * clip / 7
q[i,j]    = clamp(round(W[i,j] / scale[i]), -7, 7)
~~~

NPU 计算的逻辑形状是 A[M,K] x B[K,N]。转换器不创建完整转置矩阵，而是把逻辑 W[N,K] 按 32x32 子块排列；每两个 INT4 放入一个字节。下面的 unpack 是 NPU 读取 packed bytes 后的可读模拟。
"""),
py("""
MAX_ROWS, MAX_COLS = 8192, 4096

def quantize_w4(weight, clip=1.0):
    weight = np.asarray(weight, dtype=np.float32)
    scale = np.maximum(np.max(np.abs(weight), axis=1) * (clip / 7.0),
                       np.finfo(np.float32).tiny).astype(np.float32)
    q = np.clip(np.rint(weight / scale[:, None]), -7, 7).astype(np.int8)
    return q, scale

def pack_w4_tile(q):
    n, k = q.shape
    assert n % 32 == 0 and k % 32 == 0
    blocks = q.reshape(n // 32, 32, k // 32, 32).transpose(0, 2, 1, 3)
    low = blocks[..., 0::2].astype(np.uint8) & 15
    high = blocks[..., 1::2].astype(np.uint8) & 15
    return (low | (high << 4)).reshape(-1)

def unpack_w4_tile(packed, n, k):
    packed = np.asarray(packed, dtype=np.uint8).reshape(n // 32, k // 32, 32, 16)
    lanes = np.stack((packed & 15, packed >> 4), axis=-1)
    lanes = lanes.reshape(n // 32, k // 32, 32, 32)
    logical = lanes.transpose(0, 2, 1, 3).reshape(n, k).astype(np.int8)
    logical[logical >= 8] -= 16
    return logical

def tile_bounds(n, k):
    for row in range(0, n, MAX_ROWS):
        for col in range(0, k, MAX_COLS):
            yield row, col, min(MAX_ROWS, n-row), min(MAX_COLS, k-col)

q, scale = quantize_w4(sample_f32, CLIP)
packed = pack_w4_tile(q)
np.testing.assert_array_equal(q, unpack_w4_tile(packed, *q.shape))
print("logical:", q.shape, "scale:", scale.shape, "packed bytes:", packed.nbytes)
print("scale head:", scale[:8])
print("packed head:", packed[:8])
print("roundtrip exact:", True)
print("首对权重 -> 有符号码 -> [高:低] 打包:", sample_f32[0,:2], q[0,:2], hex(int(packed[0])))

for name, shape in {"q_proj": (896,896), "k_proj": (128,896),
                    "gate_proj": (4864,896), "down_proj": (896,4864)}.items():
    print(name, shape, "tiles:", list(tile_bounds(*shape)))
"""),
md("""
以 down_proj 为例：

~~~text
W_down: [896,4864]

tile 0: W[0:896, 0:4096]     -> B[0:4096, 0:896]
tile 1: W[0:896, 4096:4864]  -> B[0:768,  0:896]
~~~

两个 tile 的 INT32 结果先相加，再乘同一行的 weight scale 和 activation scale。这也是当前 C++ 中 down_proj 的 K 方向分块逻辑。
"""),
py("""
PROJECTIONS = (
    ("self_attn.q_proj", D, D, True),
    ("self_attn.k_proj", HKV*DH, D, True),
    ("self_attn.v_proj", HKV*DH, D, True),
    ("self_attn.o_proj", D, D, False),
    ("mlp.gate_proj", I, D, False),
    ("mlp.up_proj", I, D, False),
    ("mlp.down_proj", D, I, False),
)

@dataclass
class TileWeights:
    row: int
    col: int
    codes: np.ndarray
    packed: np.ndarray

@dataclass
class LinearWeights:
    n: int
    k: int
    scale: np.ndarray
    bias: object
    tiles: list

    def forward(self, x):
        assert x.shape == (self.k,)
        peak = float(np.max(np.abs(x)))
        a_scale = 1.0 if peak == 0 else peak / 127.0
        qx = np.clip(np.rint(x / a_scale), -127, 127).astype(np.int8)
        acc = np.zeros(self.n, dtype=np.int32)
        for tile in self.tiles:
            acc[tile.row:tile.row+tile.codes.shape[0]] += (
                tile.codes @ qx[tile.col:tile.col+tile.codes.shape[1]].astype(np.int32)
            )
        y = acc.astype(np.float32) * a_scale * self.scale
        if self.bias is not None:
            y += self.bias
        return y

def convert_linear(reader, prefix, suffix, n, k, has_bias, clip):
    name = prefix + suffix + ".weight"
    weight = reader.read_f32(name)
    assert weight.shape == (n, k)
    q, scale = quantize_w4(weight, clip)
    tiles = []
    for row, col, tn, tk in tile_bounds(n, k):
        logical = q[row:row+tn, col:col+tk].copy()
        packed_tile = pack_w4_tile(logical)
        decoded = unpack_w4_tile(packed_tile, tn, tk)
        np.testing.assert_array_equal(logical, decoded)
        tiles.append(TileWeights(row, col, decoded, packed_tile))
    bias = reader.read_f32(prefix + suffix + ".bias") if has_bias else None
    return LinearWeights(n, k, scale, bias, tiles)
"""),
py("""
def convert_model(reader, clip):
    package = {
        "embed_bits": reader.read_bits("model.embed_tokens.weight"),
        "final_norm": reader.read_f32("model.norm.weight"),
        "layers": [],
        "clip": clip,
    }
    for layer_id in range(L):
        prefix = f"model.layers.{layer_id}."
        layer = {
            "input_norm": reader.read_f32(prefix + "input_layernorm.weight"),
            "post_norm": reader.read_f32(prefix + "post_attention_layernorm.weight"),
            "linear": {},
        }
        for suffix, n, k, has_bias in PROJECTIONS:
            layer["linear"][suffix] = convert_linear(
                reader, prefix, suffix, n, k, has_bias, clip
            )
        package["layers"].append(layer)
    return package

start = time.perf_counter()
package = convert_model(reader, CLIP)
print("conversion seconds:", round(time.perf_counter() - start, 2))
print("layers:", len(package["layers"]), "projections:", len(package["layers"])*7)
print("embedding:", package["embed_bits"].shape, package["embed_bits"].dtype)
example = package["layers"][0]["linear"]["self_attn.k_proj"]
print("k_proj:", example.n, example.k, "tiles:", len(example.tiles))
"""),
md("""
转换结果和 C++ 文件的对应关系：

| Notebook | C++ 包 |
|---|---|
| embed_bits | embedding.bf16 |
| LinearWeights.scale | *.scale |
| TileWeights.packed | *.w4 native tile |
| norm/bias | *.f32 |
| TileWeights.codes | Notebook 解包后的 NPU 逻辑 INT4 |

这里不占用额外模型文件的磁盘空间；为了教学会同时持有 packed bytes 和用于 CPU 点积的解包码，内存占用高于板端。
"""),
md("""
## 3. Tokenizer：文本到 token ID

这里使用 Hugging Face tokenizer 作为参考实现，展示当前 C++ tokenizer 需要复刻的同一条路径：聊天模板、special tokens、ByteLevel/BPE 和最终 ID。
"""),
py("""
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
raw_ids = tokenizer.encode(PROMPT, add_special_tokens=False)
chat_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": PROMPT}],
    tokenize=True, add_generation_prompt=True
)
chat_text = tokenizer.apply_chat_template(
    [{"role": "user", "content": PROMPT}],
    tokenize=False, add_generation_prompt=True
)
print("raw:", repr(PROMPT), "->", raw_ids)
print("chat template:", repr(chat_text))
print("chat token count:", len(chat_ids))
print("chat IDs:", chat_ids)
"""),
md("""
## 4. 一个线性层的完整数值路径

以 k_proj 为例：

~~~text
x       [896] float32
qx      [896] int8
W codes [128,896] int4
acc     [128] int32
output  [128] float32
~~~

真实板端是 A 写入 RKNN buffer、调用 NPU、读回 C；Notebook 用同样的整数点积公式替代这个硬件调用。
"""),
py("""
def describe(name, x, count=8):
    x = np.asarray(x)
    print(f"{name:18s} shape={str(x.shape):14s} dtype={str(x.dtype):8s} head={x.reshape(-1)[:count]}")

trace_pos = next((i for i, t in enumerate(chat_ids) if raw_ids and t == raw_ids[0]), len(chat_ids)-1)
embedding0 = bf16_to_f32(package["embed_bits"][chat_ids[trace_pos]])
k_linear = package["layers"][0]["linear"]["self_attn.k_proj"]
print("观察聊天模板内的位置:", trace_pos, "token:", tokenizer.decode([chat_ids[trace_pos]]))
describe("embedding", embedding0)
h0 = embedding0 / np.sqrt(np.mean(embedding0**2) + config["rms_norm_eps"]) * package["layers"][0]["input_norm"]
describe("RMSNorm", h0)
sa = np.float32(np.max(abs(h0)) / 127) or np.float32(1)
qa = np.rint(h0/sa).clip(-127,127).astype(np.int8)
wrow = k_linear.tiles[0].codes[0]
dot = wrow.astype(np.int32) @ qa.astype(np.int32)
describe("INT8 activation", qa)
print("输出行 0: INT32 点积, sA, sW, bias =", dot, sa, k_linear.scale[0], k_linear.bias[0])
k_out = k_linear.forward(h0)
np.testing.assert_allclose(k_out[0], np.float32(dot)*sa*k_linear.scale[0]+k_linear.bias[0], atol=1e-5)
describe("k_proj output", k_out)
print("tile count:", len(k_linear.tiles), "packed head:", k_linear.tiles[0].packed[:12])
"""),
md("""
## 5. 逐 token 复刻 Decoder::step()

每个 token 的流程：

1. embedding lookup，得到 [896]；
2. 每层 RMSNorm；
3. Q/K/V：Q=[896]，K/V=[128]；
4. RoPE；
5. 写入本层 KV cache；
6. GQA Attention；
7. o_proj 和 residual；
8. SwiGLU MLP 和 residual；
9. 最终 RMSNorm，返回 [896]。

KV INT8 模式按每个 token、每个 KV head 存一个 scale。
"""),
py("""
def rms_norm(x, weight, eps):
    return x / np.sqrt(np.mean(x*x, dtype=np.float32) + eps) * weight

def rotate_rope(x, cos, sin):
    y = x.reshape(-1, DH).copy()
    a, b = y[:, :DH//2].copy(), y[:, DH//2:].copy()
    y[:, :DH//2] = a*cos - b*sin
    y[:, DH//2:] = b*cos + a*sin
    return y.reshape(-1)

class QuantizedKV:
    def __init__(self, x, mode):
        self.mode = mode
        x = x.reshape(HKV, DH).astype(np.float32)
        if mode == "fp32":
            self.value, self.scales = x, None
        else:
            self.scales = np.maximum(np.max(np.abs(x), axis=1)/127.0,
                                     np.finfo(np.float32).tiny).astype(np.float32)
            self.value = np.clip(np.rint(x/self.scales[:,None]), -127, 127).astype(np.int8)

    def get(self, head):
        if self.mode == "fp32":
            return self.value[head]
        return self.value[head].astype(np.float32) * self.scales[head]

    @property
    def nbytes(self):
        return self.value.nbytes + (0 if self.scales is None else self.scales.nbytes)

def attention(q, cache, trace=False):
    q = q.reshape(H, DH)
    out = np.zeros((H, DH), dtype=np.float32)
    for q_head in range(H):
        kv_head = q_head // (H // HKV)
        keys = np.stack([item[0].get(kv_head) for item in cache])
        values = np.stack([item[1].get(kv_head) for item in cache])
        scores = keys @ q[q_head] / math.sqrt(DH)
        if trace and q_head == 0:
            describe("QK/sqrt(64)", scores)
        scores = np.exp(scores - np.max(scores))
        scores /= np.sum(scores)
        if trace and q_head == 0:
            describe("softmax", scores)
            print("head 0 读取 KV head 0，历史位置 0..", len(cache)-1,
                  "；最大权重位置 / 权重:", int(scores.argmax()), float(scores.max()))
            np.testing.assert_allclose(scores.sum(), 1., atol=1e-6)
        out[q_head] = scores @ values
    return out.reshape(D)

class NumpyHead:
    def __init__(self, embed_bits, bits):
        assert bits in (4, 8)
        table = bf16_to_f32(embed_bits)
        limit = 7 if bits == 4 else 127
        self.scales = np.maximum(np.max(np.abs(table), axis=1)/limit,
                                 np.finfo(np.float32).tiny).astype(np.float32)
        self.codes = np.clip(np.rint(table/self.scales[:,None]), -limit, limit).astype(np.int8)
        del table

    def forward(self, x):
        peak = float(np.max(np.abs(x)))
        a_scale = 1.0 if peak == 0 else peak / 127.0
        qx = np.clip(np.rint(x/a_scale), -127, 127).astype(np.int8).astype(np.int32)
        return (self.codes @ qx).astype(np.float32) * a_scale * self.scales

class NumpyDecoder:
    def __init__(self, package, kv_mode="int8", head_bits=8):
        self.package = package
        self.kv_mode = kv_mode
        self.cache = [[] for _ in range(L)]
        self.inv_freq = config["rope_theta"] ** (-np.arange(0,DH,2,dtype=np.float32)/DH)
        self.head = NumpyHead(package["embed_bits"], head_bits) if head_bits else None

    def step(self, token_id, trace=False):
        position = len(self.cache[0])
        x = bf16_to_f32(self.package["embed_bits"][token_id]).astype(np.float32)
        angle = position * self.inv_freq
        cos, sin = np.cos(angle), np.sin(angle)
        if trace:
            describe("embedding", x)
        for layer_id, layer in enumerate(self.package["layers"]):
            show = trace and layer_id == 0
            h = rms_norm(x, layer["input_norm"], config["rms_norm_eps"])
            q = layer["linear"]["self_attn.q_proj"].forward(h)
            k = layer["linear"]["self_attn.k_proj"].forward(h)
            v = layer["linear"]["self_attn.v_proj"].forward(h)
            if show:
                for name, arr in (("norm",h),("Q",q.reshape(H,DH)),("K",k.reshape(HKV,DH)),("V",v.reshape(HKV,DH))):
                    describe(name,arr)
            q, k = rotate_rope(q, cos, sin), rotate_rope(k, cos, sin)
            self.cache[layer_id].append((QuantizedKV(k, self.kv_mode),
                                         QuantizedKV(v, self.kv_mode)))
            if show:
                describe("Q after RoPE", q.reshape(H,DH))
                describe("K after RoPE", k.reshape(HKV,DH))
                cached = self.cache[layer_id][-1][0]
                describe("cached K", cached.value)
                if cached.scales is not None: describe("cached K scales", cached.scales)
            attended = attention(q, self.cache[layer_id], show)
            projected = layer["linear"]["self_attn.o_proj"].forward(attended)
            x = x + projected
            if show:
                for name,arr in (("attention",attended),("o_proj",projected),("residual 1",x)):
                    describe(name,arr)
            h = rms_norm(x, layer["post_norm"], config["rms_norm_eps"])
            gate = layer["linear"]["mlp.gate_proj"].forward(h)
            up = layer["linear"]["mlp.up_proj"].forward(h)
            swiglu = gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0))) * up
            down = layer["linear"]["mlp.down_proj"]
            y = down.forward(swiglu)
            x = x + y
            if show:
                for name,arr in (("post norm",h),("gate",gate),("up",up),("SiLU(gate)*up",swiglu),("down",y),("residual 2",x)):
                    describe(name,arr)
                sa = np.float32(np.max(abs(swiglu))/127) or np.float32(1)
                qa = np.rint(swiglu/sa).clip(-127,127).astype(np.int32)
                partials = [t.codes[0].astype(np.int32) @ qa[t.col:t.col+t.codes.shape[1]] for t in down.tiles]
                print("down_proj 输出行 0: 两个 K 块的 INT32 和 =", partials, "合计 =", sum(partials))
                np.testing.assert_allclose(y[0], np.float32(sum(partials))*sa*down.scale[0], atol=1e-5)
            if trace and layer_id in (0, L-1):
                print("layer", layer_id, "cache length:", len(self.cache[layer_id]))
        out = rms_norm(x, self.package["final_norm"], config["rms_norm_eps"])
        if trace:
            describe("final hidden", out)
        return out

    def cache_bytes(self):
        return sum(k.nbytes + v.nbytes for cache in self.cache for k, v in cache)
"""),
md("""
## 6. 同一组权重，换一种调度：批量 QKV

在第 0 层把三份权重沿输出行拼接：[896+128+128,896]。每个真实 token 仍单独求激活尺度。补齐到 64 行不意味着创建 64 个 token；无效行不进入 KV。下格比较同一位置的融合与分开执行结果。
"""),
py("""
m = min(64, len(chat_ids))
x = bf16_to_f32(package["embed_bits"][chat_ids[:m]])
norm = package["layers"][0]["input_norm"]
x = x / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + config["rms_norm_eps"]) * norm
srows = np.max(abs(x), axis=1, keepdims=True) / np.float32(127)
srows[srows == 0] = 1.
qa = np.zeros((64, D), dtype=np.int8)
qa[:m] = np.rint(x/srows).clip(-127,127).astype(np.int8)
linears = package["layers"][0]["linear"]
parts = [linears["self_attn."+p+"_proj"] for p in ("q","k","v")]
weights = np.concatenate([p.tiles[0].codes for p in parts])
ws, biases = np.concatenate([p.scale for p in parts]), np.concatenate([p.bias for p in parts])
acc = qa.astype(np.int32) @ weights.T.astype(np.int32)
fused = acc[:m].astype(np.float32) * srows * ws + biases
r = min(trace_pos, m-1)
split = np.concatenate([p.forward(x[r]) for p in parts])
np.testing.assert_allclose(fused[r], split, rtol=1e-6, atol=1e-5)
print("有效输入、补齐激活、融合权重、整数输出:", x.shape, qa.shape, weights.shape, acc.shape)
print("切回 Q/K/V:", [a.shape for a in np.split(fused, [D,D+HKV*DH], axis=1)])
print("该位置融合与单行最大绝对差:", float(np.max(abs(fused[r]-split))))
"""),
md("""
## 7. Prompt prefill、词表 logits 和 greedy 输出

主线用 M=1，记录“你好”所在位置穿过第 0 层的中间数据，实际执行全部 24 层。当前目录优化版的 batch 分支是 M=64、激活逐行 scale，不是早期版本的 M=32 共享 scale。

最后一个 prompt token 的 hidden state 是 [896]。Head 权重是 [151936,896]，因此 logits 是 [151936]。argmax 得到下一个 token ID，再把这个 ID 送回 Decoder::step()。
"""),
py("""
model = NumpyDecoder(package, KV_MODE, HEAD_BITS)
print("head:", "CPU BF16" if model.head is None else f"W{HEAD_BITS}A8 {model.head.codes.shape}")
print("prompt length:", len(chat_ids), "KV:", KV_MODE)

start = time.perf_counter()
hidden = None
for index, token_id in enumerate(chat_ids):
    hidden = model.step(int(token_id), trace=(index == trace_pos))
    if index in (0, len(chat_ids)-1):
        print("prompt index:", index, "token:", token_id, "cache bytes:", model.cache_bytes())

generated = []
for step in range(MAX_NEW_TOKENS):
    logits = model.head.forward(hidden) if model.head else (
        bf16_to_f32(package["embed_bits"]) @ hidden
    )
    next_id = int(np.argmax(logits))
    generated.append(next_id)
    best = np.argsort(logits)[-3:][::-1]
    print("分数最高的 3 项 (ID, token, logit):", [(int(j),tokenizer.decode([int(j)]),round(float(logits[j]),4)) for j in best])
    print("generation step:", step, "logits:", logits.shape,
          "next ID:", next_id, "piece:", repr(tokenizer.decode([next_id])))
    if next_id == config["eos_token_id"] or step+1 == MAX_NEW_TOKENS:
        break
    print("decode: 只输入新 ID", next_id, "；复用历史长度", len(model.cache[0]))
    hidden = model.step(next_id)

print("generated IDs:", generated)
print("generated text:", repr(tokenizer.decode(generated)))
print("elapsed seconds:", round(time.perf_counter()-start, 2))
print("final KV payload bytes:", model.cache_bytes())
"""),
md("""
## 8. 如何继续研究

可以直接修改以下位置：

- quantize_w4()：per-group scale、percentile clipping、AWQ/GPTQ 或混合精度；
- LinearWeights.forward()：激活 scale、SmoothQuant、W4A16；
- QuantizedKV：K FP16 + V INT8、per-channel scale、INT4 KV；
- NumpyHead：CPU BF16、W8A8、W4A8；
- attention()：online softmax、NEON/BLAS、整数 QK、连续 KV buffer。

每次只改一个变量，比较每层 hidden MSE、logits RMSE、top-k 一致率、生成 ID、KV bytes 和耗时。LinearWeights.forward() 是 CPU 对 NPU 的数学模拟；真实板端性能仍需 qwen-run 和 QWEN_PROFILE=1 验证。
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, cell in enumerate(cells):
    cell["id"] = f"qwen-stage-{i:02d}"
out = Path(__file__).with_name("qwen_w4a8_end_to_end_walkthrough.ipynb")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)

