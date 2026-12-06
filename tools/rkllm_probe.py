#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_probe.py —— 用"内容检索"定位权重载荷，验证重排/量化规则

思路：目录里的 rel 对 168 个权重是错误的（都等于其 bias 的 rel），
所以不靠偏移，而是**按观察到的重排公式从 HF 权重生成预期字节，再到文件里搜**。
搜到了、且整块字节相等，才算证明。

用法（VM，需 numpy）:
    python tools/rkllm_probe.py locate   <fp16.rkllm>     # 定位 q_proj 等，验证重排
    python tools/rkllm_probe.py layout   <x.rkllm>        # 打印区段划分
"""
import json
import math
import mmap
import os
import struct
import sys

HF_DIR = "/home/tronlong/Desktop/AI Infra/models/Qwen2.5-0.5B-Instruct"


# ---------------------------------------------------------------- HF 读取
def hf_tensor(name, dtype="float32"):
    """读 safetensors 里的单个张量（BF16 → numpy）。"""
    import numpy as np
    p = os.path.join(HF_DIR, "model.safetensors")
    with open(p, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
        info = hdr[name]
        base = 8 + hlen + info["data_offsets"][0]
        n = math.prod(info["shape"])
        f.seek(base)
        raw = f.read(n * 2)
    a = np.frombuffer(raw, dtype="<u2")
    # bf16 -> fp32: 左移 16 位
    f32 = (a.astype("<u4") << 16).view("<f4")
    return f32.reshape(info["shape"])


def to_f16_bits(f32):
    """fp32 → fp16 位模式（与 HF cast 到 FP16 一致，用 numpy 完成舍入）。"""
    import numpy as np
    return f32.astype("<f2").view("<u2")


# ---------------------------------------------------------------- 重排
def tile_bytes(u16, k_chunk=4096):
    """按观察到的布局重排：[N块, K块, 16行, 32列]，K 方向每 4096 列分段落。"""
    import numpy as np
    N, K = u16.shape
    out = bytearray()
    for k0 in range(0, K, k_chunk):
        part = u16[:, k0:k0 + k_chunk]
        kn = part.shape[1]
        blocks = part.reshape(N // 16, 16, kn // 32, 32)
        out += blocks.transpose(0, 2, 1, 3).tobytes()
    return bytes(out)


def find_all(mm, needle, limit=8):
    hits = []
    start = 0
    while len(hits) < limit:
        i = mm.find(needle, start)
        if i < 0:
            break
        hits.append(i)
        start = i + 1
    return hits


# ---------------------------------------------------------------- 子命令
def cmd_locate(path):
    import numpy as np

    mm = mmap.mmap(os.open(path, os.O_RDONLY), 0, access=mmap.ACCESS_READ)
    tests = [
        ("model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"),
        ("model.layers.0.self_attn.k_proj.weight", "blk.0.attn_k.weight"),
        ("model.layers.0.mlp.down_proj.weight", "blk.0.ffn_down.weight"),
    ]
    print(f"文件 {path}  ({len(mm):,} B)")
    for hf_name, rk_name in tests:
        w = hf_tensor(hf_name)
        payload = tile_bytes(to_f16_bits(w))
        # 用中段做针，避开可能重复的零区
        needle = payload[48000:48064]
        hits = find_all(mm, needle)
        print(f"\n{hf_name}")
        print(f"  预期载荷 {len(payload):,} B；针命中 {len(hits)} 处: {[hex(h) for h in hits]}")
        for h in hits[:3]:
            off = h - 48000
            same = mm[off:off + len(payload)] == payload
            print(f"  候选 @0x{off:x} ({off:,})  整块一致={same}")
    mm.close()


def cmd_layout(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rkllm_fmt import parse
    info = parse(path)
    recs = info["records"]
    f32 = [r for r in recs if r["type"] == 0]
    emb = [r for r in recs if r["name"] == "token_embd.weight"][0]
    one_d = sum(math.prod(r["dims"]) * 4 for r in f32)
    weight_start = emb["rel"] + math.prod(emb["dims"]) * 2 + one_d
    print(f"文件         {path}")
    print(f"  大小       {info['bytes']:,}")
    print(f"  数据基址   {info['data_base']:,}")
    print(f"  [emb]       0 .. {emb['rel'] + math.prod(emb['dims']) * 2:,}  "
          f"({math.prod(emb['dims']) * 2:,} B, {math.prod(emb['dims']):,} 元素)")
    print(f"  [1-D F32]   {emb['rel']:,} .. {emb['rel'] + one_d:,}  ({len(f32)} 个, {one_d:,} B)")
    print(f"  [权重区]    {weight_start:,} .. {info['bytes']:,}  "
          f"({info['bytes'] - weight_start:,} B)")
    out = [r for r in recs if r["name"] == "output.weight"][0]
    print(f"  输出头      rel={out['rel']:,} type={out['type']} dims={out['dims']}"
          f" → 与权重区起点{'一致' if out['rel'] == weight_start else '不一致'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "layout"
    path = sys.argv[2]
    {"locate": cmd_locate, "layout": cmd_layout}[cmd](path)
