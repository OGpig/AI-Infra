#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_write.py —— 用我们自己的代码"写出"一个可加载的 .rkllm（FP16 档）

做法：
  1) 头部、28 条元数据、291 条目录、121 个 1-D 张量、7.3 MB 前缀 —— 从模板文件原样搬运
     （这几块是需要工具链私有语义的区域，我们只保证不破坏它）；
  2) 词表副本 #1（行优先）、168 个线性权重（分块）、词表副本 #2（分块）—— **全部由本脚本从 HF 权重生成**；
  3) 尾注原样保留。

因此产物里 1.26 GB / 1.27 GB 的字节是我们自己算出来的。
可选 --perturb 对某个张量做缩放，用来证明"这确实是另一份文件、且仍能正常推理"。

用法:
    python tools/rkllm_write.py --template <orig.rkllm> --hf <hf_dir> --out <new.rkllm>
    python tools/rkllm_write.py ... --perturb blk.0.attn_k.weight=0.5
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rkllm_map import rk_to_hf, tile_bytes  # noqa: E402

ORDER = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
COPY = 8 << 20


# ------------------------------------------------------------------ HF 读取
def hf_open(hf_dir):
    import numpy as np
    p = os.path.join(hf_dir, "model.safetensors")
    f = open(p, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    hdr = json.loads(f.read(hlen))
    base = 8 + hlen
    return f, hdr, base


def hf_read(f, hdr, base, name, factor=1.0):
    import numpy as np
    info = hdr[name]
    n = math.prod(info["shape"])
    f.seek(base + info["data_offsets"][0])
    raw = f.read(n * 2)
    a = np.frombuffer(raw, dtype="<u2")
    w = (a.astype("<u4") << 16).view("<f4").reshape(info["shape"])
    if factor != 1.0:
        w = w * np.float32(factor)
    return w


# ------------------------------------------------------------------ 分段尺寸
def layout_of(template):
    """从模板推出各区段长度（不硬编码）：目录/词表/1-D/前缀/权重/词表#2/尾注。"""
    from rkllm_fmt import parse
    info = parse(template)
    emb = [r for r in info["records"] if r["name"] == "token_embd.weight"][0]
    n1d = sum(math.prod(r["dims"]) * 4 for r in info["records"] if r["type"] == 0)
    vocab_bytes = math.prod(emb["dims"]) * 2
    weights_bytes = sum(
        math.prod(r["dims"]) * 2 for r in info["records"]
        if r["type"] == 1 and len(r["dims"]) == 2
        and r["name"] not in ("output.weight", "token_embd.weight")
    )
    tail = 28
    size = info["bytes"]
    vocab2_off = size - tail - vocab_bytes
    weights_off = vocab2_off - weights_bytes
    prefix_off = info["data_base"] + vocab_bytes + n1d
    prefix_bytes = weights_off - prefix_off
    return dict(data_base=info["data_base"], vocab_bytes=vocab_bytes, n1d=n1d,
                prefix_off=prefix_off, prefix_bytes=prefix_bytes,
                weights_off=weights_off, weights_bytes=weights_bytes,
                vocab2_off=vocab2_off, tail=tail, size=size)


def copy_range(src, dst, off, n):
    src.seek(off)
    left = n
    while left:
        chunk = src.read(min(COPY, left))
        if not chunk:
            raise IOError("模板长度不足")
        dst.write(chunk)
        left -= len(chunk)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(COPY)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--hf", required=True, help="HF 模型目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--perturb", default=None, help="rk张量名=系数，例如 blk.0.attn_k.weight=0.5")
    args = ap.parse_args()

    lay = layout_of(args.template)
    print("区段:", {k: f"{v:,}" for k, v in lay.items() if k != "size"})

    pert_name, factor = (args.perturb.split("=") + ["1"])[:2] if args.perturb else (None, "1")
    factor = float(factor)

    hf, hdr, base = hf_open(args.hf)
    tmp = args.out + ".part"

    with open(args.template, "rb") as t, open(tmp, "wb") as o:
        # 1) 目录 + 元数据（data_base 之前）
        copy_range(t, o, 0, lay["data_base"])

        # 2) 词表 #1：行优先（HF 原样 cast FP16）
        emb = hf_read(hf, hdr, base, "model.embed_tokens.weight")
        o.write(emb.astype("<f2").view("<u2").tobytes(order="C"))

        # 3) 121 个 1-D 张量：原样搬运（其中 72 个被工具链改过，无法从 HF 重建）
        copy_range(t, o, lay["data_base"] + lay["vocab_bytes"], lay["n1d"])

        # 4) 前缀：原样搬运（语义未解）
        copy_range(t, o, lay["prefix_off"], lay["prefix_bytes"])

        # 5) 168 个权重：我们自己分块生成
        for layer in range(24):
            for op in ORDER:
                rk = f"blk.{layer}.{op}.weight"
                fac = factor if rk == pert_name else 1.0
                w = hf_read(hf, hdr, base, rk_to_hf(rk), fac)
                o.write(tile_bytes(w.astype("<f2").view("<u2")))

        # 6) 词表 #2：分块
        o.write(tile_bytes(emb.astype("<f2").view("<u2")))

        # 7) 尾注
        copy_range(t, o, lay["size"] - lay["tail"], lay["tail"])

    hf.close()
    os.replace(tmp, args.out)
    print(f"已写出 {args.out}  {os.path.getsize(args.out):,} B")
    print(f"模板 {os.path.basename(args.template)}: {sha256_of(args.template)}")
    print(f"新文件: {sha256_of(args.out)}")

    # 报告尺寸
    size = os.path.getsize(args.out)
    print("大小与模板一致:", size == lay["size"])
    if args.perturb:
        print(f"已扰动: {pert_name} × {factor}")


if __name__ == "__main__":
    main()
