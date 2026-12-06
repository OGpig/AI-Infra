#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_rebuild.py —— 用我们自己的代码复现 .rkllm 的数据区（FP16 档已验证）

已证的 FP16 数据区布局（Qwen2.5-0.5B，文件 1,273,770,236 B，data_base 5,947,968）：

    [0]              token_embd 词表副本 #1    272,269,312 B   (行优先，供 CPU 查表)
    [272,269,312]    121 个 1-D 张量 (F32)       286,208 B
    [272,555,520]    前缀 / 地址表             7,344,288 B   ← 语义未解，按原样跳过
    [279,899,808]    168 个线性权重 (F16)      715,653,120 B  (tiled)
    [995,553,088]    词表副本 #2 (output 头)    272,269,312 B  (tiled)
    [1,267,822,400]  尾注 "rkllm-toolkit version: 1.1.4"  28 B

重排规则（168 个 2-D 权重与词表通用）：
    W[N,K] → FP16 → K 方向按 4096 列分段 → 每段按 [N块, K块, 16, 32] 重排

用法:
    python tools/rkllm_rebuild.py <fp16.rkllm> [--verify]
"""
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rkllm_map import rk_to_hf, hf_meta, hf_read, tile_bytes  # noqa: E402

ORDER = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
DATA_BASE = 5_947_968
PREFIX_BYTES = 7_344_288


def build_payload(hf, hlen, hdr):
    """按落位顺序生成 168 个权重 + 一份词表的字节流。"""
    out = []
    for layer in range(24):
        for op in ORDER:
            rk = f"blk.{layer}.{op}.weight"
            w = hf_read(hf, hlen, hdr[rk_to_hf(rk)])
            out.append(tile_bytes(w.astype("<f2").view("<u2")))
    emb = hf_read(hf, hlen, hdr["model.embed_tokens.weight"]).astype("<f2").view("<u2")
    out.append(tile_bytes(emb))
    return out


def verify(path):
    hp, hlen, hdr = hf_meta()
    hf = open(hp, "rb")
    chunks = build_payload(hf, hlen, hdr)
    hf.close()

    total = sum(len(c) for c in chunks)
    start = DATA_BASE + 272_269_312 + 286_208 + PREFIX_BYTES
    print(f"重建 {len(chunks)} 段 / {total:,} B")
    print(f"期望落在文件 [{start:,}, {start + total:,})")

    with open(path, "rb") as f:
        f.seek(start)
        pos = 0
        bad = []
        for i, c in enumerate(chunks):
            seg = f.read(len(c))
            if seg != c:
                bad.append(i)
            pos += len(c)
        print(f"不一致段: {len(bad)} {bad[:5]}")
        ok = not bad
        print("数据区逐字节一致:" , ok)

    # 词表副本 #1（offset 0）是**行优先**，副本 #2（末尾）是分块，两者内容相同、布局不同
    hp2, hlen2, hdr2 = hf_meta()
    hf2 = open(hp2, "rb")
    emb_row = hf_read(hf2, hlen2, hdr2["model.embed_tokens.weight"]).astype("<f2").view("<u2")
    hf2.close()
    with open(path, "rb") as f:
        f.seek(DATA_BASE)
        print("词表副本 #1 (offset 0, 行优先) 一致:",
              f.read(emb_row.nbytes) == emb_row.tobytes(order="C"))
        f.seek(0, 2)
        size = f.tell()
        f.seek(size - 28)
        print("文件尾注:", f.read(28))
    return ok


if __name__ == "__main__":
    p = sys.argv[1]
    if "--verify" in sys.argv:
        verify(p)
    else:
        print(__doc__)
