#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_quant.py —— 我们自己的权重量化实现（int4 / int8，分组 + MSE 裁剪搜索）

算法（对称、逐组仿射量化）：
    s_g = alpha_g * max|x_g| / (2^(b-1)-1)
    q   = clip(round(x / s_g), -2^(b-1)+1, 2^(b-1)-1)
    ẑ   = q * s_g
  其中 alpha_g 在 [0.5, 1.0] 上网格搜索，取使该组 MSE 最小的值
  （等价于"裁剪搜索"，比纯 absmax 更优，类似 AWQ/AdaRound 的简化版）。

产物：
  1) 一份 dequant 后的 FP16 模型（写进我们复刻的 .rkllm 布局，板端可直接跑）
  2) 一组统计（每张量 RMSE / 相对误差 / 余弦相似度 + 全模型汇总）

用法:
    python tools/rkllm_quant.py --template <fp16.rkllm> --hf <hf_dir> \
        --out <out.rkllm> --bits 4 --group 128 [--stats out.json]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rkllm_map import rk_to_hf, hf_read, hf_meta  # noqa: E402
from rkllm_probe import tile_bytes  # noqa: E402
import rkllm_write as W  # noqa: E402

ORDER = W.ORDER


def quant_dequant(x, bits=4, group=128, row_chunk=64, alphas=None):
    """分组对称量化 + MSE 裁剪搜索，返回 (dequant 权重, 统计)。"""
    N, K = x.shape
    qmax = (1 << (bits - 1)) - 1          # 4bit -> 7, 8bit -> 127
    qmin = -(1 << (bits - 1))             # 4bit -> -8
    assert K % group == 0, (K, group)
    x32 = x.astype(np.float32)
    out = np.empty_like(x32)
    se = 0.0
    for r0 in range(0, N, row_chunk):
        blk = x32[r0:r0 + row_chunk]
        g = blk.reshape(blk.shape[0], K // group, group)
        amax = np.abs(g).max(axis=2, keepdims=True)
        best_err = None
        best_q = None
        best_s = None
        for alpha in (alphas if alphas is not None else np.arange(0.5, 1.001, 0.05)):
            s = np.maximum(alpha * amax / qmax, 1e-8)
            q = np.clip(np.rint(g / s), qmin, qmax)
            err = ((g - q * s) ** 2).mean(axis=2, keepdims=True)
            if best_err is None:
                best_err, best_q, best_s = err, q, s
            else:
                m = err < best_err
                best_err = np.where(m, err, best_err)
                best_q = np.where(m, q, best_q)
                best_s = np.where(m, s, best_s)
        dq = (best_q * best_s).reshape(blk.shape)
        out[r0:r0 + row_chunk] = dq
        se += float(((blk - dq) ** 2).sum())
    rmse = math.sqrt(se / x32.size)
    denom = float(np.sqrt((x32 ** 2).sum())) or 1.0
    rel = math.sqrt(se) / denom
    cos = float((x32.ravel() @ out.ravel()) /
                ((np.linalg.norm(x32) * np.linalg.norm(out)) or 1.0))
    return out.astype(np.float16), {"rmse": rmse, "rel_l2": rel, "cos": cos,
                                    "absmax": float(np.abs(x32).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--stats", default=None)
    args = ap.parse_args()

    lay = W.layout_of(args.template)
    hp, hlen, hdr = hf_meta()
    hf = open(hp, "rb")

    stats = []
    tmp = args.out + ".part"
    with open(args.template, "rb") as t, open(tmp, "wb") as o:
        W.copy_range(t, o, 0, lay["data_base"])
        emb = hf_read(hf, hlen, hdr["model.embed_tokens.weight"])
        o.write(emb.astype("<f2").view("<u2").tobytes(order="C"))          # 词表保持 FP16
        W.copy_range(t, o, lay["data_base"] + lay["vocab_bytes"], lay["n1d"])
        W.copy_range(t, o, lay["prefix_off"], lay["prefix_bytes"])

        for layer in range(24):
            for op in ORDER:
                rk = f"blk.{layer}.{op}.weight"
                w = hf_read(hf, hlen, hdr[rk_to_hf(rk)])
                dq, st = quant_dequant(w, args.bits, args.group)
                st["name"] = rk
                stats.append(st)
                o.write(tile_bytes(dq.view("<u2")))
            print(f"  layer {layer} done", flush=True)

        o.write(tile_bytes(emb.astype("<f2").view("<u2")))
        W.copy_range(t, o, lay["size"] - lay["tail"], lay["tail"])
    hf.close()
    os.replace(tmp, args.out)

    agg = {
        "bits": args.bits, "group": args.group,
        "tensors": len(stats),
        "rmse_mean": float(np.mean([s["rmse"] for s in stats])),
        "rel_l2_mean": float(np.mean([s["rel_l2"] for s in stats])),
        "rel_l2_max": float(np.max([s["rel_l2"] for s in stats])),
        "cos_mean": float(np.mean([s["cos"] for s in stats])),
        "cos_min": float(np.min([s["cos"] for s in stats])),
        "file": args.out, "bytes": os.path.getsize(args.out),
        "detail": stats,
    }
    print(json.dumps({k: agg[k] for k in
                      ("bits", "group", "tensors", "rmse_mean", "rel_l2_mean",
                       "rel_l2_max", "cos_mean", "cos_min", "bytes")},
                     ensure_ascii=False, indent=1))
    if args.stats:
        json.dump(agg, open(args.stats, "w"), ensure_ascii=False, indent=1)
        print("统计已写:", args.stats)


if __name__ == "__main__":
    main()
