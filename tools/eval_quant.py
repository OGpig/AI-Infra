#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/eval_quant.py —— 量化前后的语言模型困惑度（PPL）对比，纯 CPU

用途：给"我们自己的量化算法"一个客观指标，而不是只看生成文本像不像。
做法：加载 Qwen2.5-0.5B（float32, CPU），在 wikitext 的若干片段上算 next-token loss；
      再把指定张量替换为"量化-反量化"后的权重，重复计算，比较 PPL 变化。

用法（VM）:
    python tools/eval_quant.py --model models/Qwen2.5-0.5B-Instruct \
        --bits 4 --group 128 --seqlen 128 --samples 2
"""
import argparse
import json
import math
import sys
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rkllm_quant import quant_dequant


def wikitext_samples(tok, seqlen, n):
    p = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
         "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")
    import pyarrow.parquet as pq
    texts = pq.read_table(p).column("text").to_pylist()
    buf = "\n".join(texts[:200])
    ids = tok(buf, return_tensors="pt").input_ids[0]
    out = []
    for i in range(n):
        s = i * seqlen
        out.append(ids[s:s + seqlen].unsqueeze(0))
    return out


@torch.no_grad()
def ppl(model, batches):
    tot, ntok = 0.0, 0
    for x in batches:
        out = model(x, labels=x)
        tot += float(out.loss) * (x.shape[1] - 1)
        ntok += x.shape[1] - 1
    return math.exp(tot / ntok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--no-clip", action="store_true", help="不做 alpha 搜索，alpha=1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    batches = wikitext_samples(tok, args.seqlen, args.samples)

    base = ppl(model, batches)
    print(f"FP32 基线 PPL: {base:.4f}")

    # 逐层量化 q/k/v/o/gate/up/down（不含 embedding / lm_head / norm）
    stats = []
    for name, mod in model.named_modules():
        if not name.endswith(("q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj")):
            continue
        W = mod.weight.data.numpy()
        dq, st = quant_dequant(W, args.bits, args.group,
                               alphas=[1.0] if args.no_clip else None)
        mod.weight.data = torch.from_numpy(dq.astype(np.float32))
        st["name"] = name
        stats.append(st)

    q = ppl(model, batches)
    print(f"INT{args.bits}(g={args.group}) PPL: {q:.4f}   相对上升 {100*(q/base-1):.2f}%")
    agg = {
        "bits": args.bits, "group": args.group, "seqlen": args.seqlen,
        "samples": args.samples, "ppl_fp32": base, "ppl_quant": q,
        "ppl_delta_pct": 100 * (q / base - 1),
        "rel_l2_mean": float(np.mean([s["rel_l2"] for s in stats])),
        "cos_mean": float(np.mean([s["cos"] for s in stats])),
        "tensors": len(stats), "detail": stats,
    }
    print(json.dumps({k: agg[k] for k in ("ppl_fp32", "ppl_quant", "ppl_delta_pct",
                                          "rel_l2_mean", "cos_mean")},
                     ensure_ascii=False, indent=1))
    if args.out:
        json.dump(agg, open(args.out, "w"), ensure_ascii=False, indent=1)
        print("已写:", args.out)


if __name__ == "__main__":
    main()
