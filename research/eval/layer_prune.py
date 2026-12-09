#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""层剪枝可行性：24 层逐层删除，测 PPL 增量，再贪心选最优删除组合。

方法参照 ShortGPT 的评估思路，但用 PPL 直接代替 Block Influence 启发式
（BI 只是代理指标，最终判据必须是 PPL）。

输出：
  1) 每层单独删除的 ΔPPL（24 次前向）
  2) 按 ΔPPL 从小到大贪心累加，删 k 层（k=1,2,4,6）的 PPL
"""
import argparse
import math

import torch
import torch.nn as nn

WIKITEXT = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
            "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")


def load_text(tok, n):
    try:
        import pyarrow.parquet as pq
        rows = pq.read_table(WIKITEXT).column("text").to_pylist()
        buf = "\n\n".join(rows[:400])
    except Exception:
        buf = "Edge computing moves inference closer to the data. " * 2000
    ids = tok(buf, return_tensors="pt").input_ids[0]
    return ids[:n]


@torch.no_grad()
def ppl(model, ids, seqlen=256):
    tot, cnt = 0.0, 0
    for beg in range(0, ids.numel() - 1, seqlen):
        end = min(beg + seqlen, ids.numel())
        if end - beg < 8:
            break
        ch = ids[beg:end].unsqueeze(0)
        lg = model(ch).logits.float()
        lp = torch.log_softmax(lg[0, :-1], dim=-1)
        tgt = ch[0, 1:]
        tot += -lp.gather(1, tgt[:, None]).mean().item() * tgt.numel()
        cnt += tgt.numel()
    return math.exp(tot / max(1, cnt))


def drop_layers(model, keep_idx):
    """只保留 keep_idx 指定的层。关键：必须重置每层的 layer_idx，
    否则 KV cache 仍按原索引访问导致 IndexError（不是数值爆炸）。"""
    layers = model.model.layers
    model.model.layers = nn.ModuleList([layers[i] for i in keep_idx])
    model.config.num_hidden_layers = len(keep_idx)
    for new_idx, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_idx
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("--tokens", type=int, default=512)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.hf_dir, local_files_only=True)
    ids = load_text(tok, a.tokens)
    print(f"text {ids.numel()} token", flush=True)

    def fresh():
        return AutoModelForCausalLM.from_pretrained(
            a.hf_dir, local_files_only=True, torch_dtype=torch.float32).eval()

    m = fresh()
    L = len(m.model.layers)
    base = ppl(m, ids)
    print(f"\n基线 FP32  {L} 层  PPL = {base:.4f}\n", flush=True)
    del m

    print("=== 逐层删除（单层）===", flush=True)
    d = []
    for i in range(L):
        m = fresh()
        drop_layers(m, [j for j in range(L) if j != i])
        v = ppl(m, ids)
        d.append((v - base, i, v))
        print(f"  删 L{i:<2d}  PPL={v:9.4f}  Δ={v-base:+9.4f}  ({(v/base-1)*100:+6.1f}%)", flush=True)
        del m

    d.sort()
    print("\n=== 按 ΔPPL 升序（最不敏感的层在前）===", flush=True)
    print("  " + ", ".join(f"L{i}({dv:+.2f})" for dv, i, _ in d[:8]))

    print("\n=== 贪心删除组合 ===", flush=True)
    order = [i for _, i, _ in d]
    for k in (1, 2, 4, 6, 8):
        keep = [i for i in range(L) if i not in set(order[:k])]
        m = fresh()
        drop_layers(m, keep)
        v = ppl(m, ids)
        print(f"  删 {k:2d} 层（{L}→{len(keep):2d}）PPL={v:9.4f}  Δ={v-base:+9.4f}  ({(v/base-1)*100:+6.1f}%)", flush=True)
        del m
    return


if __name__ == "__main__":
    main()
