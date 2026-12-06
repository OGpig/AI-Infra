"""非均匀（非线性）量化的离线上界：Lloyd-Max 码本。

为什么只能"离线"：RKLLM 的反量化恒为 w = q·s，组内等间隔。
非均匀码本没有等间隔结构，无法写进 type=112，因此这里只算**上界**——
回答"如果格式允许非线性，还能再换多少 PPL"。产物不能上板。

用法：
    python nl_bound.py --hf <hf_dir> [--tokens 128 --samples 2 --iters 8]
"""
import argparse
import math
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WIKITEXT = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
            "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")


def lloyd(xg, k=16, iters=8, chunk=4096):
    """逐组 k-means(k=16) 量化-反量化；xg: [G, 128]。"""
    g, L = xg.shape
    out = np.empty_like(xg)
    qgrid = np.linspace(0.03, 0.97, k)
    for s in range(0, g, chunk):
        b = xg[s:s + chunk]
        qs = np.quantile(b, qgrid, axis=1).T.astype(np.float32)      # [g,k]
        for _ in range(iters):
            d = np.abs(b[:, :, None] - qs[:, None, :])
            idx = d.argmin(axis=2)
            for j in range(k):
                m = (idx == j)
                cnt = m.sum(axis=1)
                tot = (b * m).sum(axis=1)
                qs[:, j] = np.where(cnt > 0, tot / np.maximum(cnt, 1), qs[:, j])
        d = np.abs(b[:, :, None] - qs[:, None, :])
        idx = d.argmin(axis=2)
        out[s:s + chunk] = np.take_along_axis(qs, idx, axis=1)
    return out


def load_text(tok, seqlen, n):
    try:
        import pyarrow.parquet as pq
        t = pq.read_table(WIKITEXT).column("text").to_pylist()
        buf = "\n".join(t[:200])
    except Exception:
        buf = "Edge computing moves inference closer to the data. " * 400
    ids = tok(buf, return_tensors="pt").input_ids[0]
    return [ids[i * seqlen:(i + 1) * seqlen].unsqueeze(0) for i in range(n)]


@torch.no_grad()
def ppl(model, batches):
    tot, n = 0.0, 0
    for x in batches:
        o = model(x, labels=x)
        tot += float(o.loss) * (x.shape[1] - 1)
        n += x.shape[1] - 1
    return math.exp(tot / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--iters", type=int, default=8)
    a = ap.parse_args()

    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(a.hf)
    model = AutoModelForCausalLM.from_pretrained(a.hf, torch_dtype=torch.float32)
    model.eval()
    batches = load_text(tok, a.tokens, a.samples)
    base = ppl(model, batches)
    print("FP32 基线 PPL = %.4f" % base, flush=True)

    lin = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn",
           "o_proj": "self_attn", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
    for li, layer in enumerate(model.model.layers):
        for p, owner in lin.items():
            mod = getattr(layer, owner).__getattr__(p)
            W = mod.weight.data.numpy()
            n, k = W.shape
            xg = W.reshape(n, k // 128, 128).transpose(1, 0, 2).reshape(-1, 128)
            mod.weight.data = torch.from_numpy(
                lloyd(xg, 16, a.iters).reshape(k // 128, n, 128).transpose(1, 0, 2).reshape(n, k))
        print("  layer %d done" % li, flush=True)

    q = ppl(model, batches)
    print("Lloyd-Max(16 级/组) PPL = %.4f   相对 FP32 %+.2f%%" % (q, 100 * (q / base - 1)))


if __name__ == "__main__":
    main()
