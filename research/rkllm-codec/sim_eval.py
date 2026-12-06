"""在 HF 侧仿真"我们写进 rkllm 的量化"，用 PPL 判断策略好坏（不用上板）。

为什么需要它：AWQ 会先把权重乘以通道系数 s、再把前一级 norm 除以 s，
两者是等价变换，所以**不能用"和原始权重的差"来衡量**，只能看端到端 PPL。

用法：
    python sim_eval.py --hf <hf_dir> --policy policy_awq.json --stats stats.npz \
        [--tokens 128 --samples 2]
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quantize import QuantCtx, quantize_w4  # noqa: E402

RKPART = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v",
          "o_proj": "attn_output", "gate_proj": "ffn_gate", "up_proj": "ffn_up",
          "down_proj": "ffn_down"}

NORM_GROUP = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn",
              "gate_proj": "ffn", "up_proj": "ffn"}
WIKITEXT = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
            "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")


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


def pick(policy, name):
    for r in policy["rules"]:
        if r["_re"].search(name):
            return r
    return {"strategy": policy.get("default", "baseline")}


def awq_smooth(ws, amax, alpha, eps=1e-6):
    a = np.maximum(amax.astype(np.float32), eps)
    w = np.maximum(np.max(np.abs(ws), axis=0).astype(np.float32), eps)
    s = (a ** alpha) / (w ** (1.0 - alpha))
    return s / np.mean(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--stats")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--samples", type=int, default=2)
    a = ap.parse_args()

    policy = json.loads(open(a.policy).read())
    for r in policy.get("rules", []):
        r["_re"] = re.compile(r["match"])
    stats = dict(np.load(a.stats)) if a.stats else {}

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(a.hf)
    model = AutoModelForCausalLM.from_pretrained(a.hf, torch_dtype=torch.float32)
    model.eval()
    batches = load_text(tok, a.tokens, a.samples)
    base = ppl(model, batches)
    print(f"FP32 基线 PPL = {base:.4f}")

    for layer_idx, layer in enumerate(model.model.layers):
        # 先算这一层两个平滑系数（口径与 convert_tunable 一致）
        smooth = {}
        for gname, parts in (("attn", ("q_proj", "k_proj", "v_proj")),
                             ("ffn", ("gate_proj", "up_proj"))):
            hit = [p for p in parts
                   if pick(policy, f"blk.{layer_idx}.{RKPART[p]}")["strategy"] == "awq"]
            if not hit:
                continue
            alpha = float(pick(policy, f"blk.{layer_idx}.{RKPART[hit[0]]}").get("alpha", 0.5))
            prefix = "self_attn" if hit[0] in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            amax = stats.get("absmax|model.layers.%d.%s.%s" % (layer_idx, prefix, hit[0]))
            if amax is None:
                raise SystemExit("缺少统计: layer %d %s" % (layer_idx, hit[0]))
            ws = np.concatenate([layer.self_attn.__getattr__(p).weight.data.numpy()
                                 if gname == "attn" else layer.mlp.__getattr__(p).weight.data.numpy()
                                 for p in parts], axis=0)
            smooth[gname] = awq_smooth(ws, amax, alpha)

        OWNER = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn",
                 "o_proj": "self_attn", "gate_proj": "mlp", "up_proj": "mlp",
                 "down_proj": "mlp"}
        for gname, parts in (("attn", ("q_proj", "k_proj", "v_proj")),
                             ("ffn", ("gate_proj", "up_proj")),
                             ("none", ("o_proj", "down_proj"))):
            for p in parts:
                mod = getattr(layer, OWNER[p]).__getattr__(p)
                W = mod.weight.data.numpy()
                rule = pick(policy, f"blk.{layer_idx}.{RKPART[p]}")
                ctx = QuantCtx(name=p, strategy=rule["strategy"],
                               alpha=float(rule.get("alpha", 0.5)),
                               grid=tuple(rule.get("grid", (0.5, 1.0, 0.05))),
                               pct=float(rule.get("pct", 99.9)),
                               smooth=smooth.get(gname) if gname != "none" else None,
                               # 若采集过分组 Hessian，就把它交给量化器（GPTQ 用）
                               hess_groups=(stats.get("hess|model.layers.%d.%s.%s"
                                                      % (layer_idx, OWNER[p], p))
                                            if stats else None))
                codes, sc = quantize_w4(W, ctx)
                dq = (codes.astype(np.float32).reshape(W.shape[0], -1, 128)
                      * sc[:, :, None]).reshape(W.shape)
                mod.weight.data = torch.from_numpy(dq)
            if gname in ("attn", "ffn") and gname in smooth:
                norm = layer.input_layernorm if gname == "attn" else layer.post_attention_layernorm
                norm.weight.data = torch.from_numpy(
                    norm.weight.data.numpy() / smooth[gname].astype(np.float32))

    q = ppl(model, batches)
    print(f"量化后 PPL = {q:.4f}   相对 FP32 {100*(q/base-1):+.2f}%")
    print(json.dumps({"ppl_fp32": base, "ppl_quant": q,
                      "delta_pct": 100 * (q / base - 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
