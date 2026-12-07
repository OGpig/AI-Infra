#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 HF 参考模型上计算生成文本的条件 PPL（只对 response token 计 loss）。"""
import argparse
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("jsonl")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, local_files_only=True, torch_dtype=torch.float32
    ).eval()
    rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8")]
    groups = {}
    with torch.no_grad():
        for r in rows:
            prefix = tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False, add_generation_prompt=True,
            )
            p_ids = tok(prefix, return_tensors="pt").input_ids
            t_ids = tok(r["text"], return_tensors="pt", add_special_tokens=False).input_ids
            if t_ids.numel() == 0:
                continue
            ids = torch.cat([p_ids, t_ids], dim=1)
            logits = model(ids).logits
            start = p_ids.shape[1]
            logp = torch.log_softmax(logits[0, start - 1:-1].float(), dim=-1)
            tgt = ids[0, start:]
            nll = -logp.gather(1, tgt[:, None]).mean().item()
            groups.setdefault(r["pkg"], []).append((nll, len(r["text"])))
            print(f"{r['pkg']:10s} nll={nll:.4f} ppl={math.exp(nll):8.2f} {r['prompt'][:16]}")
    print("\n=== summary ===")
    for pkg, vals in groups.items():
        mean = sum(v[0] for v in vals) / len(vals)
        print(f"{pkg:10s} mean_nll={mean:.4f} ppl={math.exp(mean):8.2f} n={len(vals)}")


if __name__ == "__main__":
    main()
