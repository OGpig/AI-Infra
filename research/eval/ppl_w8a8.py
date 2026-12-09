#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W8A8 量化质量评测（HF 侧仿真，不上板）。

模拟我们写进板端的量化：
  权重  W8 per-row   : s = max_j |W[i,j]| / 127，Wq = round(W/s)*s
  激活  A8 per-token : s = max_k |x[r,k]| / 127，xq = round(x/s)*s
                     （等价于板端的 per-token 预归一化 + 全局 scale）

对比三档，用 wikitext 的固定片段算 PPL：
  fp32 / w8a8_pertoken（我们）/ w8a8_perlayer（旧方案，整批共用 scale）

用法：python ppl_w8a8.py <hf_dir> [--tokens 512] [--samples 8]
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WIKITEXT = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
            "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")


def q_w8_row(w):
    """权重 per-row 对称量化（模拟离线包里的 INT8 + per-row scale）"""
    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(w / s).clamp(-127, 127) * s


def q_a8_token(x):
    """激活 per-token 对称量化（模拟 per-token 预归一化）"""
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(x / s).clamp(-127, 127) * s


def q_a8_layer(x):
    """激活 per-layer 对称量化（旧方案：整个张量一个 scale）"""
    s = x.abs().amax().clamp(min=1e-8) / 127.0
    return torch.round(x / s).clamp(-127, 127) * s


class QLinear(nn.Module):
    """替换 nn.Linear：权重预量化，激活按指定粒度量化"""

    def __init__(self, base: nn.Linear, act_mode: str):
        super().__init__()
        self.weight_q = q_w8_row(base.weight.data).contiguous()
        self.bias = base.bias
        self.act_mode = act_mode

    def forward(self, x):
        xq = q_a8_token(x) if self.act_mode == "token" else q_a8_layer(x)
        return F.linear(xq, self.weight_q, self.bias)


def replace_linears(model, act_mode):
    n = 0
    for _, module in model.named_modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, QLinear(child, act_mode))
                n += 1
    return n


def load_text(tok, total_tokens):
    try:
        import pyarrow.parquet as pq
        rows = pq.read_table(WIKITEXT).column("text").to_pylist()
        buf = "\n\n".join(rows[:400])
    except Exception:
        buf = "Edge computing moves inference closer to the data. " * 2000
    ids = tok(buf, return_tensors="pt").input_ids[0]
    if ids.numel() < total_tokens:
        raise RuntimeError(f"text too short: {ids.numel()} < {total_tokens}")
    return ids[:total_tokens]


@torch.no_grad()
def ppl_of(model, ids, seqlen):
    """按 seqlen 切窗，计算标准 causal LM 的平均 NLL → PPL"""
    total_nll, total_tok = 0.0, 0
    for beg in range(0, ids.numel() - 1, seqlen):
        end = min(beg + seqlen, ids.numel())
        if end - beg < 8:
            break
        chunk = ids[beg:end].unsqueeze(0)
        logits = model(chunk).logits.float()
        # 预测第 2..n 个 token
        logp = torch.log_softmax(logits[0, :-1], dim=-1)
        tgt = chunk[0, 1:]
        nll = -logp.gather(1, tgt[:, None]).mean().item()
        total_nll += nll * tgt.numel()
        total_tok += tgt.numel()
    return math.exp(total_nll / max(1, total_tok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--seqlen", type=int, default=512)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.hf_dir, local_files_only=True)
    ids = load_text(tok, a.tokens)
    print(f"text: {ids.numel()} tokens, window {a.seqlen}")

    results = {}
    for mode in ["fp32", "token", "layer"]:
        model = AutoModelForCausalLM.from_pretrained(
            a.hf_dir, local_files_only=True, torch_dtype=torch.float32
        ).eval()
        if mode != "fp32":
            n = replace_linears(model, mode)
            print(f"  [{mode}] replaced {n} linear layers", flush=True)
        v = ppl_of(model, ids, a.seqlen)
        results[mode] = v
        print(f"  {mode:6s} PPL = {v:8.4f}", flush=True)
        del model

    base = results["fp32"]
    print("\n=== summary ===")
    for k in ["fp32", "token", "layer"]:
        d = (results[k] / base - 1) * 100
        print(f"  {k:6s} PPL={results[k]:8.4f}  delta_vs_fp32={d:+6.2f}%")


if __name__ == "__main__":
    main()
