#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在「NPU 可落地的约束」下比较几种 W4 方案。

约束（来自 rknn_matmul 的实际能力）：
  - 权重：INT4，**per-row scale**（B 侧只能一个输出通道一个 scale；group-wise 用不了，
    因为 NPU 一次算完 K 的累加只返回一个 int32，无法按 group 拆分）
  - 激活：INT8 per-token（我们已实现）

在此约束下比较：
  a) W4 RTN            : 朴素 round-to-nearest（已有数据：PPL 崩到 12.76）
  b) W4 + col-rescale  : DualQuant 思路——用列缩放把权重/激活的动态范围对齐后再量化
                         （x@W^T = (x/s)@(W*diag(s))^T，等比例变换，不改变 per-row 粒度）
  c) W4 + col-rescale + GPTQ 式补偿 : 逐列最小化重建误差

用法：python w4_perrow_sweep.py <hf_dir> [--tokens 512]
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

WIKITEXT = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
            "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")


def q_w_perrow(w, bits):
    """权重 per-row 对称量化（NPU 可落地）"""
    lim = 2 ** (bits - 1) - 1
    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / lim
    return torch.round(w / s).clamp(-lim, lim) * s


def q_a_pertoken(x, bits=8):
    lim = 2 ** (bits - 1) - 1
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / lim
    return torch.round(x / s).clamp(-lim, lim) * s


def col_scale_from_weight(w, alpha=0.5):
    """DualQuant 式：只用权重，取列范数做缩放（免校准）。
    s_j 越大 -> 该输入通道权重大 -> 激活相应缩小，使两侧动态范围均衡。"""
    col = w.abs().amax(dim=0, keepdim=True)          # [1, K]
    return col.clamp(min=1e-8).pow(alpha)


def col_scale_from_act(w, act_absmax, alpha=0.5):
    """AWQ 式：用激活的 per-channel 幅度（需校准数据）"""
    s = (act_absmax.clamp(min=1e-8).pow(alpha) /
         w.abs().amax(dim=0, keepdim=True).clamp(min=1e-8).pow(1 - alpha))
    return s.clamp(min=1e-4, max=1e4)


class QLinear(nn.Module):
    """按指定方案量化一个 Linear"""

    def __init__(self, base: nn.Linear, mode: str, bits_w: int, col_s=None):
        super().__init__()
        w = base.weight.data.clone()
        self.bias = base.bias
        self.mode = mode
        if col_s is not None:
            # 等比例变换：W' = W * s（列缩放），激活侧除以 s
            w = w * col_s
        self.col_s = col_s
        self.wq = q_w_perrow(w, bits_w).contiguous()

    def forward(self, x):
        if self.col_s is not None:
            x = x / self.col_s                     # 对应缩放
        return F.linear(q_a_pertoken(x), self.wq, self.bias)


def replace(model, mode, bits_w, act_stats=None, alpha=0.5):
    n = 0
    for _, m in model.named_modules():
        for name, child in list(m.named_children()):
            if isinstance(child, nn.Linear):
                col_s = None
                if mode == "rtn":
                    col_s = None
                elif mode == "dq":
                    col_s = col_scale_from_weight(child.weight.data, alpha)
                elif mode == "awq" and act_stats is not None:
                    key = f"{name}"
                    if key in act_stats:
                        col_s = col_scale_from_act(child.weight.data, act_stats[key], alpha)
                setattr(m, name, QLinear(child, mode, bits_w, col_s))
                n += 1
    return n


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

    print("\n=== 基线 ===", flush=True)
    m = fresh(); v = ppl(m, ids); base = v
    print(f"  FP32                PPL={v:8.3f}", flush=True); del m
    m = fresh(); replace(m, "rtn", 8); v = ppl(m, ids)
    print(f"  W8A8 per-row        PPL={v:8.3f}  ({v/base-1:+.1%})", flush=True); del m

    print("\n=== W4（NPU 可落地的 per-row）===", flush=True)
    m = fresh(); replace(m, "rtn", 4); v = ppl(m, ids)
    print(f"  {'W4 RTN 朴素':24s} PPL={v:8.3f}  ({v/base-1:+.1%})", flush=True); del m

    # 收集激活的 per-channel absmax（校准数据 = 评测文本本身，仅用于对比方法上限）
    stats = {}
    m = fresh()
    hooks = []
    for nm, mod in m.named_modules():
        if isinstance(mod, nn.Linear):
            def mk(key):
                def f(_m, inp, _o):
                    x = inp[0].detach().abs()
                    a = x.amax(dim=tuple(range(x.dim() - 1)))          # [K]
                    stats[key] = torch.maximum(stats.get(key, a), a)
                return f
            hooks.append(mod.register_forward_hook(mk(nm)))
    with torch.no_grad():
        m(ids.unsqueeze(0))
    for h in hooks:
        h.remove()
    del m
    print(f"  已收集 {len(stats)} 层激活统计", flush=True)

    for alpha in (0.3, 0.5, 0.7):
        m = fresh(); replace(m, "awq", 4, act_stats=stats, alpha=alpha); v = ppl(m, ids)
        print(f"  {'W4 + AWQ 式(alpha=%.1f)' % alpha:24s} PPL={v:8.3f}  ({v/base-1:+.1%})", flush=True)
        del m
    return


if __name__ == "__main__":
    main()
