#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 NPU 可落地的约束（per-row scale）下实现 AWQ 与 GPTQ，与 RTN 对比。

约束回顾：
  - rknn_matmul 的 B 侧只能 per-row scale（每个输出通道一个）
  - group-wise 不可用（K 维累加不可拆）
  - 所以：GPTQ 用 group_size=-1（per-row）；AWQ 用 per-channel(输出通道) + 输入侧缩放 + clipping

校准与评测数据分开，避免过拟合：
  - 校准：wikitext 前段
  - 评测：wikitext 后段（不同片段）

用法：python awq_gptq_perrow.py <hf_dir> [--calib 64] [--eval 256]
"""
import argparse
import gc
import math

import torch
import torch.nn as nn

WIKITEXT = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
            "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")


def get_corpus():
    try:
        import pyarrow.parquet as pq
        rows = pq.read_table(WIKITEXT).column("text").to_pylist()
        calib_rows = rows[:400]      # 校准用前 400 段（约 3-4 万 token）
        eval_rows = rows[400:700]    # 评测用不同的 300 段，避免过拟合
        return "\n\n".join(calib_rows), "\n\n".join(eval_rows)
    except Exception:
        base = "Edge computing moves inference closer to the data. " * 2000
        return base, base


def q_rows(w, bits, clip=None):
    """per-row 对称量化（NPU 可落地）。clip: 可选的逐行截断阈值"""
    lim = 2 ** (bits - 1) - 1
    if clip is None:
        amax = w.abs().amax(dim=1, keepdim=True)
    else:
        amax = clip
    s = (amax.clamp(min=1e-8) / lim)
    return torch.round((w / s).clamp(-lim, lim)) * s, s


def q_act(x, bits=8):
    lim = 2 ** (bits - 1) - 1
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / lim
    return torch.round(x / s).clamp(-lim, lim) * s


# ---------------------------------------------------------------- GPTQ (per-row)
def gptq_layer(w, H, bits=4, blocksize=256, damp=0.01):
    """per-row scale 版 GPTQ（块内向量化，CPU 可跑）。

    在原始权重空间量化+补偿；scale 固定 per-row（符合 NPU 约束）。
    """
    lim = 2 ** (bits - 1) - 1
    W = w.clone().float()
    inn = W.shape[1]
    s = (W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / lim)

    Hd = H.clone().float()
    d = torch.diag(Hd).clone()
    if (d == 0).any():
        Hd[d == 0, d == 0] = 1
    # 关键：阻尼必须相对于 H 的对角量级（激活二阶矩可达数百），
    # 固定绝对值会让 H 接近奇异、Hinv 爆炸。标准 GPTQ 用 percdamp*mean(diag)。
    damp_abs = damp * d.mean().clamp(min=1e-8)
    Hd += damp_abs * torch.eye(inn, dtype=Hd.dtype)
    try:
        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hd))
    except Exception:
        # 非正定时截断负特征值（数值兜底）
        ev, V = torch.linalg.eigh(Hd)
        ev = ev.clamp(min=1e-6)
        Hinv = (V * (1.0 / ev)) @ V.T
    Hinv = torch.linalg.cholesky(Hinv, upper=True)   # 上三角

    Q = torch.zeros_like(W)
    for b0 in range(0, inn, blocksize):
        b1 = min(b0 + blocksize, inn)
        Wb = W[:, b0:b1].clone()
        Err = torch.zeros_like(Wb)
        for j in range(b1 - b0):
            col = b0 + j
            q = torch.round(Wb[:, j] / s[:, 0]).clamp(-lim, lim) * s[:, 0]
            Q[:, col] = q
            Err[:, j] = (Wb[:, j] - q) / Hinv[col, col]
            if j + 1 < b1 - b0:
                Wb[:, j + 1:] -= Err[:, j:j + 1] * Hinv[col, col + 1:b1]
        if b1 < inn:
            W[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return Q.contiguous(), s.view(-1)


# ---------------------------------------------------------------- AWQ (scale + clip)
def awq_layer(w, act_amax, bits=4, alpha=0.5, n_clip=20):
    """per-channel(输出) + 输入侧缩放 + 逐行 clipping 搜索"""
    lim = 2 ** (bits - 1) - 1
    W = w.float()
    # 输入侧缩放：把激活离群通道的负担挪到权重（等比例变换）
    if act_amax is not None:
        a = act_amax.clamp(min=1e-8)
        s_in = a.pow(alpha) / W.abs().amax(dim=0).clamp(min=1e-8).pow(1 - alpha)
        s_in = s_in.clamp(min=1e-4, max=1e4)
        W = W * s_in
    else:
        s_in = None

    base_max = W.abs().amax(dim=1, keepdim=True)
    best_q, best_sc, best_err = None, None, float("inf")
    for r in torch.linspace(0.80, 1.0, n_clip):
        clip = base_max * float(r)
        q, sc = q_rows(W.clamp(-clip, clip), bits)
        # scale 必须用截断后的 amax，否则编码时会被重新估成更小的值
        sc = (W.clamp(-clip, clip).abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
              / (2 ** (bits - 1) - 1))
        err = (W - q).pow(2).mean().item()
        if err < best_err:
            best_err, best_q, best_sc = err, q, sc
    return best_q.contiguous(), best_sc.view(-1), s_in


# ---------------------------------------------------------------- 应用与评测
class QLinear(nn.Module):
    """按真实部署方式存：int8 码（W4 也塞 int8）+ per-row scale，forward 时反量化。
    这样量化模型的常驻内存只有 fp32 的 1/4，避免评测时 OOM。"""

    def __init__(self, base, mode, bits_w, wq=None, s_in=None, sc=None):
        super().__init__()
        self.bias = base.bias
        self.bits = bits_w
        lim = 2 ** (bits_w - 1) - 1
        if wq is None:
            wq, sc = q_rows(base.weight.data, bits_w)
        elif sc is None:
            sc = (wq.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / lim)
        sc = sc.view(-1, 1) if sc.dim() == 1 else sc
        # 用调用方给出的 scale 编码（避免对已量化结果二次估 scale）
        self.wcode = torch.round(wq / sc).clamp(-lim, lim).to(torch.int8)
        self.wscale = sc.half()                 # per-row，fp16 存储
        self.s_in = s_in.half() if s_in is not None else None
        self.mode = mode

    def forward(self, x):
        if self.s_in is not None:
            x = x / self.s_in.float()
        w = self.wcode.float() * self.wscale.float()
        return nn.functional.linear(q_act(x), w, self.bias)


@torch.no_grad()
def ppl(model, ids, seqlen=256):
    tot, cnt = 0.0, 0
    for b in range(0, ids.numel() - 1, seqlen):
        e = min(b + seqlen, ids.numel())
        if e - b < 8:
            break
        ch = ids[b:e].unsqueeze(0)
        lg = model(ch).logits.float()
        lp = torch.log_softmax(lg[0, :-1], dim=-1)
        t = ch[0, 1:]
        tot += -lp.gather(1, t[:, None]).mean().item() * t.numel()
        cnt += t.numel()
    return math.exp(tot / max(1, cnt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("--calib", type=int, default=64, help="校准片段数")
    ap.add_argument("--eval", type=int, default=256, help="评测 token 数")
    ap.add_argument("--mode", default="all", choices=["all", "rtn", "awq", "gptq"],
                    help="只跑一个方案（每个方案独立进程，避免 OOM）")
    ap.add_argument("--bits", type=int, default=8)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cat, cet = get_corpus()
    tok = AutoTokenizer.from_pretrained(a.hf_dir, local_files_only=True)
    ci = tok(cat, return_tensors="pt").input_ids[0]
    nseg = min(a.calib, ci.numel() // 256)
    assert nseg >= 8, f"校准数据不足：{ci.numel()} token 只够 {nseg} 段"
    calib_ids = ci[: nseg * 256].reshape(-1, 256)
    eval_ids = tok(cet, return_tensors="pt").input_ids[0][: a.eval]
    print(f"校准 {calib_ids.shape[0]} 段 × {calib_ids.shape[1]} tok；评测 {eval_ids.numel()} tok", flush=True)

    def fresh():
        return AutoModelForCausalLM.from_pretrained(
            a.hf_dir, local_files_only=True, torch_dtype=torch.float32).eval()

    m = fresh(); base = ppl(m, eval_ids)
    print(f"\nFP32 基线 PPL = {base:.4f}\n", flush=True); del m

    # 收集每层输入的二阶矩（GPTQ 用）和 absmax（AWQ 用）
    m = fresh()
    H, amax = {}, {}
    hooks = []
    for nm, mod in m.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.shape[1] <= 1024:
            def mk(k):
                def f(_m, inp, _o):
                    x = inp[0].detach().float()
                    x2 = x.reshape(-1, x.shape[-1])
                    if k not in H:
                        # fp16 存储：down_proj 的 H 是 4864²，fp32 会占 94 MB/层
                        H[k] = torch.zeros(x2.shape[1], x2.shape[1])   # fp32，fp16 会丢失正定性
                        amax[k] = torch.zeros(x2.shape[1])
                    nb = min(1024, x2.shape[0])
                    H[k] += (x2[:nb].T @ x2[:nb]) * (x2.shape[0] / nb)
                    amax[k] = torch.maximum(amax[k], x2.abs().amax(dim=0))
                return f
            hooks.append(mod.register_forward_hook(mk(nm)))
    with torch.no_grad():
        for i in range(min(32, calib_ids.shape[0])):
            m(calib_ids[i:i + 1])
    for h in hooks:
        h.remove()
    print(f"已收集 {len(H)} 层统计", flush=True); del m

    def apply(mode, bits):
        m = fresh()
        n = 0
        for nm, mod in m.named_modules():
            for name, child in list(mod.named_children()):
                if isinstance(child, nn.Linear):
                    full = nm + "." + name if nm else name   # 与收集侧的 key 一致
                    sc = None
                    if mode == "rtn":
                        wq, s_in = q_rows(child.weight.data, bits)[0], None
                    elif mode == "awq":
                        wq, sc, s_in = awq_layer(child.weight.data, amax.get(full), bits)
                    elif mode == "gptq":
                        hk = H.get(full)
                        if hk is None:
                            hk = torch.eye(child.weight.shape[1])
                        else:
                            hk = hk.float()
                        wq, s_in = gptq_layer(child.weight.data, hk, bits), None
                        H.pop(nm, None)   # 用完即释放，避免 OOM
                    setattr(mod, name, QLinear(child, mode, bits, wq, s_in))
                    n += 1
        return m, n

    if a.mode in ("rtn", "awq"):
        m, n = apply(a.mode, a.bits); v = ppl(m, eval_ids)
        print(f"RESULT W{a.bits} {a.mode} PPL={v:.4f} delta={(v/base-1)*100:+.1f}%", flush=True)
        del m

    if a.mode != "gptq":
        return
    m = fresh()
    tot_err = 0.0
    for nm2, mod in m.named_modules():
        for name2, child2 in list(mod.named_children()):
            if isinstance(child2, nn.Linear):
                full2 = nm2 + "." + name2 if nm2 else name2
                hk = H.get(full2)
                if hk is None:
                    # down_proj 的 H 太大（4864²），退化为对角（相当于只做逐列误差缩放）
                    d = amax.get(full2)
                    hk = torch.diag(d.float()) if (d is not None and d.numel() == child2.weight.shape[1]) \
                         else torch.eye(child2.weight.shape[1])
                else:
                    hk = hk.float()
                if child2.weight.shape[1] > 1024:
                    wq, sc = q_rows(child2.weight.data, a.bits)   # down 用 RTN
                else:
                    wq, sc = gptq_layer(child2.weight.data, hk, a.bits)
                H.pop(full2, None)
                setattr(mod, name2, QLinear(child2, "gptq", a.bits, wq, None, sc))
        gc.collect()
    v = ppl(m, eval_ids)
    print(f"RESULT W{a.bits} gptq PPL={v:.4f} delta={(v/base-1)*100:+.1f}%", flush=True)
    return


if __name__ == "__main__":
    main()
