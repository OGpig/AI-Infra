#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SmoothQuant 校准：在 HF 参考模型上采集逐层逐通道激活峰值，生成 s 向量。

用法（VM）：
  python smoothquant_calibrate.py MODEL_DIR OUT_DIR --alpha 0.5
输出：
  OUT_DIR/model.layers.L.smooth.<group>.f32   (group: attn/o/mlp/down)
  OUT_DIR/<projection_key>.smooth.f32         (供运行时按 key 读取)
  OUT_DIR/head.smooth.f32
  OUT_DIR/smooth_stats.json
"""
import argparse
import json
import pathlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "请用五句话介绍边缘计算。",
    "解释一下什么是云计算，以及它和边缘计算的区别。",
    "写一首关于秋天的短诗。",
    "用简单的语言说明 Transformer 的注意力机制。",
    "一个班有 40 名学生，其中 60% 是女生，女生有多少人？",
    "把下面这句话翻译成英文：今天的天气很好。",
    "介绍一下你的家乡。",
    "什么是量子纠缠？请举例说明。",
    "请列出学习编程的三个建议。",
    "解释一下为什么天空是蓝色的。",
    "Write a short paragraph about the importance of data quality.",
    "Summarize the difference between latency and throughput.",
]

GROUPS = {
    "attn": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "o": ["self_attn.o_proj"],
    "mlp": ["mlp.gate_proj", "mlp.up_proj"],
    "down": ["mlp.down_proj"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--clamp", type=float, default=1e3)
    ap.add_argument("--smin", type=float, default=1e-3)
    ap.add_argument("--smax", type=float, default=1e3)
    ap.add_argument("--only", default="attn,o,mlp,down,head", help="逗号分隔：attn,o,mlp,down")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(","))

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, local_files_only=True, torch_dtype=torch.float32
    ).eval()
    layers = model.model.layers
    n_layers = len(layers)

    stats = {}
    hooks = []

    def make_hook(name):
        def hook(_module, inp):
            x = inp[0].detach().float()
            v = x.abs().amax(dim=tuple(range(x.dim() - 1))).cpu()
            old = stats.get(name)
            stats[name] = v if old is None else torch.maximum(old, v)
        return hook

    for l, layer in enumerate(layers):
        for suffix in [s for g in GROUPS.values() for s in g]:
            mod = layer.get_submodule(suffix)
            hooks.append(mod.register_forward_pre_hook(make_hook(f"{l}:{suffix}")))
    lm_head = model.get_output_embeddings()
    if lm_head is not None:
        hooks.append(lm_head.register_forward_pre_hook(make_hook("head")))

    with torch.no_grad():
        for p in PROMPTS:
            text = tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            ids = tok(text, return_tensors="pt").input_ids
            model(ids)

    for h in hooks:
        h.remove()

    def weight_amax(mod):
        return mod.weight.detach().float().abs().amax(dim=0)

    stats_out = {"alpha": a.alpha, "prompts": PROMPTS, "layers": []}
    for l, layer in enumerate(layers):
        vecs = {}
        for group, suffixes in GROUPS.items():
            act = None
            wmax = None
            for suffix in suffixes:
                k = f"{l}:{suffix}"
                act = stats[k] if act is None else torch.maximum(act, stats[k])
                w = weight_amax(layer.get_submodule(suffix)).cpu()
                wmax = w if wmax is None else torch.maximum(wmax, w)
            act = act.clamp_min(1e-8)
            wmax = wmax.clamp_min(1e-8)
            if group not in only:
                s = torch.ones_like(act)
            else:
                s = (act.pow(a.alpha) / wmax.pow(a.alpha)).clamp(a.smin, a.smax)
                s = s / torch.exp(torch.log(s).mean())  # 几何均值归一到 1
            vecs[group] = s.numpy().astype("<f4")
            s.numpy().astype("<f4").tofile(out / f"model.layers.{l}.smooth.{group}.f32")
            stats_out["layers"].append({
                "layer": l, "group": group,
                "min": float(s.min()), "max": float(s.max()),
                "median": float(s.median()),
                "act_max": float(act.max()), "weight_max": float(wmax.max()),
            })
        for group, suffixes in GROUPS.items():
            for suffix in suffixes:
                key = f"model.layers.{l}.{suffix}"
                vecs[group].tofile(out / f"{key}.smooth.f32")

    if "head" in stats:
        act = stats["head"].clamp_min(1e-8)
        wmax = lm_head.weight.detach().float().abs().amax(dim=0).cpu().clamp_min(1e-8)
        s = (act.pow(a.alpha) / wmax.pow(a.alpha)).clamp(a.smin, a.smax)
        s = s / torch.exp(torch.log(s).mean())
        s.numpy().astype("<f4").tofile(out / "head.smooth.f32")
        stats_out["head"] = {"min": float(s.min()), "max": float(s.max()),
                             "median": float(s.median())}

    (out / "smooth_stats.json").write_text(
        json.dumps(stats_out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"wrote {n_layers} layers x 4 groups + head to {out}")
    for row in stats_out["layers"][:4]:
        print(row)


if __name__ == "__main__":
    main()
