"""在 HF 侧采集量化需要的统计量（给 AWQ / GPTQ 用）。

产出 npz：
    absmax|<hf_module_name>   [K] 逐输入通道 |x| 最大值（AWQ 平滑用）
    hess|<hf_module_name>     [K//128,128,128] 分组 X^T X（GPTQ 误差补偿用）

用法：
    python calib.py --hf <hf_dir> --out stats.npz \
        --modules q_proj,k_proj,gate_proj,up_proj --tokens 512 [--hess]
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WIKITEXT = ("/home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/"
            "site-packages/rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")


def load_text(n_chars=20000):
    try:
        import pyarrow.parquet as pq
        t = pq.read_table(WIKITEXT).column("text").to_pylist()
        return "\n".join(t[:300])[:n_chars]
    except Exception:
        return ("Edge devices run quantized neural networks. "
                "Attention mixes tokens across the sequence. " * 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modules", default="q_proj,k_proj,gate_proj,up_proj")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--hess", action="store_true", help="额外采集分组 Hessian（较慢）")
    args = ap.parse_args()

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(args.hf)
    model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float32)
    model.eval()

    suffixes = tuple(s.strip() for s in args.modules.split(",") if s.strip())
    targets = {name: m for name, m in model.named_modules()
               if name.endswith(suffixes) and hasattr(m, "weight")}
    print("采集目标: %d 个 linear" % len(targets))

    acc_max = {n: None for n in targets}
    acc_hess = {n: None for n in targets}

    def hook(name):
        def fn(mod, inp):
            x = inp[0].detach().reshape(-1, mod.weight.shape[1]).numpy()
            amax = np.abs(x).max(axis=0)
            acc_max[name] = amax if acc_max[name] is None else np.maximum(acc_max[name], amax)
            if args.hess and mod.weight.shape[1] % 128 == 0:
                g = x.shape[1] // 128
                blocks = x.reshape(-1, g, 128)
                h = np.einsum("ngi,ngj->gij", blocks, blocks, optimize=True)
                acc_hess[name] = h if acc_hess[name] is None else acc_hess[name] + h
        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in targets.items()]

    text = load_text()
    ids = tok(text, return_tensors="pt", truncation=True, max_length=args.tokens).input_ids
    with torch.no_grad():
        model(ids)
    for h in handles:
        h.remove()

    payload = {}
    for n in targets:
        if acc_max[n] is not None:
            payload["absmax|" + n] = acc_max[n].astype(np.float32)
        if args.hess and acc_hess[n] is not None:
            payload["hess|" + n] = acc_hess[n].astype(np.float32)
    np.savez_compressed(args.out, **payload)
    print(json.dumps({"records": len(payload), "tokens": int(ids.shape[1]),
                      "hess": bool(args.hess), "out": args.out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
