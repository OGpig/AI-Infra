"""Export only the tested Qwen2 layout. The package is not an RKLLM file."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

from native import pack


def quantize(w, clip):
    scale = np.maximum(np.abs(w).max(axis=1) * (clip / 7), np.finfo(np.float32).tiny)
    return np.clip(np.rint(w / scale[:, None]), -7, 7).astype(np.int8), scale


def export(model, out, clip, prompt):
    if not 0 < clip <= 1:
        raise ValueError("clip must be in (0,1]")
    cfg = json.loads((model / "config.json").read_text())
    if (cfg["model_type"], cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"],
        cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["tie_word_embeddings"]) != (
            "qwen2", 896, 4864, 24, 14, 2, True):
        raise ValueError("only Qwen2.5-0.5B tied-head layout tested")
    out.mkdir(parents=True, exist_ok=False)
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(model/filename, out/filename)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = tok.apply_chat_template([{"role":"user","content":prompt}], add_generation_prompt=True)
    cfg.update(clip=clip, ids=ids, raw=tok.encode(prompt, add_special_tokens=False), linears={})
    probes = {}
    rng = np.random.default_rng(123)
    with safe_open(model / "model.safetensors", framework="pt") as f:
        for key in sorted(f.keys()):
            t = f.get_tensor(key)
            if key == "model.embed_tokens.weight":
                np.save(out / "embed", t.half().numpy())
                continue
            w = t.float().numpy()
            if w.ndim == 1:
                np.save(out / key, w)
                continue
            if not key.endswith("_proj.weight"):
                raise ValueError(key)
            q, scale = quantize(w, clip)
            np.save(out / (key+".scale"), scale)
            n,k = q.shape
            tiles = []
            for i in range(0,n,2048):
                for j in range(0,k,4096):
                    tile = q[i:i+2048,j:j+4096]
                    name = f"{key}.{i}.{j}.npy"
                    np.save(out/name, pack(tile))
                    tiles.append([i,j,*tile.shape,name])
            cfg["linears"][key] = [n,k,tiles]
            x = rng.integers(-127,128,k,dtype=np.int8)
            probes[key+".x"] = x
            probes[key+".y"] = q.astype(np.int32) @ x
            if key == "model.layers.0.self_attn.k_proj.weight":
                cols = [0,1,31,32,63,64,127,128,k-1]
                probes["cols"],probes["onehot"] = cols,q[:,cols].T
                probes["fp_weight"] = w.astype(np.float16)
    np.savez(out/"probes.npz", **probes)
    (out/"manifest.json").write_text(json.dumps(cfg))
    print("exported", len(cfg["linears"]), "projections; prompt IDs:", ids)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--clip",type=float,default=1.0)
    p.add_argument("--prompt",default="\u4f60\u597d")
    a=p.parse_args()
    export(a.model,a.out,a.clip,a.prompt)
