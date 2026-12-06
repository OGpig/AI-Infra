#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_map.py —— 为 .rkllm 里每个 2-D 权重定位真实载荷偏移（内容检索）

为什么不用目录里的 offset：168 个权重的 rel 全部等于其 bias 的 rel（别名），不可信。
本脚本改为：从 HF 权重按已验证的重排公式生成预期字节 → 在文件里搜索 → 整块比对。

用法（VM）:
    python tools/rkllm_map.py fp16  <x.rkllm> [--json out.json]
    python tools/rkllm_map.py order <x.rkllm>     # 只打印权重区内的落位顺序
    python tools/rkllm_map.py layout <x.rkllm>    # 打印区段划分（合并自原 probe）
"""
import json
import math
import mmap
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RK2HF = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}


def rk_to_hf(name):
    if name == "output.weight" or name == "token_embd.weight":
        return "model.embed_tokens.weight"
    parts = name.split(".")
    if parts[0] != "blk":
        return None
    layer, op = parts[1], parts[2]
    if op not in RK2HF:
        return None
    return f"model.layers.{layer}.{RK2HF[op]}.weight"


def hf_meta():
    p = "/home/tronlong/Desktop/AI Infra/models/Qwen2.5-0.5B-Instruct/model.safetensors"
    with open(p, "rb") as f:
        (hlen,) = __import__("struct").unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    return p, hlen, hdr


def hf_read(f, hlen, info):
    import numpy as np
    n = math.prod(info["shape"])
    f.seek(8 + hlen + info["data_offsets"][0])
    raw = f.read(n * 2)
    a = np.frombuffer(raw, dtype="<u2")
    return a.astype("<u4").__lshift__(16).view("<f4").reshape(info["shape"])


def tile_bytes(u16, k_chunk=4096):
    import numpy as np
    N, K = u16.shape
    out = bytearray()
    for k0 in range(0, K, k_chunk):
        part = u16[:, k0:k0 + k_chunk]
        kn = part.shape[1]
        blocks = part.reshape(N // 16, 16, kn // 32, 32)
        out += blocks.transpose(0, 2, 1, 3).tobytes()
    return bytes(out)


def cmd_layout(path):
    """打印区段划分（原 rkllm_probe.py layout 子命令，已合并到此）。"""
    from rkllm_fmt import parse
    info = parse(path)
    recs = info["records"]
    f32 = [r for r in recs if r["type"] == 0]
    emb = [r for r in recs if r["name"] == "token_embd.weight"][0]
    one_d = sum(math.prod(r["dims"]) * 4 for r in f32)
    print(f"文件         {path}")
    print(f"  大小       {info['bytes']:,}   数据基址 {info['data_base']:,}")
    print(f"  emb(rel)   {emb['rel']:,} .. {emb['rel'] + math.prod(emb['dims']) * 2:,}"
          f"  ({math.prod(emb['dims']) * 2:,} B)")
    e = emb['rel'] + math.prod(emb['dims']) * 2
    print(f"  1-D(rel)   {e:,} .. {e + one_d:,}  ({len(f32)} 个, {one_d:,} B)")
    w = emb['rel'] + math.prod(emb['dims']) * 2 + one_d
    print(f"  权重区(rel) {w:,} .. {info['bytes'] - info['data_base']:,}   （= abs {info['data_base'] + w:,} .. {info['bytes']:,}）")


def main():
    mode = sys.argv[1]
    path = sys.argv[2]
    if mode == "layout":
        return cmd_layout(path)
    out_json = None
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]

    from rkllm_fmt import parse
    info = parse(path)
    emb = [r for r in info["records"] if r["name"] == "token_embd.weight"][0]
    one_d = sum(math.prod(r["dims"]) * 4 for r in info["records"] if r["type"] == 0)
    wstart = info["data_base"] + emb["rel"] + math.prod(emb["dims"]) * 2 + one_d

    mm = mmap.mmap(os.open(path, os.O_RDONLY), 0, access=mmap.ACCESS_READ)
    hp, hlen, hdr = hf_meta()
    hf = open(hp, "rb")
    import numpy as np

    rows = []
    for rec in info["records"]:
        hf_name = rk_to_hf(rec["name"])
        if not hf_name or len(rec["dims"]) != 2:
            continue
        if rec["type"] != 1:
            continue
        w = hf_read(hf, hlen, hdr[hf_name])
        payload = tile_bytes(w.astype("<f2").view("<u2"))
        needle = payload[len(payload) // 3:len(payload) // 3 + 64]
        hit = mm.find(needle)
        off = -1
        ok = False
        while hit >= 0:
            cand = hit - len(payload) // 3
            if cand >= 0 and mm[cand:cand + len(payload)] == payload:
                off = cand
                ok = True
                break
            hit = mm.find(needle, hit + 1)
        rows.append({"rk": rec["name"], "hf": hf_name, "bytes": len(payload),
                     "abs": off, "rel_block": off - wstart, "verified": ok})
        print(f"  {rec['name']:26s} {len(payload):>9,} B  -> {'@ '+format(off, ',') if ok else '未找到'}"
              f"  {'✓' if ok else '✗'}")

    mm.close()
    hf.close()

    found = [r for r in rows if r["verified"]]
    print(f"\n找到 {len(found)}/{len(rows)} 个 2-D 权重的真实位置；权重区起点 {wstart:,}")
    ordered = sorted(found, key=lambda r: r["abs"])
    print("\n--- 权重区落位顺序 ---")
    prev_end = wstart
    for k, r in enumerate(ordered):
        gap = r["abs"] - prev_end
        print(f"  #{k:3d} rel={r['rel_block']:>11,}  {r['rk']:26s} {r['bytes']:>9,} B"
              + (f"   (前空隙 {gap:,})" if gap else ""))
        prev_end = r["abs"] + r["bytes"]
    print(f"  权重区结束 {prev_end:,}  (文件 {info['bytes']:,}, 尾部 {info['bytes']-prev_end:,})")

    if out_json:
        json.dump({"file": path, "weight_start": wstart, "items": rows},
                  open(out_json, "w"), ensure_ascii=False, indent=1)
        print(f"\nJSON: {out_json}")


if __name__ == "__main__":
    main()
