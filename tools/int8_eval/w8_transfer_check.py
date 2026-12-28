"""Read back packed codes and measure local error on fresh FP32 inputs."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from verify_affine import Pack, equal, require, check_compensation
from w8_transfer import ROOT, DEVICE, Weights, calibration_inputs, nmse, quant, digest


def read(pack, name):
    n, k = pack.entries[name][:2]
    q, s, z, sums = pack.arrays(name, (n, k))
    require(np.isfinite(s).all() and (s > 0).all(), name)
    if z is None:
        return q, s
    require((z >= -128).all() and (z <= 127).all(), name)
    if not pack.masks[name]:
        require(not z.any() and q.min() >= -127, name)
    equal(sums, q.sum(1, dtype=np.int64)-k*z, name)
    check_compensation(q, z, sums, name)
    return torch.from_numpy((q.astype("f4")-z[:,None].astype("f4"))*s[:,None]).to(DEVICE)


def matrix(pack, key):
    if key.endswith((".gate", ".up")):
        return [torch.cat([read(pack, key+f".nseg{i}") for i in range(2)])]
    if key.endswith(".down"):
        return [read(pack, key+f".kseg{i}") for i in range(2)]
    return [read(pack, key)]


@torch.inference_mode()
def run(root, names):
    torch.set_float32_matmul_precision("highest")
    cases = json.loads((ROOT/"cases.json").read_bytes())
    ids = [seq[:64] for key, seq in cases.items() if key.startswith(("zh","wiki"))]
    calibration = json.loads((ROOT/"calibration.json").read_bytes())["ids"]
    require(len(ids) == 10 and all(row not in calibration for row in ids), "test IDs")
    packs, norms, result = {}, {}, {}
    for name in names:
        file = root/(name+".pack")
        label = "rtn" if name == "w60" else name
        cal = json.loads((root/(label+".cal.json")).read_bytes())
        require(digest(file) == cal["sha256"], label)
        packs[name] = Pack(file, 3, False)
        if name.startswith("awq"):
            norms[name] = json.loads((root/(name+".norm.json")).read_bytes())
        result[name] = {}
    for i in range(38):
        head = [read(pack, f"head.t{i}") for pack in packs.values()]
        for q,s in head[1:]:
            equal(q, head[0][0], "head codes")
            equal(s, head[0][1], "head scales")
    weights = Weights(root/"model.safetensors")
    for i, group, x, params in calibration_inputs(weights, torch.tensor(ids, device=DEVICE)):
        for k,w in group.items():
            key = f"L{i}.{k}"
            ref = F.linear(x, w)
            for name, pack in packs.items():
                inp = x
                if params and name in norms:
                    norm, raw, _ = params
                    b = bytearray.fromhex(norms[name][norm])
                    inp = raw * torch.frombuffer(b, dtype=torch.bfloat16).to(DEVICE).float()
                y, yw = torch.zeros_like(ref), torch.zeros_like(ref)
                chunks = inp.split(4096, dim=1)
                parts = matrix(pack, key)
                require(len(chunks) == len(parts), key)
                for a, b in zip(chunks, parts):
                    y.addmm_(quant(a)[0], b.T)
                    yw.addmm_(a, b.T)
                result[name][key] = dict(w8a8=nmse(y,ref), w8_float=nmse(yw,ref))
    for name, pack in packs.items():
        require(not pack.entries and len(result[name]) == 120, name)
    return {n: dict(mean_nmse={k:mean(r[k] for r in layers.values()) for k in ("w8a8","w8_float")},
                    layers=layers) for n,layers in result.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.names[0] != "w60" or len(set(args.names)) != len(args.names):
        parser.error("Provide w60 first and each method exactly once")
    print(json.dumps(run(args.root, args.names), indent=2, allow_nan=False))
