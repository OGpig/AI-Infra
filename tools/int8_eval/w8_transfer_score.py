"""Score RK3576 post-norm hidden states with Qwen's shared BF16 head in FP32.

python tools/int8_eval/w8_transfer_score.py build/w8-transfer w60 awq gptq
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


REF = Path(__file__).resolve().parents[2] / "results/int8-mixed"
ZH, WIKI = [[prefix + i for i in ("", "2", "3", "4", "5")] for prefix in ("zh", "wiki")]
VOCAB, WIDTH = 151936, 896


def shared_head(path, device):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(size))["model.embed_tokens.weight"]
        start, end = meta["data_offsets"]
        if (meta["dtype"] != "BF16" or meta["shape"] != [VOCAB, WIDTH]
                or start < 0 or end - start != 2 * VOCAB * WIDTH):
            raise ValueError(f"Unexpected tied embedding in {path}")
        f.seek(8 + size + start)
        data = np.fromfile(f, dtype="<u2", count=WIDTH * VOCAB).reshape(VOCAB, WIDTH)
    return torch.from_numpy(data).view(torch.bfloat16).to(device=device, dtype=torch.float32)


def load_states(root, name, cases):
    manifest = root / ("baseline.jsonl" if name == "w60" else name + ".jsonl")
    states = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        k, argv = row["case"], row["argv"]
        if row["name"] != name or k not in ZH + WIKI or k in states:
            raise ValueError(f"Unexpected or duplicate record in {manifest}: {k}")
        ids = cases[k]
        path = root / f"{name}-{k}.f32"
        if (len(ids) < 2 or any(type(i) is not int or not 0 <= i < VOCAB for i in ids)
                or row["n"] != len(ids) or argv[argv.index("--ids")+1] != ",".join(map(str, ids))
                or Path(argv[argv.index("--dump-hidden")+1]).name != path.name):
            raise ValueError(f"Input or output mismatch for {path}")
        raw = path.read_bytes()
        if len(raw) != len(ids) * WIDTH * 4 or hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Length or checksum mismatch for {path}")
        h = np.frombuffer(raw, dtype="<f4").reshape(len(ids), WIDTH)
        if not np.isfinite(h).all():
            raise ValueError(f"Non-finite states in {path}")
        states[k] = torch.from_numpy(h.copy())
    if len(states) != len(ZH + WIKI):
        raise ValueError(f"Incomplete manifest: {manifest}")
    return states


def metrics(n, nll, correct):
    return dict(n=n, nll=nll, ppl=math.exp(nll / n), correct=correct, top1_accuracy=correct / n)


def score(head, h, ids):
    # Each position predicts the next token within the same passage.
    x = h[:-1].to(head.device)
    y = torch.tensor(ids[1:])
    losses, hits = [], []
    for chunk, target in zip(x.split(32), y.split(32)):
        # Keep the 151936-way FP32 cross-entropy reduction on the same CPU
        # path as the historical reference; CUDA reduction gives a small shift.
        logits = F.linear(chunk, head).cpu()
        losses.append(F.cross_entropy(logits, target, reduction="none"))
        hits.append(logits.argmax(dim=1) == target)
    return metrics(len(y), math.fsum(torch.cat(losses).tolist()), torch.cat(hits).sum().item())


@torch.inference_mode()
def main(root, names):
    torch.set_float32_matmul_precision("highest")
    cases = json.loads((REF / "cases.json").read_bytes())
    head = shared_head(root / "model.safetensors", "cuda" if torch.cuda.is_available() else "cpu")
    result = {}
    for name in names:
        states = load_states(root, name, cases)
        parts = {k: score(head, states[k], cases[k]) for k in ZH + WIKI}
        result[name] = {"cases": parts}
        for group, keys in (("zh", ZH), ("wiki", WIKI), ("combined", ZH + WIKI)):
            rows = [parts[k] for k in keys]
            total = metrics(sum(p["n"] for p in rows), math.fsum(p["nll"] for p in rows),
                            sum(p["correct"] for p in rows))
            total["wins_vs_w60"] = sum(parts[k]["nll"] < result["w60"]["cases"][k]["nll"] for k in keys)
            result[name][group] = total
    historical = json.loads((REF / "mixed-score.json").read_bytes())["groups"]["all"]["w60"]
    if abs(result["w60"]["combined"]["ppl"] - historical["ppl"]) > 0.001:
        raise ValueError("W60 pooled PPL differs from the archived score by more than 0.001")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.names[0] != "w60" or len(set(args.names)) != len(args.names):
        parser.error("Provide w60 first and each method exactly once")
    main(args.root, args.names)
