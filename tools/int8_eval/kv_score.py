"""Compare RK3576 KV modes using teacher forcing and one shared FP32 Qwen head."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F


HIDDEN, VOCAB = 896, 151936


def load_manifest(root, cases):
    modes = {}
    with (root / "manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            mode, key = row["mode"], row["case"]
            if not re.fullmatch(r"(zh|wiki)[2-5]?", key) or key not in cases:
                raise ValueError(f"Unknown quality segment {key}")
            ids = row["ids"]
            if (not isinstance(ids, list) or len(ids) < 2 or ids != cases[key]
                    or any(type(t) is not int or not 0 <= t < VOCAB for t in ids)):
                raise ValueError(f"Incorrect token IDs for {mode}/{key}")
            if key in modes.setdefault(mode, {}):
                raise ValueError(f"Duplicate segment {mode}/{key}")
            modes[mode][key] = row
    if "legacy" not in modes:
        raise ValueError("No legacy reference")
    for mode, rows in modes.items():
        if rows.keys() != modes["legacy"].keys():
            raise ValueError(f"Segments for {mode} differ from legacy")
    return modes


def hidden(root, row):
    path = (root / row["file"]).resolve()
    if root.resolve() not in path.parents:
        raise ValueError(f"File outside dump directory {path}")
    raw = path.read_bytes()
    n = len(row["ids"])
    if len(raw) != n * HIDDEN * 4 or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Length or SHA-256 mismatch for {path}")
    h = np.frombuffer(raw, dtype="<f4").reshape(n, HIDDEN)
    if not np.isfinite(h).all():
        raise ValueError(f"Non-finite states in {path}")
    return torch.from_numpy(h.copy())


def metrics(n, nll, matches, correct):
    return dict(n=n, nll=nll, ppl=math.exp(nll / n), matches_legacy=matches,
                top1_agreement_legacy=matches / n, correct=correct, top1_accuracy=correct / n)


def score(weight, h, targets, reference):
    # Each segment starts with a fresh KV cache. The final row has no next target.
    losses, preds = [], []
    for i in range(0, len(targets), 32):
        y = targets[i:i + 32]
        logits = F.linear(h[i:i + len(y)], weight)
        losses.extend(F.cross_entropy(logits, y, reduction="none").tolist())
        preds.append(logits.argmax(dim=1))
    pred = torch.cat(preds)
    nll = math.fsum(losses)
    if not math.isfinite(nll):
        raise ValueError("Non-finite negative log-likelihood")
    matches = len(pred) if reference is None else (pred == reference).sum().item()
    return metrics(len(pred), nll, matches, (pred == targets).sum().item()), pred


def aggregate(parts):
    return metrics(sum(p["n"] for p in parts), math.fsum(p["nll"] for p in parts),
                   sum(p["matches_legacy"] for p in parts), sum(p["correct"] for p in parts))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "cases", "dump_dir", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    modes = load_manifest(args.dump_dir, cases)
    with safe_open(str(args.model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        weight = f.get_tensor("model.embed_tokens.weight").float()
    if weight.shape != (VOCAB, HIDDEN):
        raise ValueError(f"Unexpected Qwen head shape {weight.shape}")

    reference, results = {}, {}
    for mode in ["legacy"] + sorted(set(modes) - {"legacy"}):
        segments = {}
        for key in sorted(modes[mode]):
            h = hidden(args.dump_dir, modes[mode][key])
            targets = torch.tensor(cases[key][1:], dtype=torch.long)
            segments[key], pred = score(weight, h, targets, reference.get(key))
            if mode == "legacy":
                reference[key] = pred
        groups = {"all": aggregate(list(segments.values()))}
        for prefix in ("zh", "wiki"):
            parts = [s for key, s in segments.items() if key.startswith(prefix)]
            if parts:
                groups[prefix] = aggregate(parts)
        results[mode] = {"cases": segments, "groups": groups}
        print(mode, " ".join(f"{name}={s['ppl']:.6f}" for name, s in groups.items()), flush=True)
    output = {"head": "model.embed_tokens.weight FP32 full vocabulary", "modes": results}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
