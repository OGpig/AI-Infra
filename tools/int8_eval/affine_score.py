"""Score the board's FP32 hidden states from hidden.jsonl or --mixed's mixed-hidden.jsonl."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from score import HF, diagnose, write


NAMES = ("sym", "wa", "aa", "both", "rk8", "fp16")
MIXED_NAMES = ("budget", "best", "w60")
ZH = ["zh"] + ["zh" + str(i) for i in range(2, 6)]
WIKI = ["wiki"] + ["wiki" + str(i) for i in range(2, 6)]
GROUPS = {
    "old_zh": ZH[:1], "old_wiki": WIKI[:1], "original381": ["zh", "wiki"],
    "extended_zh": ZH[1:], "extended_wiki": WIKI[1:],
    "all_zh": ZH, "all_wiki": WIKI, "all": ZH + WIKI,
}


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def validate(cases, names=NAMES, manifest="hidden.jsonl"):
    required = {(name, key) for name in names for key in GROUPS["all"]}
    seen = {}
    for key in GROUPS["all"]:
        ids = cases[key]
        if len(ids) < 2 or any(type(i) is not int or not 0 <= i < 151936 for i in ids):
            raise ValueError(f"Invalid token IDs: {key}")
    if len(cases["zh"]) != 127 or len(cases["wiki"]) != 256:
        raise ValueError("Expected the original 127 and 256 token segments")
    for row in rows(manifest):
        name, key = pair = row["name"], row["case"]
        if key in ("short", "long"):
            continue
        if pair not in required or pair in seen:
            raise ValueError(f"Unknown or duplicate hidden state: {pair}")
        ids, argv = cases[key], row["argv"]
        path = Path(f"{name}-{key}.f32")
        if row["n"] != len(ids) or ",".join(map(str, ids)) not in argv:
            raise ValueError(f"Input mismatch: {path}")
        if path.name not in [Path(arg).name for arg in argv]:
            raise ValueError(f"Unexpected output path: {path}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["sha256"] or len(raw) != 4 * 896 * len(ids):
            raise ValueError(f"SHA-256 or length mismatch: {path}")
        h = np.frombuffer(raw, dtype="<f4").reshape(len(ids), 896)
        if not np.isfinite(h).all():
            raise ValueError(f"Non-finite states: {path}")
        seen[pair] = torch.from_numpy(h.copy())
    if required - seen.keys():
        raise ValueError(f"Missing hidden states: {sorted(required - seen.keys())}")
    return seen


def metrics(n, nll, correct, matches):
    return dict(n=n, nll=nll, ppl=math.exp(nll/n), top1_accuracy=correct/n,
                top1_agreement_hf=matches/n, correct=correct, matches_hf=matches)


def project_tokens(head, h, targets, hf_pred):
    # Same chunk boundaries as score.project. Loss i predicts input i+1 within this segment.
    losses, preds = [], []
    for start in range(0, len(targets), 32):
        y = targets[start:start+32]
        logits = head(h[start:start+len(y)])
        losses.extend(F.cross_entropy(logits, y, reduction="none").tolist())
        preds.append(logits.argmax(dim=-1))
    pred = torch.cat(preds)
    if hf_pred is None:
        hf_pred = pred
    stats = metrics(len(losses), math.fsum(losses), (pred == targets).sum().item(),
                    (pred == hf_pred).sum().item())
    return dict(stats, token_nll=losses), pred


def aggregate(scores, keys, name):
    parts = [scores[key][name] for key in keys]
    return metrics(sum(p["n"] for p in parts), math.fsum(p["nll"] for p in parts),
                   sum(p["correct"] for p in parts), sum(p["matches_hf"] for p in parts))


@torch.no_grad()
def main(mixed=False):
    names = MIXED_NAMES if mixed else NAMES
    manifest = "mixed-hidden.jsonl" if mixed else "hidden.jsonl"
    prefix = "mixed" if mixed else "affine"
    cases = json.loads(Path("cases.json").read_text(encoding="utf-8"))
    states = validate(cases, names, manifest)
    if Path("bench.jsonl").exists():
        tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
        write(f"{prefix}-examples.json", [
            dict(name=r["name"], case=r["case"], trial=r.get("trial"), ids=r["ids"],
                 text=tok.decode(r["ids"], skip_special_tokens=True))
            for r in rows("bench.jsonl")])
    model = AutoModelForCausalLM.from_pretrained(
        HF, local_files_only=True, torch_dtype=torch.float32).eval()
    head = model.get_output_embeddings()
    before = []
    hook = model.model.norm.register_forward_pre_hook(
        lambda module, args: before.append(args[0].detach().clone()))
    scores = {}
    try:
        for key in GROUPS["all"]:
            ids = torch.tensor(cases[key], dtype=torch.long)
            before.clear()
            ref = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
            if ref.shape != (len(ids), 896) or len(before) != 1:
                raise ValueError(f"Unexpected HF final normalization: {key}")
            scores[key] = {}
            hf_pred = None
            for name in ("hf",) + names:
                h = ref if name == "hf" else states[name, key]
                diag = diagnose(h, ref, before[0][0])
                score, pred = project_tokens(head, h, ids[1:], hf_pred)
                if name == "hf":
                    hf_pred = pred
                scores[key][name] = dict(score, **diag)
                print(key, name, round(score["ppl"], 4), diag["norm_diagnostic"], flush=True)
    finally:
        hook.remove()
    groups = {g: {name: aggregate(scores, keys, name) for name in ("hf",) + names}
              for g, keys in GROUPS.items()}
    write(f"{prefix}-score.json", dict(cases=scores, groups=groups, group_cases=GROUPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true",
                        help="Score budget, best and w60 from mixed-hidden.jsonl.")
    main(mixed=parser.parse_args().mixed)
