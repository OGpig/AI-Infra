"""VM: re-score two archived sets of board states with exactly the same FP32 head."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from kv_score import VOCAB, HIDDEN, hidden, score, aggregate


def rows(path, field, value):
    data = [json.loads(s) for s in Path(path).read_bytes().splitlines()]
    data = [r for r in data if r[field] == value]
    out = {r["case"]: r for r in data}
    if len(out) != 10 or len(data) != 10:
        raise ValueError(f"Expected 10 distinct segments in {path}")
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = Path("../../models/Qwen2.5-0.5B-Instruct/model.safetensors")
    with safe_open(str(model), framework="pt", device="cpu") as f:
        head = f.get_tensor("model.embed_tokens.weight").float()
    if head.shape != (VOCAB, HIDDEN):
        raise ValueError("Unexpected Qwen head")
    cases = json.loads(Path("cases.json").read_bytes())
    ours = rows("quality/manifest.jsonl", "mode", "npu-resident")
    rk = rows("hidden.jsonl", "name", "rk8")
    if ours.keys() != rk.keys():
        raise ValueError("Unpaired inputs")
    results = {"resident": {}, "rk8": {}}
    for key in sorted(ours):
        ids = cases[key]
        ref = rk[key]
        if ours[key]["ids"] != ids or ref["argv"][2] != ",".join(map(str, ids)):
            raise ValueError(f"Input mismatch for {key}")
        y = torch.tensor(ids[1:], dtype=torch.long)
        other = dict(ids=ids, sha256=ref["sha256"], file=f"rk8-{key}.f32")
        for name, path, row in [("resident", Path("quality"), ours[key]),
                                ("rk8", Path("../int8-affine"), other)]:
            values, _ = score(head, hidden(path, row), y, None)
            results[name][key] = {**values, "sha256": row["sha256"]}
    report = {}
    for name, parts in results.items():
        groups = {lang: aggregate([r for key, r in parts.items() if key.startswith(prefix)])
                  for lang, prefix in [("zh", "zh"), ("en", "wiki"), ("all", "")]}
        for item in [*parts.values(), *groups.values()]:
            del item["matches_legacy"], item["top1_agreement_legacy"]
        report[name] = dict(cases=parts, groups=groups)
        print(name, groups)
    Path("quality.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
