"""Run from an isolated RK3576 experiment directory containing board.py and infer."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import board

CASES = tuple(p+s for s in ("","2","3","4","5") for p in ("zh", "wiki"))
ORIGINAL = Path(board.HF)


def copy_hf(dst):
    # Only the private copy is writable. The C++ engine reads the two RMSNorms
    # for every layer from safetensors, and all backbone matrices from the pack.
    for file in ORIGINAL.glob("*.json"):
        (dst/file.name).symlink_to(file.resolve())
    shutil.copyfile(ORIGINAL/"model.safetensors", dst/"model.safetensors")


def fold(dst, patch):
    out = dst/"model.safetensors"
    changes = json.loads(patch.read_bytes())
    keys = {f"model.layers.{i}.{k}_layernorm.weight" for i in range(24)
            for k in ("input", "post_attention")}
    if set(changes) != keys:
        raise ValueError("expected 48 RMSNorms")
    with out.open("r+b") as f:
        hdr = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
        for k, value in changes.items():
            start, end = hdr[k]["data_offsets"]
            buf = bytes.fromhex(value)
            if len(buf) != end-start or len(buf) != 1792 or hdr[k]["dtype"] != "BF16":
                raise ValueError(k)
            f.seek(base+start)
            f.write(buf)


def main(mode):
    bench = mode == "bench"
    names = ["w60", "gptq", "awq_w", "awq"] if bench else [mode]
    for name in names:
        if name not in board.MIXED:
            board.MIXED += (name,)
            board.TUNINGS[name] = board.TUNINGS["w60"]
    cases = json.loads(Path("cases.json").read_bytes())
    with Path(mode+".jsonl").open("x", encoding="utf8") as log, tempfile.TemporaryDirectory(dir=".") as folder:
        if any(n.startswith("awq") for n in names):
            copy_hf(Path(folder))
        for r in range(3 if bench else 1):
            for name in names[r:]+names[:r]:
                extra = {}
                board.HF = str(ORIGINAL)
                if name.startswith("awq"):
                    patch = Path(name+".norm.json")
                    fold(Path(folder), patch)
                    board.HF = folder
                    extra["norm_sha256"] = hashlib.sha256(patch.read_bytes()).hexdigest()
                for k in (["long"] if bench else CASES):
                    row = board.trial(name, k, cases[k], 24 if bench else 1, not bench, native=True)
                    print(json.dumps(dict(trial=r, **extra, **row), ensure_ascii=False), file=log, flush=True)
                    print(name, k, row["sha256"] or len(row["ids"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["gptq", "awq", "awq_w", "bench"])
    main(parser.parse_args().name)
