"""Make a different checkpoint with identical architecture/tokenizer, without editing the source."""
import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("target", type=Path)
    a = ap.parse_args()
    a.target.mkdir(parents=True, exist_ok=False)
    for p in a.source.iterdir():
        if p.is_file() and p.name != "model.safetensors":
            shutil.copy2(p, a.target/p.name)
    target = a.target/"model.safetensors"
    shutil.copyfile(a.source/target.name, target)
    with target.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(n))
    bits = np.memmap(target, offset=8+n, dtype="<u2", mode="r+")
    changed = 0
    for k,t in meta.items():
        if k != "__metadata__":
            assert t["dtype"] == "BF16"
            lo, hi = t["data_offsets"]
            view = bits[lo//2:hi//2:257]
            view ^= np.uint16(0x8000)
            changed += view.size
    bits.flush()
    print("BF16 sign bits changed:", changed)


if __name__ == "__main__":
    main()
