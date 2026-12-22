"""Collect matched CPU and NPU attention states on RK3576 for kv_score.py."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess


BASE = ("taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct "
        "--mode npu-all --kbatch 64 --decode-m1 --drop-pack-pages --reuse-workers "
        "--split-cores --threads 4 --head-threads 4 --attention-threads 2 --bits 8 "
        "--steps 24 --pack ../int8-mixed/w60.pack --kv-mode gqa+neon+head+paged").split()
CASES = Path("../int8-mixed/cases.json")


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(row), file=f)


def collect(root, key, ids, index, attention):
    file = root / f"{key}.{index}"
    argv = BASE + ["--ids", ",".join(map(str, ids)), "--attention", attention,
                   "--dump-hidden", str(file)]
    append(root / "commands.jsonl", {"command": "INT8_EVAL=1 " + shlex.join(argv)})
    proc = subprocess.run(argv, env=dict(os.environ, INT8_EVAL="1"), capture_output=True)
    err = proc.stderr.decode(errors="replace")
    if proc.returncode or "topk -> 256" not in err:
        raise RuntimeError(f"{attention}/{key} failed or embedding unlocked\n{err[-2000:]}")
    counters = re.findall(r"\bATTN_NPU qk=(\d+) pv=(\d+)\b", err)
    qk, pv = map(int, counters[-1]) if counters else (0, 0)
    # The quality prompts fit in a single history tile for each M64 chunk.
    # Every layer executes one pair of matmuls for each of two KV heads.
    expected = 24 * 2 * ((len(ids) + 63) // 64) if attention == "npu" else 0
    if (qk, pv) != (expected, expected):
        raise RuntimeError(f"{attention}/{key} got QK={qk} PV={pv}, expected {expected} each\n"
                           f"{err[-1000:]}")
    raw = file.read_bytes()
    if len(raw) != len(ids) * 896 * 4:
        raise ValueError(f"Wrong hidden-state size for {file}: {len(raw)} bytes")
    append(root / "manifest.jsonl",
           dict(mode="legacy" if attention == "cpu" else "npu", case=key, ids=ids,
                file=file.name, sha256=hashlib.sha256(raw).hexdigest(), qk=qk, pv=pv))
    print(key, attention, len(ids), qk, pv, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("quality"))
    root = parser.parse_args().output
    cases = json.loads(CASES.read_bytes())
    root.mkdir()
    for prefix in ("zh", "wiki"):
        for suffix in ("", "2", "3", "4", "5"):
            key = prefix + suffix
            for i, attention in enumerate(("cpu", "npu")):
                collect(root, key, cases[key], i, attention)


if __name__ == "__main__":
    main()
