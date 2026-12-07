"""Compare full float32 logits at every generated step on the board."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def check(exe, package, options, steps, scratch):
    prefix = str(Path(scratch) / "logits")
    raw = subprocess.check_output([exe, "generate", package, *options,
                                   "--steps", str(steps), "--dump", prefix])
    row = json.loads(raw)
    hashes = [hashlib.sha256(Path(f"{prefix}.step{i}.npy").read_bytes()).hexdigest()
              for i in range(len(row["generated"]))]
    return dict(generated=row["generated"], logits_sha256=hashes,
                kv_payload_bytes=row["kv_payload_bytes"], cached_positions=row["cached_positions"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", default="../direct-matmul-dec06/cpp/pkg9")
    ap.add_argument("--baseline", default="./base")
    ap.add_argument("--candidate", default="./service")
    args = ap.parse_args()
    full_ids = json.loads(subprocess.check_output(
        [args.baseline, "tokenize", args.package, "--prompt", "你好"]))["ids"]
    long_ids = full_ids[:24] + [108386, 3837] * 100 + full_ids[25:]
    cases = [("short", ["--prompt", "你好"], 4),
             ("single", ["--ids", "108386"], 2),
             ("tail", ["--ids", ",".join(["108386"] * 65)], 2),
             ("long", ["--ids", ",".join(map(str, long_ids))], 2)]
    for tag, options, steps in cases:
        rows = []
        for exe in [args.baseline, args.candidate]:
            with tempfile.TemporaryDirectory() as scratch:
                rows.append(check(exe, args.package, options, steps, scratch))
        if rows[0] != rows[1]:
            raise ValueError(f"{tag}: mismatch: {rows}")
        print(json.dumps(dict(case=tag, **rows[0])), flush=True)


if __name__ == "__main__":
    main()
