"""Run from /userdata/ai-infra/research/kv-ablate on the RK3576. No Python dependencies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

CASES = Path("../int8-mixed/cases.json")
BASE = ("taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct --steps 24 "
        "--pack ../int8-mixed/w60.pack --bits 8 --mode npu-all --kbatch 64 --head-threads 4 "
        "--drop-pack-pages --reuse-workers --split-cores --threads 4 --decode-m1").split()
SWEEP = ("legacy,plain,gqa,neon,head,f16,i8,online,paged,gqa+neon,gqa+neon+head,"
         "gqa+neon+f16,gqa+neon+i8,gqa+neon+online,gqa+neon+paged")
QUALITY = "legacy,gqa,neon,gqa+neon,gqa+neon+online,gqa+neon+f16,gqa+neon+i8"


def log(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def run(ids, modes, threads, path, dump=None):
    argv = BASE + ["--attention-threads", str(threads), "--ids", ",".join(map(str, ids)),
                   "--kv-plan", ",".join(modes)]
    if dump:
        argv += ["--dump-hidden", str(dump)]
    log(path, {"command": "INT8_EVAL=1 " + shlex.join(argv)})
    p = subprocess.run(argv, env=dict(os.environ, INT8_EVAL="1"), capture_output=True)
    err = p.stderr.decode(errors="replace")
    if p.returncode or "topk -> 256" not in err:
        raise RuntimeError(err[-2000:])
    parts = err.split("KV_MODE ")[1:]
    if [x.splitlines()[0] for x in parts] != modes:
        raise ValueError("incomplete plan")
    return parts


def measure(part):
    marks = re.findall(r"^EVAL (ready|token_\d+) (\d+) ([0-9.]+) (\d+)", part, re.M)
    if len(marks) < 3 or marks[0][0] != "ready":
        raise ValueError(part[-1000:])
    t = [int(x[1]) for x in marks]
    cpu = [float(x[2]) for x in marks]
    tokens = [int(x[0][6:]) for x in marks[1:]]
    n = len(tokens) - 1
    memory, pa, da, pr, dr = re.search(r"^KV_STATS (.+)$", part, re.M)[1].split()
    return dict(ttft_ms=(t[1]-t[0])/1e6, tpot_ms=(t[-1]-t[1])/1e6/n,
                pre_attn_ms=float(pa), dec_attn_ms=float(da)/n,
                pre_rope_write_ms=float(pr), dec_rope_write_ms=float(dr)/n,
                pre_cpu_ms=cpu[1]-cpu[0], dec_cpu_ms=(cpu[-1]-cpu[1])/n,
                kv_bytes=int(memory), tokens=tokens, marks=marks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--modes")
    p.add_argument("--length", type=int, default=103)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--quality", action="store_true")
    args = p.parse_args()
    root = args.output
    root.mkdir()
    cases = json.loads(CASES.read_bytes())
    modes = (args.modes or (QUALITY if args.quality else SWEEP)).split(",")
    commands = root / "commands.jsonl"
    if args.quality:
        for key, ids in cases.items():
            if not key.startswith(("zh", "wiki")):
                continue
            run(ids, modes, args.threads, commands, root / key)
            for i, mode in enumerate(modes):
                file = root / f"{key}.{i}"
                raw = file.read_bytes()
                if len(raw) != 896 * 4 * len(ids):
                    raise RuntimeError(str(file))
                log(root / "manifest.jsonl", dict(mode=mode, case=key, ids=ids, file=file.name,
                                                  sha256=hashlib.sha256(raw).hexdigest()))
            print("dumped", key, flush=True)
        return
    x = cases["long"]
    extra = args.length - len(x)
    if extra < 0 or extra % 64 or args.rounds < 1:
        p.error("use length 103 + 64*k and positive rounds")
    ids = x[:24] + x[24:88] * (extra//64) + x[24:]
    for r in range(args.rounds):
        order = modes if r % 2 == 0 else modes[::-1]
        shift = (r//2 * (len(order)//2)) % len(order)
        order = order[shift:] + order[:shift]
        for mode, part in zip(order, run(ids, order, args.threads, commands)):
            row = dict(mode=mode, length=len(ids), threads=args.threads, rep=r, **measure(part))
            log(root / "raw.jsonl", row)
            print(r, mode, *(round(row[k], 3) for k in
                  ("ttft_ms", "tpot_ms", "pre_attn_ms", "dec_attn_ms")), len(row["tokens"]), flush=True)


if __name__ == "__main__":
    main()
