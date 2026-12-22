"""RK3576 full-model A/B test. Run alongside kv_bench.py in research/attention-npu."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from kv_bench import BASE, CASES, measure


def expected_calls(length, generated):
    # Two KV heads per layer, one QK and one PV for each 4096-token tile.
    pre = sum((min(start + 64, length) + 4095) // 4096 for start in range(0, length, 64))
    dec = sum((length + s + 4095) // 4096 for s in range(1, generated))
    return 24 * 2 * (pre + dec)


def run(mode, ids, steps, rep):
    argv = list(BASE)
    argv[argv.index("--steps") + 1] = str(steps)
    argv += ["--kv-mode", "gqa+neon+head+paged", "--attention-threads", "2",
             "--attention", mode, "--ids", ",".join(map(str, ids))]
    command = "INT8_EVAL=1 " + shlex.join(argv)
    proc = subprocess.run(argv, env=dict(os.environ, INT8_EVAL="1"), capture_output=True)
    err = proc.stderr.decode(errors="replace")
    if proc.returncode or "topk -> 256" not in err:
        raise RuntimeError(command + "\n" + err[-2000:])
    row = dict(mode=mode, length=len(ids), rep=rep, command=command, **measure(err))
    row["maxrss_kib"] = max(int(mark[3]) for mark in row["marks"])
    row["early_stop"] = len(row["tokens"]) < steps
    lines = re.findall(r"^ATTN_NPU (.+)$", err, re.M)
    if len(lines) != int(mode != "cpu"):
        raise ValueError("unexpected ATTN_NPU count\n" + err[-2000:])
    if lines:
        fields = dict(field.split("=", 1) for field in lines[0].split())
        row.update({k: int(fields[k]) for k in ("qk", "pv")})
        row.update({k: float(fields[k]) for k in ("pack_ms", "run_ms", "softmax_ms")})
        count = expected_calls(len(ids), 1 if mode == "npu-prefill" else len(row["tokens"]))
        if row["qk"] != count or row["pv"] != count:
            raise ValueError(f"expected {count} QK and PV calls, got {lines[0]}")
        native = re.search(r"^NATIVE_KV (.+)$", err, re.M)
        if native:
            for key, value in (field.split("=") for field in native[1].split()):
                row[key] = float(value) if key.endswith("_ms") else int(value)
        if mode == "npu-resident":
            if row["pre_rows"] != 48 * len(ids) or row["dec_rows"] != 48 * (len(row["tokens"])-1):
                raise ValueError("unexpected repacking during append")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL file")
    parser.add_argument("--lengths", type=int, nargs="+", default=[103, 999])
    parser.add_argument("--rounds", "--reps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--modes", nargs="+", choices=["cpu", "npu", "npu-prefill", "npu-resident"],
                        default=["cpu", "npu"])
    args = parser.parse_args()
    x = json.loads(CASES.read_bytes())["long"]
    if min(args.lengths) < len(x) or args.rounds < 1 or args.steps < 2:
        parser.error(f"need lengths >= {len(x)}, rounds >= 1, steps >= 2")
    with args.output.open("x") as out:
        for length in args.lengths:
            extra = length - len(x)
            ids = x[:24] + (x[24:88] * ((extra + 63) // 64))[:extra] + x[24:]
            for rep in range(args.rounds):
                for mode in (args.modes if rep % 2 == 0 else args.modes[::-1]):
                    row = run(mode, ids, args.steps, rep)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    print(length, rep, mode, *(round(row[k], 3) for k in
                          ("ttft_ms", "tpot_ms", "pre_attn_ms", "dec_attn_ms")),
                          row["maxrss_kib"], len(row["tokens"]), flush=True)


if __name__ == "__main__":
    main()
