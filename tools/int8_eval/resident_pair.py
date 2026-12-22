"""Serial, alternating RK3576 generation trials, one process per request."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex

from board import RK, sample_process
from kv_bench import BASE, CASES


def inputs(length):
    cases = json.loads(CASES.read_bytes())
    if length == len(cases["short"]):
        return cases["short"]
    x = cases["long"]
    extra = length - len(x)
    if extra < 0:
        raise ValueError(length)
    return x[:24] + (x[24:88] * ((extra + 63) // 64))[:extra] + x[24:]


def trial(mode, ids, steps, rep, context):
    csv = ",".join(map(str, ids))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMP_", "GOMP_"))}
    env["INT8_EVAL"] = "1"
    if mode == "resident":
        argv = BASE + ["--kv-mode", "gqa+neon+head+paged", "--attention-threads", "2",
                       "--attention", "npu-resident", "--ids", csv]
        argv[argv.index("--steps") + 1] = str(steps)
    else:
        env["EVAL_RK_CONTEXT"] = str(context)
        bind = ["taskset", "-c", "4-7"] if mode == "rk8-bound" else []
        argv = bind + ["./rk", RK["rk8"], csv, str(steps)]
    cmd = "INT8_EVAL=1 " + (f"EVAL_RK_CONTEXT={context} " if mode != "resident" else "") + shlex.join(argv)
    launch, samples, out, rc = sample_process(argv, env)
    marks = [[tag, int(ns), float(cpu), int(rss)] for tag, ns, cpu, rss in
             re.findall(r"EVAL (\S+) (\d+) ([\d.]+) (\d+)", out)]
    tokens = [int(m[0][6:]) for m in marks if m[0].startswith("token_")]
    log = [line for line in out.splitlines() if line and not line.startswith(
        ("EVAL", "[qwen_cpu] step", "[qwen_cpu] prefill "))]
    return dict(mode=mode, length=len(ids), steps=steps, rep=rep, context=context if mode != "resident" else None,
                command=cmd, launch=launch, marks=marks, tokens=tokens, samples=samples, rc=rc, log=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[37, 103, 999, 4071])
    parser.add_argument("--modes", nargs="+", choices=["resident", "rk8", "rk8-bound"],
                        default=["rk8", "resident"])
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--context", type=int, help="RKLLM context, default next power of two >= 512")
    args = parser.parse_args()
    if args.steps < 2 or args.rounds < 1:
        parser.error("need 2+ steps and 1+ rounds")
    with args.output.open("x", encoding="utf-8") as out:
        for length in args.lengths:
            ids = inputs(length)
            context = args.context or max(512, 1 << (length + args.steps - 1).bit_length())
            if context < len(ids) + args.steps:
                parser.error("context too small")
            for rep in range(args.rounds):
                for mode in (args.modes if rep % 2 == 0 else args.modes[::-1]):
                    row = trial(mode, ids, args.steps, rep, context)
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
                    m = row["marks"]
                    n = len(row["tokens"])
                    if row["rc"] or n < 2 or len(m) != n + 2 or m[1][0] != "ready":
                        raise RuntimeError(str(row["log"])[-1500:])
                    print(length, rep, mode, n, round((m[2][1]-m[1][1])/1e6, 2),
                          round((m[-1][1]-m[2][1])/1e6/(n-1), 2), m[-1][-1], flush=True)


if __name__ == "__main__":
    main()
