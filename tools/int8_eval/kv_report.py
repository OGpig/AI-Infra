"""Audit board records and regenerate the KV ablation CSV. Python 3, standard library."""
import argparse
import csv
import json
from pathlib import Path
import shlex
from statistics import median


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate(row, inputs):
    name = row["mode"]
    fields = set(name.split("+"))
    marks = row["marks"]
    ids = row["tokens"]
    check(len(ids) == 24 and len(marks) == 25, f"{name}: non-comparable generation length")
    check([m[0] for m in marks] == ["ready"] + [f"token_{t}" for t in ids], "token mismatch")
    t = [int(m[1]) for m in marks]
    check(all(x < y for x, y in zip(t, t[1:])), "non-monotone marks")
    check(abs(row["ttft_ms"] - (t[1]-t[0])/1e6) < 1e-6, "bad TTFT")
    check(abs(row["tpot_ms"] - (t[-1]-t[1])/1e6/23) < 1e-6, "bad TPOT")
    slots = inputs + 23
    if "paged" in fields:
        slots = ((slots + 15)//16) * 16
    stride = 68 if "i8" in fields else 128 if "f16" in fields else 256
    check(row["kv_bytes"] == slots * 24 * 2 * 2 * stride, "bad allocation size")


def load(root):
    cases = json.loads((root.parent / "int8-mixed/cases.json").read_text(encoding="utf-8"))
    x = cases["long"]
    groups, refs = {}, {}
    for path in sorted(root.glob("*/raw.jsonl")):
        data = iter(rows(path))
        for rep, cmd in enumerate(rows(path.parent / "commands.jsonl")):
            argv = shlex.split(cmd["command"])
            ids = list(map(int, argv[argv.index("--ids")+1].split(",")))
            k = (len(ids)-len(x)) // 64
            check(k >= 0 and ids == x[:24]+x[24:88]*k+x[24:], "prompt mismatch")
            threads = int(argv[argv.index("--attention-threads")+1])
            plan = argv[argv.index("--kv-plan")+1].split(",")
            check(len(plan) == len(set(plan)), "duplicate modes in sweep")
            for mode in plan:
                row = next(data, None)
                check(row and (row["mode"], row["length"], row["threads"], row["rep"])
                      == (mode, len(ids), threads, rep), f"incomplete or mismatched {path}")
                validate(row, len(ids))
                if mode == "legacy":
                    check(refs.setdefault(len(ids), row["tokens"]) == row["tokens"],
                          "unstable reference")
                key = (path.parent.name, len(ids), threads, mode)
                groups.setdefault(key, []).append(row)
        check(next(data, None) is None, "unmatched row")
    check(groups, "empty result directory")
    return groups, refs


def summarize(groups, refs):
    for (suite, n, threads, mode), trials in groups.items():
        ref = refs[n]
        check(all(t["tokens"] == trials[0]["tokens"] for t in trials), "unstable greedy output")
        tokens = trials[0]["tokens"]
        diff = next((i for i, (x, y) in enumerate(zip(tokens, ref), 1) if x != y), 0)
        r = dict(suite=suite, length=n, attention_threads=threads, mode=mode, runs=len(trials),
                 kv_bytes=trials[0]["kv_bytes"], first_diff_1based_or_0=diff)
        for field in ("ttft_ms", "tpot_ms", "pre_attn_ms", "dec_attn_ms",
                      "pre_rope_write_ms", "dec_rope_write_ms", "pre_cpu_ms", "dec_cpu_ms"):
            values = [t[field] for t in trials]
            r[field] = round(median(values), 4)
            if field in ("ttft_ms", "tpot_ms"):
                r[field+"_min"] = round(min(values), 4)
                r[field+"_max"] = round(max(values), 4)
        yield r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/kv-ablate"))
    root = parser.parse_args().root
    result = list(summarize(*load(root)))
    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print("Verified", sum(r["runs"] for r in result), "requests in", len(result), "groups")
