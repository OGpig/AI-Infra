"""Recompute the matched generation results. Default input is the committed board capture."""
import argparse
import csv
import json
from pathlib import Path
import re
import shlex
from statistics import mean, median

from attention_bench import expected_calls

ROOT = Path(__file__).resolve().parents[2] / "results" / "resident-vs-rk8"


def dataset(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def check(row):
    cmd = shlex.split(row["command"])
    ours = row["mode"] == "resident"
    n, length = row["steps"], row["length"]
    ids = [int(x) for x in cmd[cmd.index("--ids") + 1 if ours else -2].split(",")]
    log = "\n".join(row["log"])
    if len(ids) != length or row["rc"] or len(row["tokens"]) != n:
        raise ValueError("Incomplete input, callback error or early stop")
    marks = row["marks"]
    if ([m[0] for m in marks] != ["main", "ready"] + [f"token_{i}" for i in row["tokens"]]
            or not all(a[1] < b[1] for a, b in zip(marks, marks[1:]))):
        raise ValueError("Missing phase markers or timestamps out of order")
    if ours:
        calls = expected_calls(length, n)
        for term in ("BACKBONE mixed v3", "topk -> 256", "KV_MODE gqa+neon+head+paged",
                     f"NATIVE_KV pre_rows={length * 48} dec_rows={(n - 1) * 48} ",
                     f"ATTN_NPU qk={calls} pv={calls} "):
            if term not in log:
                raise ValueError(f"Missing {term}")
    elif (f"RK_RESULT ret=0 tokens={n} waiting=0 " not in log or row["context"] < length + n
          or f"EVAL_RK_CONTEXT={row['context']}" not in cmd):
        raise ValueError("Bad RKLLM callback count or context")
    return ids


def metrics(row):
    m = row["marks"]
    ready, first, last = m[1], m[2], m[-1]
    tp = [(b[1] - a[1]) / 1e6 for a, b in zip(m[2:], m[3:])]
    result = dict(init_ms=(ready[1]-row["launch"])/1e6,
                  ttft_ms=(first[1]-ready[1])/1e6, start_first_ms=(first[1]-row["launch"])/1e6,
                  tpot_ms=mean(tp), tok_s=1000/mean(tp), max_gap_ms=max(tp),
                  ready_last_ms=(last[1]-ready[1])/1e6, start_last_ms=(last[1]-row["launch"])/1e6,
                  peak_mib=last[3]/1024, min_avail_mib=min(s[2] for s in row["samples"])/1024)
    for phase, start, end in (("pre", ready, first), ("dec", first, last)):
        samples = [s for s in row["samples"] if start[1] <= s[0] < end[1]]
        if not samples:
            raise ValueError("No samples for " + phase)
        result[phase+"_cpu"] = (end[2]-start[2])*1e6/(end[1]-start[1])
        result[phase+"_rss_mib"] = max(s[1] for s in samples)/1024
        for i in [0, 1]:
            result[f"{phase}_npu{i}"] = mean(s[3+i] for s in samples)
    if row["mode"] == "resident":
        log = "\n".join(row["log"])
        kv = re.search(r"^KV_STATS (.+)$", log, re.M)[1].split()
        result["dec_attn_ms"] = float(kv[2])/len(tp)
        result["active_kv_mib"] = int(re.search(r" active_bytes=(\d+)", log)[1])/2**20
        result["dec_moved_mib"] = int(re.search(r" dec_moved=(\d+)", log)[1])/2**20
    else:
        result.update(dec_attn_ms="", active_kv_mib="", dec_moved_mib="")
    return result


def report(rows, directory, stem, modes, rounds):
    records, summary, prompts = [], [], {}
    for row in rows:
        ids = check(row)
        length = row["length"]
        if prompts.setdefault(length, ids) != ids:
            raise ValueError("Input IDs differ")
        records.append(dict(length=length, mode=row["mode"], rep=row["rep"], **metrics(row)))
    if len({r["steps"] for r in rows}) != 1 or len(rows) != len(modes)*len(prompts)*rounds:
        raise ValueError("Unmatched generation sizes or missing pairs")
    for length in sorted(prompts):
        for mode in modes:
            group = [r for r in records if r["length"] == length and r["mode"] == mode]
            if sorted(r["rep"] for r in group) != list(range(rounds)):
                raise ValueError(f"Missing runs for {length}, {mode}")
            outputs = {tuple(r["tokens"]) for r in rows if r["mode"] == mode and r["length"] == length}
            item = dict(length=length, mode=mode, runs=rounds, output_count=rows[0]["steps"],
                        distinct_outputs=len(outputs))
            for k in list(group[0])[3:]:
                item[k] = median(r[k] for r in group) if group[0][k] != "" else ""
            for k in ("ttft_ms", "tpot_ms", "start_first_ms"):
                item[k+"_min"] = min(r[k] for r in group)
                item[k+"_max"] = max(r[k] for r in group)
            summary.append(item)
            print(length, mode, *(round(item[k], 2) for k in
                  ("ttft_ms", "start_first_ms", "tpot_ms", "tok_s", "dec_cpu", "peak_mib")))
    save(directory / (stem+"runs.csv"), records)
    save(directory / (stem+"summary.csv"), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=ROOT / "pairs.jsonl")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--modes", nargs="+", default=["resident", "rk8"])
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    report(dataset(args.file), args.file.parent, args.prefix, args.modes, args.rounds)
