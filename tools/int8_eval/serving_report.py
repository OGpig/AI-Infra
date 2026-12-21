"""Recheck all board acquisitions and write per-round plus median serving metrics."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path("results/serving-lab")
FILES = {
    "batch64": ("m1", "m2", "m4"), "priority64": ("sweep", "fair", "strict"),
    "chunk16": ("fair",), "chunk32": ("fair",), "chunk64": ("fair",),
    "arrival32": ("single", "sweep", "fair", "strict"),
    "page64": ("p8", "p16", "p32", "p64"), "pool32": ("b16", "b24", "b32"),
    "cow64": ("none", "whole", "copy", "cow"), "tune32": ("m2", "m4"),
    "long64": ("m1", "m2", "m4"), "aligned64": ("p8", "p16", "p32", "p64"),
    "eos32": ("single", "sweep", "fair", "strict"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    with (ROOT / (name + ".jsonl")).open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(name, rows):
    with (ROOT / (name+".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows([{k: round(x, 4) if isinstance(x, float) else x
                           for k, x in r.items()} for r in rows])


def validate(r, reference):
    requests, batches = r["requests"], r["batches"]
    name = r["suite"]
    dynamic = name in ("arrival", "pool", "tune", "eos")
    require(len(requests) == (6 if dynamic else 4), "request count")
    n = n_input = forced = 0
    gaps, ttft, tpot, wait, e2e = [], [], [], [], []
    page = r["page"]
    require(0 < r["peak"] == r["allocated"] <= r["budget"], "pool high water")
    for i, q in enumerate(requests):
        expected = (16,8,12,8,12,8)[i] if dynamic else (128 if i==1 else 32) if name=="long" else 12
        arrival = (0,250,600,1100,1750,2400)[i] if dynamic else 0
        require(q["arrival"] == arrival and q["input"] == (103-12*(i%3) if dynamic else 103), "input")
        require(r["lcp"] == (63 if name in ("page","cow") else 64), "prefix length")
        hit = r["lcp"] if r["reuse"] in ("copy","cow") else r["lcp"]//page*page
        if i == 0 or r["reuse"] == "none":
            hit = 0
        require(q["hit"] == hit, "prefix hit")
        n_input += q["input"] - hit
        ts, ids = q["marks"], q["tokens"]
        if name == "eos":
            fixed = reference[r["lcp"], i, q["input"], expected][0]
            expected = next((j+1 for j,v in enumerate(fixed) if v in (151643,151645)), expected)
            require(ids == fixed[:expected], "EOS prefix mismatch")
        require(len(ts) == len(ids) == expected and arrival <= q["start"] < ts[0] < ts[-1] <= r["ms"],
                "arrival, output count or time bounds")
        require(all(a < b for a, b in zip(ts, ts[1:])), "time order")
        key = (r["lcp"], i, q["input"], expected)
        value = (ids, q["digest"])
        require(reference.setdefault(key,value) == value,
                f"token or hidden checksum mismatch in {name} {r['mode']} request {i}")
        n += len(ids)
        forced += next((len(ids)-1-k for k,t in enumerate(ids) if t in (151643,151645)),0)
        gaps.extend(b-a for a,b in zip(ts,ts[1:]))
        ttft.append(ts[0]-arrival)
        tpot.append((ts[-1]-ts[0])/(len(ts)-1))
        wait.append(q["start"]-arrival)
        e2e.append(ts[-1]-arrival)
    require(n_input == r["pre_rows"] and sum((i+1)*x for i,x in enumerate(batches)) == n-len(requests),
            "prefill or decode row accounting")
    require(r["decode_runs"] == 192*sum(batches) and r["runs"] == r["decode_runs"]+192*r["pre_calls"]
            and r["head_runs"] == 38*n, "NPU submission counts")
    require(r["decode_rows"] == 192*sum(m*x for m,x in zip((1,2,4,4),batches)), "M3 padding")
    return dict(requests=len(requests), outputs=n, forced_after_eos=forced, ms=r["ms"], tps=1000*n/r["ms"],
                avg_ttft=mean(ttft), last_ttft=max(ttft), avg_tpot=mean(tpot),
                p95_gap=sorted(gaps)[math.ceil(.95*len(gaps))-1], max_gap=max(gaps), mean_e2e=mean(e2e),
                avg_wait=mean(wait), max_wait=max(wait), kv_mib=r["peak"]*page*24/1024, peak_pages=r["peak"],
                max_live=r["max_live"], deferred_rounds=r["deferred"], pre_rows=n_input, pre_calls=r["pre_calls"],
                decode_ms=r["decode_trunk_ms"], head_ms=r["head_ms"], decode_runs=r["decode_runs"],
                head_runs=r["head_runs"], total_runs=r["runs"]+r["head_runs"], hardware_rows=r["rows"],
                m1=batches[0], m2=batches[1], m3=batches[2], m4=batches[3])


def main():
    results, raw, ref = [], [], {}
    for suite, modes in FILES.items():
        data = read(suite)
        repeats = 1 if suite == "long64" else 3
        require(len(data) == len(modes)*repeats, "missing run: "+suite)
        for mode in modes:
            part = [r for r in data if r["mode"] == mode]
            require(sorted(r["rep"] for r in part) == list(range(repeats)), "duplicate rep")
            stats = []
            for r in part:
                require(suite == r["suite"]+str(r["chunk"]), "suite mismatch")
                stats.append(validate(r,ref))
                raw.append(dict(suite=suite,mode=mode,rep=r["rep"],**stats[-1]))
            combined = {k:median(row[k] for row in stats) for k in stats[0]}
            results.append(dict(suite=suite,mode=mode,reps=repeats,**combined,
                                min_ms=min(row["ms"] for row in stats),max_ms=max(row["ms"] for row in stats)))
    ev = read("eviction32")
    require(len(ev)==18, "incomplete eviction set")
    eviction = []
    for trace in ("AAABCADEAF","AAABCBCBCB"):
        baseline = next(r for r in ev if r["trace"]==trace and r["policy"]=="none")["tokens"]
        for policy in ("none","lru","lfu"):
            group = [r for r in ev if r["trace"]==trace and r["policy"]==policy]
            require(sorted(r["rep"] for r in group)==[0,1,2], "eviction repetitions")
            # Independent recency/frequency replay with residency-local LFU.
            history = defaultdict(list)
            hits = evicts = 0
            for i,key in enumerate(trace):
                if policy == "none":
                    continue
                if key in history:
                    hits += 1
                elif len(history)==2:
                    victim = min(history,key=lambda k:(len(history[k]) if policy=="lfu" else 0,history[k][-1]))
                    del history[victim]
                    evicts += 1
                history[key].append(i)
            for r in group:
                require(r["tokens"] == baseline and len(baseline)==10 and r["hits"]==hits and
                        r["evictions"]==evicts and r["prefill_tokens"] == 360-32*hits, "eviction trace")
            eviction.append(dict(trace=trace,policy=policy,hits=hits,evictions=evicts,prefill=360-32*hits,
                                 ms=median(r["elapsed_ms"] for r in group),kv_mib=group[0]["peak_bytes"]/1048576))
    write("rounds",raw)
    write("summary",results)
    write("eviction",eviction)
    print(len(raw),"serving runs,",len(ev),"eviction traces,",
          sum(r["requests"] for r in raw)+180,"requests,",
          sum(r["outputs"] for r in raw)+180,"tokens,",
          sum(r["forced_after_eos"] for r in raw),"steps after EOS")


if __name__ == "__main__":
    main()
