"""Recompute deployment trade-offs from the board's raw monotonic timestamps."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[f"{row['n']}:{row['mode']}"].append(row)
    out={}
    for k,g in groups.items():
        stats={field:median(r[field] for r in g) for field in
               ("ttft","tpot","prefill_cpu_ms","decode_cpu_ms","head_first_ms","hwm_mib")}
        stats["tpot_range"]=[min(r["tpot"] for r in g),max(r["tpot"] for r in g)]
        stats["trials"]=len(g)
        if "peers" in g[0]:
            for phase in ["prefill","decode"]:
                response=[]
                misses=count=0
                for r in g:
                    start=next(m[1] for m in r["marks"] if m[0]=="ready")
                    first,*rest=[m[1] for m in r["marks"] if m[0].startswith("token_")]
                    lo,hi=(start,first) if phase=="prefill" else (first,rest[-1])
                    vals=[]
                    for samples in r["peers"].values():
                        assert samples[0][0]-start<10_000_000 and rest[-1]-samples[-1][0]<=10_000_000
                        assert all(y[0]-x[0]==10_000_000 for x,y in zip(samples,samples[1:]))
                        vals.extend((b-a)/1e6 for a,b in samples if lo<=a<hi)
                    response.append(p95(vals))
                    misses+=sum(v>10 for v in vals)
                    count+=len(vals)
                stats[phase+"_peer"]=dict(p95_ms=median(response),misses=misses,jobs=count)
        out[k]=stats
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    root=ap.parse_args().folder
    totals={k:summarize(read(root/(k+".jsonl"))) for k in ["bench","colocate","spin"]}
    (root/"summary.json").write_text(json.dumps(totals,indent=2)+"\n")
