"""Rebuild phase medians and verify the ID and hidden-state claims."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


def read(file):
    return [json.loads(x) for x in file.read_text(encoding="utf8").splitlines()]


def measure(row):
    main, ready, *tokens = row["marks"]
    assert [int(m[0].split("_")[1]) for m in tokens] == row["ids"]
    first, last = tokens[0], tokens[-1]
    def dt(x,y):
        return (y[1]-x[1])/1e6
    intervals = [dt(x,y) for x,y in zip(tokens,tokens[1:])]
    tpot = mean(intervals)
    result = dict(tpot=tpot, tps=1000/tpot, p95=sorted(intervals)[math.ceil(.95*len(intervals))-1],
                  init=dt(main,ready),ttft=dt(ready,first),start_first=(first[1]-row["launch"])/1e6,
                  start_last=(last[1]-row["launch"])/1e6,ready_last=dt(ready,last),
                  cpu_ms_token=(last[2]-first[2])/len(intervals),hwm=last[3]/1024,
                  available_min=min(s[2] for s in row["samples"])/1024)
    for k,x,y in [("load",main,ready),("pf",ready,first),("dec",first,last)]:
        samples = [s for s in row["samples"] if x[1]<=s[0]<y[1]]
        result[k+"_cpu"] = (y[2]-x[2])/dt(x,y)
        result[k+"_rss"] = max(s[1] for s in samples)/1024
        for core in (0,1):
            result[k+"_npu"+str(core)] = mean(s[3+core] for s in samples)
    return result


def group(rows, cases):
    groups = defaultdict(list)
    for r in rows:
        assert ",".join(map(str,cases[r["case"]])) in r["argv"]
        groups[r["case"]+":"+r["name"]].append(measure(r))
    result={}
    for key, batch in groups.items():
        med={m:round(median(r[m] for r in batch),3) for m in batch[0]}
        for m in ("ttft","tpot","start_first"):
            med[m+"_range"]=[round(f(r[m] for r in batch),3) for f in [min,max]]
        result[key]=med
    return result


def main(root):
    cases=json.loads((root/"cases.json").read_text(encoding="utf8"))
    out={}
    examples=json.loads((root/"examples.json").read_text(encoding="utf8"))
    for name in ("bench","sweep","final","native","primary","affinity","split","comparison"):
        if not (root/(name+".jsonl")).exists(): continue
        rows=read(root/(name+".jsonl"))
        if name in ("primary","final","comparison"):
            # Earlier PASSIVE-only recordings predate the native flag.
            assert len(rows)==24 and all(r.get("native", False) == (name!="final") for r in rows)
            variant="m64" if name=="comparison" else "dual"
            for c in ("short","long"):
                for n in (variant,"custom","rk8","fp16"):
                    runs=[r for r in rows if r["case"]==c and r["name"]==n]
                    expected=next(e["ids"] for e in examples if e["case"]==c and
                                  e["name"]==("custom" if n==variant else n))
                    assert sorted(r["trial"] for r in runs)==[0,1,2]
                    assert len(expected)==24 and all(r["ids"]==expected for r in runs)
                    if n in ("custom",variant):
                        assert all(any("topk -> 256" in l for l in r["log"]) for r in runs)
        out[name]=group(rows,cases)
    checks=read(root/"hidden.jsonl")+read(root/"dual-check.jsonl")+read(root/"split-check.jsonl")
    for c in ("wiki","zh"):
        hashes={}
        for row in checks:
            if row["case"]!=c: continue
            assert ",".join(map(str,cases[c])) in row["argv"] and row["sha256"]
            if row["name"] not in ("rk8","fp16"):
                hashes[row["name"]]=row["sha256"]
        assert set(hashes)=={"custom","opt","dual","m16","m32","m64"} and len(set(hashes.values()))==1
    score=json.loads((root/"score.json").read_text(encoding="utf8"))
    out["quality"]={}
    for n in ("custom","rk8","fp16","hf"):
        a=[score[k][n] for k in ("wiki","zh")]
        assert all(s["norm_diagnostic"]=="closer_to_post_norm" for s in a)
        count=sum(s["n"] for s in a)
        out["quality"][n]=dict(total=count,ppl=math.exp(sum(s["nll"] for s in a)/count),
            agreement=sum(s["top1_agreement_hf"]*s["n"] for s in a)/count,
            accuracy=sum(s["top1_accuracy"]*s["n"] for s in a)/count)
    (root/"summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out["quality"])
    for k,v in out["comparison"].items():
        print(k,*[round(v[m],2) for m in ("start_first","ttft","tpot","tps","ready_last",
            "hwm","dec_rss","pf_cpu","dec_cpu","pf_npu0","pf_npu1","dec_npu0","dec_npu1","cpu_ms_token")])


if __name__=="__main__":
    main(Path(sys.argv[1]))
