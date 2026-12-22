"""Validate the RK3576 long-context trials and regenerate the CSVs (Python stdlib)."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median, mean

ROOT = Path("results/long-context")
LENGTHS = (128,256,512,1024,2048,4096,6144,8192)
LOADS = ("idle","hot4k","stream8m")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(suite):
    return [json.loads(line) for line in (ROOT / (suite + ".jsonl")).read_text(encoding="utf8").splitlines()]


def write(suite, items):
    with (ROOT / (suite+".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=items[0],lineterminator="\n")
        writer.writeheader()
        for record in items:
            writer.writerow({k:round(x,6) if isinstance(x,float) else x for k,x in record.items()})


def trials(samples, label):
    check(len(samples)==3 and sorted(s["rep"] for s in samples)==[0,1,2], label)
    return {k:median(s[k] for s in samples) for k in samples[0] if k!="rep"}


def model():
    groups=defaultdict(list)
    tokens={}
    data=read("model")
    for r in data:
        n,mode=r["length"],r["mode"]
        check(n in LENGTHS and mode in range(3) and len(r["tokens"])==6,"model shape")
        check(tokens.setdefault(n,r["tokens"])==r["tokens"],"different continuation")
        check(r["prefix_bytes"]==n*24576 and (r["load_bytes"]>0)==(mode!=0),"payload")
        for name,col in [("steps","step_ms"),("attention","att_ms")]:
            check(len(r[name])==5 and abs(mean(r[name])-r[col])<0.1, name)
        groups[n,mode].append(dict(rep=r["rep"],step_ms=r["step_ms"],att_ms=r["att_ms"],
            head_ms=r["head_ms"],other_ms=r["step_ms"]-r["att_ms"],
            worker_logical_gbs=r["load_bytes"]/(5e6*r["step_ms"]),
            kv_logical_gbs=(n+3)*24576/(1e6*r["att_ms"])))
    out=[]
    for n in LENGTHS:
        for i,load in enumerate(LOADS):
            x=trials(groups[n,i],(n,i))
            steps=[s["step_ms"] for s in groups[n,i]]
            out.append(dict(length=n,load=load,kv_mib=n*24576/1048576,**x,
                            att_pct=100*x["att_ms"]/x["step_ms"],min_ms=min(steps),max_ms=max(steps)))
    write("model",out)
    print(len(data),"model windows. Major faults:",sum(r["majflt"] for r in data))
    print("CPU, NPU, DDR clock samples:",set((r["cpu_khz"],r["npu_hz"],r["ddr_clk"]) for r in data))
    return out


def kernel():
    seen={}
    result=[]
    raw=[]
    for suite in ("kernel","high","low"):
        groups=defaultdict(list)
        expected=set()
        for mode in range(3 if suite=="kernel" else 1):
            if suite!="kernel":
                sizes=(128,8192,32768)
            elif mode:
                sizes=(128,2048,8192,32768)
            else:
                sizes=[128<<i for i in range(9)]
            for n in sizes:
                for g in (0,1,7):
                    for nt,hot in [(2,0),(2,1)]+([(1,0),(4,0)] if n in (128,8192,32768) else []):
                        expected.add((n,g,nt,hot,mode))
        for r in read(suite):
            raw.append(r)
            key=tuple(r[k] for k in ("length","group","threads","hot","mode"))
            n,g,nt,hot,mode=key
            check(seen.setdefault((n,g),r["checksum"])==r["checksum"],f"locality mismatch {key}")
            check(r["kv_bytes"]==n*4096*r["loops"] and (r["load_bytes"]>0)==(mode!=0),"kernel work")
            check(r["cpu_khz"]==(816000 if suite=="low" else 1608000),"clock")
            pmu=r["pmu"]
            check(len(pmu)==nt and all(p[5]>=p[6]>0 and p[0]>0 and p[1]>0 for p in pmu),f"PMU {key}")
            cycles,ins,l1,l2,bus=[sum(p[k]*p[5]/p[6] for p in pmu) for k in range(5)]
            mib=r["kv_bytes"]/1048576
            groups[key].append(dict(rep=r["rep"],ms=r["ns"]/1e6/r["loops"],
                kv_logical_gbs=r["kv_bytes"]/r["ns"],worker_logical_gbs=r["load_bytes"]/r["ns"],
                ipc=ins/cycles,cycles_mib=cycles/mib,ins_mib=ins/mib,
                l1_refills_mib=l1/mib,l2_refills_mib=l2/mib,bus_events_mib=bus/mib,
                l2_mpki=l2*1000/ins,min_duty=min(p[6]/p[5] for p in pmu)))
        check(set(groups)==expected,suite+" incomplete")
        for key,rows in sorted(groups.items()):
            n,g,nt,hot,mode=key
            stats=trials(rows,key)
            result.append(dict(suite=suite,length=n,group=g,threads=nt,view="hot16" if hot else "full",
                load=LOADS[mode],**stats,min_ms=min(v["ms"] for v in rows),max_ms=max(v["ms"] for v in rows)))
    write("kernel",result)
    print(len(raw),"kernel samples. DDR clock",set(r["ddr_clk"] for r in raw),
          "min PMU running fraction",min(p[6]/p[5] for r in raw for p in r["pmu"]))
    return result


def effects(rows):
    ix={(r["suite"],r["length"],r["group"],r["threads"],r["view"],r["load"]):r for r in rows}
    out=[]
    for n in (128,8192,32768):
        for g in (0,1,7):
            for t in (1,2,4):
                def val(s="kernel",view="full",load="idle",nt=t):
                    return ix[s,n,g,nt,view,load]["ms"]
                out.append(dict(length=n,group=g,threads=t,
                    freq_slowdown=val("low")/val("high"),
                    contention_pct=100*(val(load="stream8m")/val(load="hot4k")-1),
                    full_vs_hot16=val()/val(view="hot16") if t==2 else "",
                    speedup_vs_one=val(nt=1)/val()))
    write("effects",out)


def reuse():
    seen, buckets = {}, defaultdict(list)
    samples=read("reuse")
    check(len(samples)==300,"missing reuse records")
    for r in samples:
        n=r["length"]
        check(r["threads"]==2 and r["group"]==7 and r["cpu_khz"]==1608000,"reuse setup")
        check(seen.setdefault(n,r["checksum"])==r["checksum"],"changed attention output")
        check(all(x[5]==x[6]>0 for x in r["pmu"]),"invalid PMU")
        buckets[n,r["passes"],r["hot"],r["mode"]].append(r)
    out=[]
    for n in (128,512,2048,8192,32768):
        for p in (1,7):
            for hot in (0,1):
                for i,load in enumerate(LOADS):
                    rows=buckets[n,p,hot,i]
                    check(sorted(r["rep"] for r in rows)==list(range(5)),"missing repetition")
                    ms=[r["ns"]/r["loops"]/1e6 for r in rows]
                    vals=[median(sum(a[j] for a in r["pmu"])/r["loops"] for r in rows)
                          for j in range(5)]
                    out.append(dict(length=n,passes=p,view="hot16" if hot else "full",load=load,
                        ms=median(ms),min_ms=min(ms),max_ms=max(ms),ipc=vals[1]/vals[0],
                        logical_mib=p*n/256,cycles=vals[0],instructions=vals[1],l1_refill=vals[2],
                        l2_refill=vals[3],bus=vals[4],l2_mpki=1000*vals[3]/vals[1]))
    write("reuse",out)
    print(len(samples),"reuse samples; checksums match across all heads, views and pressure modes")


if __name__=="__main__":
    model()
    effects(kernel())
    reuse()
