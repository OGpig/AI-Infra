"""Compute per-core driver intervals; do not equate schedule-to-IRQ with PMU utilization."""
from collections import defaultdict
import argparse
import gzip
import json
from pathlib import Path
import re
from statistics import median


def overlaps(a,b):
    return [(max(x,s),min(y,t)) for x,y in a for s,t in b if max(x,s)<min(y,t)]


def dur(items):
    return sum(y-x for x,y in items)


def parse(path):
    stacks, spans, submissions, irqs = defaultdict(list), defaultdict(list), [], [[],[]]
    for line in gzip.open(path,"rt"):
        m=re.search(r"-(\d+)\s+\[\d+\]\s+\S+\s+(\d+)\.(\d{6}): (.*)",line)
        if not m: continue
        tid,secs,us,msg=m.groups(); t=int(secs)*1000000+int(us)
        if msg.startswith("tracing_mark_write: "):
            name=msg.split(": ",1)[1]
            if name=="end":
                name,lo=stacks[tid].pop()
                spans[name].append((lo,t,tid))
            else: stacks[tid].append((name,t))
        elif msg.startswith("rknpu_job_schedule "): submissions.append((t,tid))
        elif (irq:=re.match(r"rknpu_core([01])_irq_handler ",msg)): irqs[int(irq[1])].append(t)
    assert not any(stacks.values())
    jobs=[[],[]]
    for name,core in [("run",0),("run0",0),("run1",1)]:
        for lo,hi,tid in spans[name]:
            starts=[t for t,p in submissions if p==tid and lo<=t<=hi]
            ends=[t for t in irqs[core] if lo<=t<=hi]
            assert len(starts)==len(ends)==1 and starts[0]<=ends[0],(name,lo,hi,starts,ends)
            jobs[core].append((starts[0],ends[0]))
    assert sum(map(len,jobs))==len(submissions)==sum(map(len,irqs))==182
    for lane in jobs:
        lane.sort()
        assert all(y<=s for (_,y),(s,_) in zip(lane,lane[1:]))
    def intervals(name):return [(a,b) for a,b,_ in spans[name]]
    def metrics(frame):
        ts=[overlaps(j,frame) for j in jobs]
        both=dur(overlaps(*ts)); span=dur(frame)
        return dict(window_us=span,jobs=list(map(len,ts)),core_us=list(map(dur,ts)),
                    both_us=both,both_pct=round(100*both/span,2),
                    mean_core_occupancy_pct=round(50*sum(map(dur,ts))/span,2))
    return dict(jobs=jobs,pair=intervals("pair"),head=intervals("vocab_head"),
                scatter=intervals("scatter"),gather=intervals("gather")), {
                s:metrics(intervals(n)) for s,n in [("prefill","prefill"),("gate_up","pair"),("head","vocab_head")]}


def chart(root,datasets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(2,2,figsize=(11,4.7),sharex="col")
    for row,(label,d) in enumerate(datasets.items()):
        for col,kind in enumerate(["pair","head"]):
            ax=axes[row,col]; lo,hi=d[kind][0]
            for i,(track,c) in enumerate(zip([d["scatter"]+d["gather"],d["jobs"][0],d["jobs"][1]],
                                             ["#637387","#237b9b","#d98b29"])):
                ax.broken_barh([((a-lo)/1000,(b-a)/1000) for a,b in overlaps(track,[(lo,hi)])],
                               (2-i-.28,.56),facecolors=c)
            # Same time scale for a given column; white = no observed job, not proof of idle.
            ax.set_xlim(0,max((x[kind][0][1]-x[kind][0][0])/1000 for x in datasets.values())*1.03)
            ax.set_ylim(-.5,2.55); ax.grid(axis="x",alpha=.15)
            ax.set_yticks([2,1,0],["A/C pages","NPU 0","NPU 1"] if col==0 else ["","NPU 0","NPU 1"])
            ax.set_title(label+" | "+("Layer 1: gate + up" if col==0 else "Vocabulary head: 38 tiles"),fontsize=11)
            ax.spines[["top","right","left"]].set_visible(False)
            if row:ax.set_xlabel("Time from phase start (ms)")
    fig.suptitle("RK3576: dispatch to completion IRQ, 30 input tokens",fontweight="bold")
    fig.tight_layout(); fig.savefig(root/"cores.png",dpi=160); plt.close(fig)


def bench(path):
    rows=list(map(json.loads,path.read_text().splitlines()))
    out={}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        g=[r for r in rows if r["mode"]==mode]
        out[mode]={k:round(median(r[k] for r in g),3) for k in ["ttft_ms","math_ms","head_ms","after_first_ms","hwm_kib"]}
        out[mode]["rounds"]=len(g)
        out[mode]["range_ttft_ms"]=[round(v(r["ttft_ms"] for r in g),2) for v in [min,max]]
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("dir",type=Path)
    root=ap.parse_args().dir; traces={}; datasets={}
    for tag,mode in [("Serial","serial_1"),("Dual","dual_2")]:
        datasets[tag],traces[tag]=parse(root/f"trace-{mode}.gz")
    chart(root,datasets)
    summary={"trace":traces,"bench":{f.stem:bench(f) for f in sorted(root.glob("*bench*.jsonl"))}}
    print(json.dumps(summary,indent=2))
    (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
