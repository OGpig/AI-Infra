"""Reconstruct instrumented CPU phases and conservative driver job windows (microseconds)."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re


def intersect(a, b):
    return [(max(i, k), min(j, l)) for i, j in a for k, l in b if max(i, k) < min(j, l)]


def duration(ranges):
    return sum(b-a for a, b in ranges)


def analyze(path):
    stack, spans, switches = defaultdict(list), defaultdict(list), defaultdict(list)
    submits, irqs = [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            hit = re.search(r"-(\d+)\s+\[\d+\]\s+\S+\s+(\d+)\.(\d{6}): (.*)", line)
            if not hit:
                continue
            tid, sec, usec, msg = hit.groups()
            t = int(sec)*1000000+int(usec)
            if msg.startswith("tracing_mark_write: "):
                name = msg.split(": ", 1)[1]
                if name == "end":
                    name, start = stack[tid].pop()
                    spans[name].append((start, t, tid))
                else:
                    stack[tid].append((name, t))
            elif msg.startswith("sched_switch:"):
                prev, nxt = re.search(r"prev_pid=(\d+).*next_pid=(\d+)", msg).groups()
                switches[prev].append((t, False))
                switches[nxt].append((t, True))
            elif msg.startswith("rknpu_job_schedule "):
                submits.append((t, tid))
            elif re.match(r"rknpu_core[01]_irq_handler ", msg):
                irqs.append(t)
    assert not any(stack.values()) and len(spans["prefill"]) == 1
    start, finish, main = spans["prefill"][0]
    def oncpu(a, b, tid):
        # Both boundaries are trace_marker writes performed by this very thread.
        active, out = a, []
        for when, entering in switches[tid]:
            if not a < when < b:
                continue
            if entering:
                active = when
            elif active is not None:
                out.append((active, when))
                active = None
        return out + ([(active, b)] if active is not None else [])
    jobs, calls = [], []
    for lo, hi, tid in spans["run"]:
        if not start <= lo < hi <= finish:
            continue
        q = [(t, p) for t, p in submits if lo <= t <= hi]
        irq = [t for t in irqs if lo <= t <= hi]
        # Never invent a device interval in the presence of ambiguous events.
        if len(q) == len(irq) == 1 and q[0][1] == tid and q[0][0] <= irq[0]:
            jobs.append((q[0][0], irq[0]))
        calls.append((lo, hi))
    pairs = []
    for lo, hi, tid in spans["gate_up"]:
        bounds = [(lo, hi)]
        selected = lambda key: [(a,b,p) for a,b,p in spans[key] if lo <= a <= b <= hi]
        gate = [(a,b) for a,b,_ in selected("gate")]
        gj = intersect(gate, jobs)
        member = intersect(jobs, bounds)
        assert len(gj) == 1 and len(member) == 2, (lo, gj, member)
        prep = selected("prep_up") or selected("stage_up")
        assert len(prep) == 1
        a,b,w = prep[0]
        prep_cpu = oncpu(a,b,w)
        ov = intersect(gj, prep_cpu)
        pairs.append(dict(bounds=bounds, main=oncpu(lo,hi,main), prep=prep_cpu, worker=w!=main,
                          jobs=member, gate_job=gj, api=intersect(calls,bounds),
                          overlap=ov, overlap_us=duration(ov)))
    return dict(prefill=(start,finish), main=oncpu(start,finish,main), jobs=jobs, calls=calls, pairs=pairs)


def summarize(d):
    pairs=d["pairs"]
    gate=sum(duration(p["gate_job"]) for p in pairs)
    prep=sum(duration(p["prep"]) for p in pairs)
    overlap=sum(p["overlap_us"] for p in pairs)
    gate_offcpu=gate-sum(duration(intersect(p["gate_job"],p["main"])) for p in pairs)
    prep_while_main_offcpu=overlap-sum(duration(intersect(p["overlap"],p["main"])) for p in pairs)
    span=d["prefill"][1]-d["prefill"][0]
    return dict(pairs=len(pairs), matched_jobs=len(d["jobs"]), host_calls=len(d["calls"]),
                prefill_us=span, all_job_us=duration(d["jobs"]), gate_job_us=gate,
                up_prep_oncpu_us=prep, intersect_us=overlap, nonzero_pairs=sum(p["overlap_us"]>0 for p in pairs),
                gate_main_offcpu_us=gate_offcpu, intersect_main_offcpu_us=prep_while_main_offcpu,
                pct_of_gate=round(100*overlap/gate,2), pct_of_prefill=round(100*overlap/span,3))


def plot(folder, data, layer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib import font_manager
    zh=any(f.name=="Microsoft YaHei" for f in font_manager.fontManager.ttflist)
    if zh: plt.rcParams["font.family"]="Microsoft YaHei"
    def tr(c,e): return c if zh else e
    fig,axes=plt.subplots(3,1,figsize=(11,6.7),sharex=True)
    colors=["#49759b","#00816b","#de9746","#793c82","#d6dce0"]
    names=[tr("主线程在核","Main on CPU"),tr("up 准备在核","Up prep on CPU"),tr("驱动作业窗口","Driver job window"),
           tr("准备与 gate 重叠","Prep / gate overlap"),tr("同步 API 窗口","Host RUN window")]
    xmax=0
    for ax,(mode,d) in zip(axes,data.items()):
        p=d["pairs"][layer]; base,end=p["bounds"][0]
        xmax=max(xmax,(end-base)/1000)
        def bars(intervals,row,color,h=.53):
            ax.broken_barh([((a-base)/1000,(b-a)/1000) for a,b in intervals],(row-h/2,h),
                           facecolors=color,edgecolors="none")
        bars(p["main"],2,colors[0]); bars(p["prep"],1,colors[1]); bars(p["api"],0,colors[4],.66)
        bars(p["jobs"],0,colors[2],.44); bars(p["overlap"],0,colors[3],.44)
        ax.set_yticks([2,1,0], [tr("主线程","Main CPU"),tr("up 准备","Up prep"),tr("NPU 作业","NPU job")])
        ax.set_ylim(-.55,2.55); ax.grid(axis="x",alpha=.2); ax.set_axisbelow(True)
        ax.set_title(f"{mode}    |    {tr('重叠','Overlap')} {p['overlap_us']} µs", loc="left",fontsize=11)
        ax.spines[["left","right","top"]].set_visible(False)
    axes[-1].set_xlim(0,xmax*1.02)
    axes[-1].set_xlabel(tr("自本层 gate/up 算子对开始的时间（ms）","Time since this gate/up pair began (ms)"))
    fig.suptitle(tr(f"RK3576 实测时空图  |  30 token · 第 {layer+1} 层",
                    f"RK3576 traces  |  30 tokens, layer {layer+1}"),x=.08,ha="left",fontsize=15)
    fig.legend([Patch(color=c) for c in colors],names,ncol=5,frameon=False,loc="upper left",
               bbox_to_anchor=(.07,.932))
    fig.subplots_adjust(left=.11,right=.97,top=.84,bottom=.1,hspace=.55)
    fig.savefig(folder/"timeline.png",dpi=145); plt.close(fig)

    d=data["overlap"]; t0,t1=d["prefill"]
    fig,ax=plt.subplots(figsize=(11,2.9))
    def track(intervals,y,color):
        ax.broken_barh([((a-t0)/1000,(b-a)/1000) for a,b in intervals],(y-.3,.6),facecolors=color)
    track(d["main"],2,colors[0])
    track([i for p in d["pairs"] for i in p["prep"]],1,colors[1])
    track(d["jobs"],0,colors[2])
    track([i for p in d["pairs"] for i in p["overlap"]],0,colors[3])
    ax.set_yticks([2,1,0],[tr("主线程在核","Main on CPU"),tr("up 准备在核","Up prep on CPU"),
                         tr("驱动作业窗口","Driver job window")])
    ax.set_xlim(0,(t1-t0)/1000); ax.set_ylim(-.6,2.65)
    ax.set_xlabel(tr("自 prefill 开始的时间（ms）","Time since prefill began (ms)"))
    ax.set_title(tr("整段 prefill  |  24 层 · 144 次作业 · 紫色为 gate 作业与准备的交集",
                    "Whole prefill  |  24 layers, 144 jobs; purple = gate/prep overlap"), loc="left")
    ax.spines[["left","right","top"]].set_visible(False)
    fig.tight_layout(); fig.savefig(folder/"prefill.png",dpi=145); plt.close(fig)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("folder",type=Path)
    ap.add_argument("--layer",type=int,default=1,help="one-based layer in the first chunk")
    args=ap.parse_args()
    data={m:analyze(args.folder/f"gate30-{m}.trace.gz") for m in ("serial","overlap","reuse")}
    summary={m:summarize(d) for m,d in data.items()}
    assert all(d["matched_jobs"]==d["host_calls"]==144 and d["pairs"]==24 for d in summary.values())
    assert summary["serial"]["intersect_us"]==summary["reuse"]["intersect_us"]==0
    print(json.dumps(summary,indent=2))
    (args.folder/"trace-summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    plot(args.folder,data,args.layer-1)
