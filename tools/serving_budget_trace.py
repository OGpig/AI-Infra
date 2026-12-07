"""Validate head tile reductions against sched_switch and per-core driver job windows."""
import argparse
from collections import defaultdict
import gzip
import json
import os
import re
import subprocess

from dualcore_analysis import overlaps, dur, parse


def capture(path):
    from stage_compare_board import trace
    from serving_budget_board import EXE, PKG
    with trace(path) as marker:
        subprocess.run(["sh","./rk3576-budget.sh","dedicated",EXE,"generate",PKG,
                        "--prompt","\u4f60\u597d","--steps","1","--greedy-head","tile"],
                       env=dict(os.environ,QWEN_TRACE_MARKER=str(marker)),check=True)


def analyze(path, plot=None):
    data, stats=parse(path)  # validates all 182 submissions against their own core IRQ
    stacks=defaultdict(list)
    switches=defaultdict(list)
    red=[]
    with gzip.open(path,"rt") as f:
        for line in f:
            m=re.search(r"-(\d+)\s+\[\d+\]\s+\S+\s+(\d+)\.(\d{6}): (.*)",line)
            if not m: continue
            tid,secs,us,msg=m.groups()
            t=int(secs)*1_000_000+int(us)
            if msg.startswith("tracing_mark_write: "):
                name=msg.split(": ",1)[1]
                if name=="end":
                    name,start=stacks[tid].pop()
                    if name=="head_reduce": red.append((tid,start,t))
                else:
                    stacks[tid].append((name,t))
            if msg.startswith("sched_switch:"):
                p,n=re.search(r"prev_pid=(\d+).*next_pid=(\d+)",msg).groups()
                switches[p].append((t,False))
                switches[n].append((t,True))
    assert len(red)==38
    cpu=[]
    for tid,a,b in red:
        active=a
        for t,enters in switches[tid]:
            if not a<t<b: continue
            if enters: active=t
            else:
                assert active is not None
                cpu.append((active,t))
                active=None
        if active is not None: cpu.append((active,b))
    merged=[]
    for a,b in sorted(data["jobs"][0]+data["jobs"][1]):
        if merged and a<=merged[-1][1]: merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else: merged.append((a,b))
    print(json.dumps(dict(head=stats["head"],reduce_cpu_us=dur(cpu),
                          reduce_cpu_in_driver_window_us=dur(overlaps(cpu,merged))),indent=2))
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a,b=data["head"][0]
        fig,ax=plt.subplots(figsize=(11,2.4))
        for y,(seq,color) in enumerate([(data["jobs"][1],"#177c93"),(data["jobs"][0],"#ce6b22"),(cpu,"#448349")]):
            ax.broken_barh([((x-a)/1000,(z-x)/1000) for x,z in overlaps(seq,[(a,b)])],
                           (y-.27,.54),facecolors=color)
        ax.set(yticks=[0,1,2],yticklabels=["NPU 1","NPU 0","CPU reduction"],
               xlabel="Milliseconds since vocabulary head start",xlim=(0,(b-a)/1000),
               title="RK3576 greedy head: scheduled CPU reduction and driver submit-to-IRQ windows")
        fig.tight_layout()
        fig.savefig(plot,dpi=150)
        plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["capture","analyze"])
    ap.add_argument("path")
    ap.add_argument("--plot",help="optional host-side PNG of the head window")
    a=ap.parse_args()
    if a.action=="capture": capture(a.path)
    else: analyze(a.path,a.plot)
