"""Capture and analyze only gate readback vs. its matching up-projection driver window."""
import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import re


def analyze(path):
    stacks=defaultdict(list); spans=defaultdict(list); switches=defaultdict(list)
    submits=[]; irq=[]
    for line in gzip.open(path,"rt"):
        m=re.search(r"-(\d+)\s+\[\d+\]\s+\S+\s+(\d+)\.(\d{6}): (.*)",line)
        if not m: continue
        tid,sec,us,msg=m.groups(); t=int(sec)*1000000+int(us)
        if msg.startswith("tracing_mark_write: "):
            name=msg.split(": ",1)[1]
            if name=="end":
                name,lo=stacks[tid].pop(); spans[name].append((lo,t,tid))
            else: stacks[tid].append((name,t))
        elif msg.startswith("sched_switch:"):
            p,n=re.search(r"prev_pid=(\d+).*next_pid=(\d+)",msg).groups()
            switches[p].append((t,False));switches[n].append((t,True))
        elif msg.startswith("rknpu_job_schedule "): submits.append((t,tid))
        elif msg.startswith("rknpu_core0_irq_handler "): irq.append(t)
    assert not any(stacks.values())
    rows=[]
    for start,end,_ in spans["pair"]:
        (a,b,worker),=[s for s in spans["gate_read"] if start<=s[0]<=s[1]<=end]
        (c,d,main),=[s for s in spans["up_submit"] if start<=s[0]<=s[1]<=end]
        assert main!=worker
        (lo,hi,_),=[s for s in spans["run0"] if s[2]==main and c<=s[0]<=s[1]<=d]
        launch,=[t for t,p in submits if p==main and lo<=t<=hi]
        done,=[t for t in irq if launch<=t<=hi]
        # Both marker boundaries were written by the worker while scheduled.
        active=a; cpu=[]
        for t,enters in switches[worker]:
            if not a<t<b: continue
            if enters: active=t
            else:
                assert active is not None
                cpu.append((active,t)); active=None
        if active is not None: cpu.append((active,b))
        overlap=sum(max(0,min(y,done)-max(x,launch)) for x,y in cpu)
        rows.append(dict(pair_us=end-start,up_job_us=done-launch,gate_oncpu_us=sum(y-x for x,y in cpu),
                         overlap_us=overlap,up_window=[launch-start,done-start],
                         gate_cpu=[[x-start,y-start] for x,y in cpu]))
    assert len(rows)==24
    return dict(layers=rows,overlap_us=sum(r["overlap_us"] for r in rows),
                intersecting_layers=sum(r["overlap_us"]>0 for r in rows),
                up_job_us=sum(r["up_job_us"] for r in rows))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("kind",choices=("capture","analyze"));ap.add_argument("trace")
    args=ap.parse_args()
    if args.kind=="capture":
        import subprocess
        import dualcore_board as dc
        from compute_split_board import config
        dc.EXE="./qwen-compute"; os.environ.update(config("4:1"))
        ids=json.loads(subprocess.check_output([dc.EXE,"tokenize",dc.PKG,"--prompt","你好"]))["ids"]
        dc.trace("hybrid:1",ids,args.trace,sched_comm="qwen-compute")
    else:
        print(json.dumps(analyze(args.trace),indent=2))
