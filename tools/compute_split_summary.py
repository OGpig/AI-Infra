"""Rebuild the report medians and first-layer CPU/NPU timeline from the saved board files."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
from statistics import median
from compute_split_trace import analyze


def summarize(path):
    groups=defaultdict(list)
    for line in path.read_text().splitlines():
        r=json.loads(line);groups[r.get("load",r["mode"])].append(r)
    fields=["ttft_ms","cpu_cores","attn_ms","silu_region_ms","mlp_ms","hwm_kib","majfaults",
            "ipc","cycles","instructions","l2_refill","run_fraction","background_logical_GBs"]
    return {k:dict(n=len(rows),**{f:round(median(r[f] for r in rows),4) for f in fields if f in rows[0]})
            for k,rows in groups.items()}


def plot(data,trace,root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"width_ratios":[1.2,1]})
    modes=[("0:0","Baseline"),("1:0","1"),("2:0","2"),("4:0","4"),("8:0","8"),("4:0:big","4 big")]
    x=np.arange(len(modes)); labels=[p[1] for p in modes]
    for tag,label,color in [("short","30 IDs","#29744c"),("long","229 IDs","#266791")]:
        vals=[data[tag][m]["ttft_ms"]/data[tag]["0:0"]["ttft_ms"] for m,_ in modes]
        ax.plot(x,vals,marker="o",color=color,label=label)
    ax.set_xticks(x,labels);ax.set_ylim(0,None);ax.set_ylabel("TTFT / same-input baseline")
    ax.set_title("Thread scaling, pipeline off");ax.set_xlabel("CPU compute threads (baseline = old kernels)")
    ax.legend(frameon=False)
    row=trace["layers"][0]
    for y,ranges,c in [(1,row["gate_cpu"],"#29744c"),(0,[row["up_window"]],"#d28b24")]:
        bx.broken_barh([(a/1000,(b-a)/1000) for a,b in ranges],(y-.2,.4),facecolors=c)
    bx.set_yticks([1,0],["CPU gate read","NPU up job"])
    bx.set_xlim(0,row["pair_us"]/1000);bx.set_ylim(-.6,1.6);bx.set_xlabel("Time in layer 1 gate/up pair (ms)")
    bx.set_title(f'Pipeline on: measured overlap {row["overlap_us"]} µs')
    for axis in (ax,bx):
        axis.spines[["right","top"]].set_visible(False);axis.grid(axis="x",alpha=.12)
    fig.tight_layout();fig.savefig(root/"compute-split.png",dpi=145);plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("root",type=Path);root=ap.parse_args().root
    d={n:summarize(root/(n+".jsonl")) for n in ("short","long","fixed","pressure","pmu","npu-short","npu-long") if (root/(n+".jsonl")).exists()}
    if (root/"pipeline.trace.gz").exists():
        tr=analyze(root/"pipeline.trace.gz")
        d["pipeline"]={k:v for k,v in tr.items() if k!="layers"}
        if "short" in d: plot(d,tr,root)
    (root/"summary.json").write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print(json.dumps(d,indent=2))
