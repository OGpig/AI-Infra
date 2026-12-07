"""Summarize untraced runs and plot phase-aligned observed scheduling, not inferred NPU spans."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"rk": "RKLLM", "custom": "Custom baseline", "opt": "Custom optimized"}
PHASES = ["Load", "Prefill", "Decode"]


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def bounds(row):
    return [row["marks"]["main"], row["marks"]["ready"], row["tokens"][0][1:], row["tokens"][-1][1:]]


def summarize(r):
    assert not r["waiting"], "inspect WAITING callbacks before interpreting TPOT"
    assert all(t[0] >= 0 for t in r["tokens"])
    b = bounds(r)
    t = [v[1] for v in r["tokens"]]
    out = dict(launch_ms=(t[0]-r["launch"])/1e6, tpot_ms=(t[-1]-t[0])/1e6/(len(t)-1),
               hwm_mib=b[-1][-1]/1024, tokens=len(t))
    for stage, a, z in zip(PHASES, b, b[1:]):
        samples = [s for s in r["samples"] if a[0] <= s[0] < z[0]]
        dt = (z[0]-a[0])/1e6
        out.update({stage + "_" + k: v for k, v in dict(ms=dt, cpu=(z[1]+z[2]-a[1]-a[2])/dt,
            rss=max(s[4] for s in samples)/1024, npu0=mean(s[1] for s in samples),
            npu1=mean(s[2] for s in samples), sectors=samples[-1][3]-samples[0][3],
            major=z[4]-a[4]).items()})
    if r["profile"]:
        out["attn_ms"] = float(re.search(r"attn=([.0-9]+)",r["profile"][0])[1])
    return out


def trace_rows(path, row):
    threads = {row["pid"]}
    active, spans, events = {}, [[] for _ in range(8)], [[], [], []]
    pattern = re.compile(r"-(\d+)\s+\[(\d+)\]\s+\S+\s+(\d+)\.(\d{6}): (.*)")
    with gzip.open(path, "rt") as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            tid, cpu, sec, us = map(int, m.groups()[:4])
            t, msg = sec*1000000 + us, m[5]
            if msg.startswith("sched_process_fork:") and tid in threads:
                threads.add(int(re.search(r"child_pid=(\d+)", msg)[1]))
            elif msg.startswith("sched_switch:"):
                prev, nxt = map(int, re.search(r"prev_pid=(\d+).*next_pid=(\d+)", msg).groups())
                if prev in threads:
                    start, end_tid = active.pop(cpu)
                    assert end_tid == prev
                    spans[cpu].append((start, t))
                if nxt in threads:
                    active[cpu] = t, nxt
            elif msg.startswith("rknpu_job_schedule ") and tid in threads:
                events[0].append(t)
            elif msg.startswith("rknpu_core0_irq_handler "):
                events[1].append(t)
            elif msg.startswith("rknpu_core1_irq_handler "):
                events[2].append(t)
    assert not active
    return spans, events


def scheduling(folder, rows):
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 8), sharex="col", squeeze=False)
    stats = {}
    for i, (log, r) in enumerate(rows):
        n = r["name"]
        spans, events = trace_rows(folder / f"{log}-{n}-229-{r['trial']}.gz", r)
        b = [m[0] / 1000 for m in bounds(r)]  # ftrace mono: microseconds
        stats[n] = {}
        for j, (a, z) in enumerate(zip(b, b[1:])):
            ax = axes[i, j]
            width = 5000
            edges = np.arange(a, z + width, width)
            edges[-1] = z
            duty = np.zeros((8, len(edges)-1))
            changes = []
            for core, intervals in enumerate(spans):
                for l, h in intervals:
                    l, h = max(l, a), min(h, z)
                    if l >= h:
                        continue
                    changes.extend(((l, 1), (h, -1)))
                    lo, hi = int((l-a)//width), min(int((h-a)//width)+1, len(edges)-1)
                    duty[core, lo:hi] += np.minimum(h, edges[lo+1:hi+1]) - np.maximum(l, edges[lo:hi])
            prev, active, parallel = a, 0, 0.
            for t, delta in sorted(changes):
                if active >= 2:
                    parallel += t-prev
                prev, active = t, active+delta
            counts = [[t for t in seq if a <= t < z] for seq in events]
            stats[n][PHASES[j]] = dict(cpu_by_core=(duty.sum(axis=1)/(z-a)).tolist(),
                parallel_pct=100*parallel/(z-a), submits_irq0_irq1=list(map(len, counts)))
            x = (edges-a)/1e6
            ax.pcolormesh(x, np.arange(9)-.5, duty/np.diff(edges), cmap="Greens", vmin=0, vmax=1,
                          shading="flat", rasterized=True)
            freq = np.array([np.histogram(ts, edges)[0] for ts in counts])
            ax.pcolormesh(x, np.arange(8,12)-.5, freq, cmap="Oranges", vmin=0, vmax=10,
                          shading="flat", rasterized=True)
            ax.axvline(x[-1], color="#44535a", lw=.8)
            if j == 2:
                for tok in r["tokens"][1:]:
                    ax.plot((tok[1]/1000-a)/1e6, 11, "|", color="#372774", ms=6, clip_on=False)
            ax.set_ylim(11.35,-.5)
            ax.set_yticks(range(11), [str(k) for k in range(8)] + ["submit","IRQ 0","IRQ 1"])
            ax.tick_params(axis="y", length=0, labelsize=7)
            if j == 0:
                ax.set_ylabel(NAMES[n], weight="bold")
            if i == 0:
                ax.set_title(PHASES[j], weight="bold")
            if i == len(rows)-1:
                ax.set_xlabel("Seconds from phase start")
    for j in range(3):
        longest = max((bounds(r)[j+1][0]-bounds(r)[j][0])/1e9 for _, r in rows)
        axes[0,j].set_xlim(0, longest*1.01)
    fig.suptitle("RK3576  |  CPU scheduling and NPU driver events  |  229 input IDs", fontsize=15)
    fig.text(.5,.92,"CPU 0-7: green = scheduled fraction (0-100%).   Submit / IRQ: orange = event count per 5 ms (0-10+), not busy time.   Purple ticks = tokens.",
             ha="center",fontsize=9)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(folder/"schedule.png", dpi=155)
    plt.close(fig)
    return stats


def resources(folder, rows):
    fig, axes = plt.subplots(3, len(rows), figsize=(14, 7), sharex="col", sharey="row")
    for col, (_, r) in enumerate(rows):
        b = np.array([m[0] for m in bounds(r)])
        data = np.array([s for s in r["samples"] if b[0] <= s[0] <= b[-1]])
        x = (data[:,0]-b[0])/1e9
        axes[0,col].plot(x[1:], np.diff(data[:,5])/r["hz"]/np.diff(x), color="#186456", lw=1)
        axes[1,col].plot(x, data[:,4]/1024, color="#6f5895", lw=1.3)
        for idx, color, style in ((1,"#ab4d06","-"), (2,"#1670a0","--")):
            axes[2,col].step(x, data[:,idx], where="mid", label=f"NPU {idx-1}", color=color, ls=style)
        axes[0,col].set_title(NAMES[r["name"]], weight="bold", pad=20)
        for idx, stage in enumerate(PHASES):
            loc = ((b[idx]+b[idx+1])/2-b[0])/1e9
            axes[0,col].text(loc,1.015,stage,transform=axes[0,col].get_xaxis_transform(),
                             fontsize=7,ha="center")
        for ax in axes[:,col]:
            for boundary in b[1:3]:
                ax.axvline((boundary-b[0])/1e9, color="#455560", ls=":", lw=1)
            ax.grid(axis="y", alpha=.2)
            ax.set_xlim(0,(b[-1]-b[0])/1e9)
        axes[2,col].set_xlabel("Seconds since main()")
    for ax,label in zip(axes[:,0], ["Process CPU (cores)", "Process RSS (MiB)", "Driver NPU load (%)"]):
        ax.set_ylabel(label)
    axes[2,0].legend(loc="upper left",fontsize=8)
    axes[2,0].set_ylim(-3,103)
    fig.suptitle("RK3576  |  Sampled resources  |  229 input IDs, 8 output tokens", fontsize=15)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(folder/"resources.png", dpi=155)
    plt.close(fig)


def token_zoom(folder, rows):
    fig,axes = plt.subplots(len(rows),1,figsize=(13,7),sharex=True)
    for ax,(log,r) in zip(axes,rows):
        spans, events = trace_rows(folder / f"{log}-{r['name']}-229-0.gz",r)
        a,z = [t[1]/1000 for t in r["tokens"][:2]]
        for k in range(4,8):
            bars = [((max(l,a)-a)/1000, (min(h,z)-max(l,a))/1000) for l,h in spans[k] if h>a and l<z]
            ax.broken_barh(bars,(k-0.35,.7),facecolors="#288758")
        for y,seq in enumerate(events,8):
            ts = [(t-a)/1000 for t in seq if a<=t<z]
            ax.vlines(ts,y-.37,y+.37,color=["#84613f","#d05b19","#166c91"][y-8],lw=.7)
        ax.axvline((z-a)/1000,color="#4d335a",ls="--",lw=.9)
        ax.set_xlim(left=0)
        ax.set_ylim(10.5,3.5)
        ax.set_yticks(range(4,11),["CPU 4","CPU 5","CPU 6","CPU 7","submit","IRQ 0","IRQ 1"])
        ax.set_title(NAMES[r["name"]],loc="left",fontsize=10)
        ax.grid(axis="x",alpha=.15)
    longest = max((r["tokens"][1][1]-r["tokens"][0][1])/1e6 for _,r in rows)
    axes[0].set_xlim(0,longest*1.01)
    axes[-1].set_xlabel("Milliseconds after first generated token (dashed line = second token)")
    fig.suptitle("One decode interval  |  Scheduled CPU slices and individual NPU driver events")
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(folder/"token-zoom.png",dpi=150)
    plt.close(fig)


def group_stats(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[(len(r["ids"]),r["name"])].append(summarize(r))
    return {f"{n}:{mode}": {k:dict(median=median(vals),lo=min(vals),hi=max(vals))
                for k in group[0] if (vals := [g[k] for g in group])}
             for (n,mode),group in groups.items()}


def main(folder):
    runs = read(folder/"final.jsonl")
    rows = [(p,r) for p in ("trace.jsonl","opt-trace.jsonl") for r in read(folder/p)]
    traces = scheduling(folder, rows)
    token_zoom(folder,rows)
    resources(folder, [("", next(r for r in runs if len(r["ids"])==229 and r["name"]==name and r["trial"]==1))
                       for name in NAMES])
    (folder/"summary.json").write_text(json.dumps(dict(bench=group_stats(runs),trace=traces,
        pair=group_stats(read(folder/"pair.jsonl")), warm_ab=group_stats(read(folder/"warm-ab.jsonl"))), indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    main(ap.parse_args().folder)
