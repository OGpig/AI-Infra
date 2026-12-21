"""Validate the four-request prefix-sharing experiment, then summarize by round."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def timeline(root, batches):
    # Use one observed run, not a synthetic timeline assembled from medians.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 466" width="940" height="466">',
           '<rect width="940" height="466" fill="white"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#173653">']
    def label(x, y, s, size=15, bold=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{s}</text>')
    label(24, 35, "共享相同的 64 个 token，四个用户各自要等多久？", 23, 700)
    label(24, 62, "RK3576  ·  第二轮实测  ·  所有请求在 0 秒到达", 15)
    label(625, 62, "大圆为首 token，小圆为后续输出", 15)
    groups = [batches[64, 1, m] for m in ("share_fcfs", "share_rr")]
    limit = 1 + int(max(r["token_ms"][-1] for group in groups for r in group)/1000)
    def px(t):
        return 114 + 780*t/(1000*limit)
    for i in range(limit+1):
        x = px(1000*i)
        svg.append(f'<path d="M{x} 106V416" stroke="#d9e4ed"/>')
        label(x-7, 445, f"{i} s")
    for j, group in enumerate(groups):
        y = 96 + 170*j
        name, color = [("先到先服务", "#2f63ac"), ("分块轮转", "#087865")][j]
        label(24, y, name, 17, 700)
        for r in group:
            yy = y+28+r["request"]*38
            label(37, yy+5, f'请求 {r["request"]+1}')
            times = r["token_ms"]
            svg.append(f'<path d="M114 {yy}H{px(times[-1]):.2f}" stroke="#ced9e1" stroke-width="2"/>')
            for k, t in enumerate(times):
                svg.append(f'<circle cx="{px(t):.2f}" cy="{yy}" r="{7 if not k else 4}" fill="{color}"/>')
    (root/"timeline.svg").write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf8")


def main():
    root = Path("results/paged-lab")
    raw = [json.loads(line) for line in (root / "raw.jsonl").read_text().splitlines()]
    batches = defaultdict(list)
    reference = {}
    for r in raw:
        key = r["lcp"], r["rep"], r["mode"]
        batches[key].append(r)
        if r["mode"] == "page_rr" and r["rep"] == 0:
            reference[r["lcp"], r["request"]] = r
    main_modes = ("flat_rr", "tight_rr", "page_rr", "share_rr", "page_fcfs", "share_fcfs")
    expected = {(64, rep, mode) for rep in range(3) for mode in main_modes}
    expected.update((n, 0, mode) for n in (0, 63, 65) for mode in ("page_rr", "share_rr"))
    check(set(batches) == expected, "missing/unexpected batches")
    results = defaultdict(list)
    for (lcp, rep, mode), batch in batches.items():
        check(sorted(r["request"] for r in batch) == list(range(4)), "missing request")
        check(len({(r["elapsed_ms"], r["peak_bytes"]) for r in batch}) == 1, "batch totals")
        first = batch[0]
        hit = min(lcp, 64) // 16 * 16 if mode.startswith("share") else 0
        for r in batch:
            i = r["request"]
            check(r["hit"] == (hit if i else 0) and r["computed"] + r["hit"] == 103, "reuse accounting")
            times = r["token_ms"]
            check(len(times) == len(r["tokens"]) == 8 and r["start_ms"] < times[0] and
                  all(a < b for a, b in zip(times, times[1:])) and times[-1] <= r["elapsed_ms"], "bad marks")
            ref = reference[lcp, i]
            check(r["tokens"] == ref["tokens"], f"greedy ID mismatch {mode}/{lcp}/{i}")
            check(r["hidden_checksum"] == ref["hidden_checksum"], f"hidden mismatch {mode}/{lcp}/{i}")
        slots = {"flat_rr": 4*230, "tight_rr": 4*110}.get(
            mode, 112 if mode.endswith("fcfs") else 4*112 - 3*hit)
        check(first["peak_bytes"] == slots*24576, "KV payload accounting")
        ticks = [r["token_ms"] for r in batch]
        elapsed = first["elapsed_ms"]
        results[lcp, mode].append(dict(
            kv_mib=first["peak_bytes"]/1048576,
            prefill_tokens=sum(r["computed"] for r in batch), reused=3*hit,
            mean_start_ms=mean(r["start_ms"] for r in batch),
            mean_ttft_ms=mean(t[0] for t in ticks), max_ttft_ms=max(t[0] for t in ticks),
            mean_tpot_ms=mean((t[-1]-t[0])/7 for t in ticks),
            max_gap_ms=max(b-a for t in ticks for a, b in zip(t,t[1:])),
            mean_finish_ms=mean(t[-1] for t in ticks), makespan_ms=elapsed, output_tps=32000/elapsed))
    summary = []
    for (lcp, mode), samples in results.items():
        row = dict(lcp=lcp, mode=mode, rounds=len(samples))
        row.update({k:round(median(s[k] for s in samples),4) for k in samples[0]})
        for k in ("min","max"):
            row[k+"_makespan_ms"] = (min if k=="min" else max)(s["makespan_ms"] for s in samples)
        summary.append(row)
    with (root / "summary.csv").open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(summary)
    timeline(root, batches)
    print(f"PASS: {len(batches)} batches, {len(raw)} requests, {8*len(raw)} output IDs")


if __name__ == "__main__":
    main()
