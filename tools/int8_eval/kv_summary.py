"""Summarize the board pressure test using EVAL wall time markers."""
import json
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parents[2] / "results"
trials = list(map(json.loads, (root / "kv-contention/trials.jsonl").read_text(encoding="utf8").splitlines()))
ref = next(r for r in map(json.loads, (root / "int8-mixed/bench.jsonl").read_text(encoding="utf8").splitlines())
           if r["name"] == "w60")
cases = ("idle", "hot", "stream")
assert len(trials)==9
print("round case TTFT_ms TPOT_ms CPU_cores copy_payload_GB/s cpu_kHz npu_Hz temp_C cpu_ops%")
groups = {k:[] for k in cases}
for row in trials:
    m = row["marks"]
    assert row["argv"] == ref["argv"] and [int(t[0][6:]) for t in m[2:]]==ref["ids"]
    log = "\n".join(row["log"])
    assert "KV_CAPACITY 126" in log and "topk -> 256" in log and "locked=1" in log
    a,b = m[2][1],m[-1][1]
    samples = [s for s in row["samples"] if a<=s[0]<=b]
    payload = 0.0
    for worker in row["copy_progress"]:
        # A worker reports every 256 MiB. Bracket decode with the nearest
        # surrounding samples rather than assuming an exact per-token rate.
        ticks = [(ns,size) for ns,size in worker if a<=ns<=b]
        if row["kind"] != "idle":
            ticks = [max(pt for pt in worker if pt[0]<a), *ticks,
                     min(pt for pt in worker if pt[0]>b)]
            assert len(ticks)>=2
            payload += (ticks[-1][1]-ticks[0][1])/(ticks[-1][0]-ticks[0][0])
    cpu_ops = float(re.search(r"CPU 算子.*\(\s*([\d.]+)%",log).group(1))
    vals = ((a-m[1][1])/1e6,(b-a)/23e6,(m[-1][2]-m[2][2])*1e6/(b-a),payload,
            median(s[1] for s in samples),median(s[2] for s in samples),max(s[3] for s in samples)/1000,cpu_ops)
    groups[row["kind"]].append((row["round"],vals))
    print(row["round"],row["kind"],*(round(x,3) for x in vals))
for case in cases:
    runs = sorted(groups[case])
    assert [r[0] for r in runs]==[0,1,2]
    print("median",case,*(round(median(col),3) for col in zip(*(v for _,v in runs))))
for case in cases[:-1]:
    print("stream vs",case,"paired TPOT delta (%)",
          [round(100*(s[1][1]/c[1][1]-1),2) for s,c in zip(sorted(groups["stream"]), sorted(groups[case]))])

lengths = root / "kv-contention/length.jsonl"
if lengths.exists():
    data = [json.loads(line) for line in lengths.read_text(encoding="utf8").splitlines()]
    for length in [103,999]:
        results = []
        for row in data:
            arg = row["argv"]
            if len(arg[arg.index("--ids")+1].split(","))!=length:
                continue
            m = row["marks"]
            assert len(m)==26 and any("topk -> 256" in s for s in row["log"])
            assert any(f"KV_CAPACITY {length+23}" in s for s in row["log"])
            wall = (m[-1][1]-m[2][1])/1e6
            cpu_ms=float(re.search(r"CPU 算子.*?\s([\d.]+) ms","\n".join(row["log"])).group(1))
            results.append([(m[2][1]-m[1][1])/1e6,wall/23,(m[-1][2]-m[2][2])/23,cpu_ms/23])
        print(length,"TTFT, TPOT, CPU ms/interval, CPU ops ms/step",results)
        assert len(results)==3
        print(length,"median",list(map(median,zip(*results))))
