"""Validate the matched RK3576 runs and report medians. No external packages."""
import csv
import json
from pathlib import Path
from statistics import median

from attention_bench import expected_calls

ROOT = Path(__file__).resolve().parents[2] / "results" / "attention-npu"


def save(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def performance():
    rows = []
    baseline = {}
    for path in ("speed", "neon"):
        raw = [json.loads(line) for line in (ROOT / (path + ".jsonl")).read_text().splitlines()]
        for length in (103, 999):
            for mode in (["cpu"] if path == "speed" else []) + ["npu", "npu-prefill"]:
                batch = [r for r in raw if r["length"] == length and r["mode"] == mode]
                assert sorted(r["rep"] for r in batch) == [0, 1, 2]
                if mode == "cpu":
                    baseline[length] = batch[0]
                ref = baseline[length]
                for r in batch:
                    assert r["command"].split("--ids ")[1] == ref["command"].split("--ids ")[1]
                    assert len(r["tokens"]) == 12 and not r["early_stop"]
                    assert r["kv_bytes"] == ref["kv_bytes"]
                    if mode != "cpu":
                        assert r["qk"] == r["pv"] == expected_calls(length, 12 if mode == "npu" else 1)
                row = dict(length=length, softmax=("cpu" if mode == "cpu" else
                           "scalar" if path == "speed" else "neon"), mode=mode)
                for key in ("ttft_ms", "tpot_ms", "pre_attn_ms", "dec_attn_ms",
                            "pre_cpu_ms", "dec_cpu_ms", "maxrss_kib", "pack_ms", "run_ms", "softmax_ms"):
                    row[key] = round(median(r[key] for r in batch), 3) if key in batch[0] else ""
                row["identical_to_first_cpu"] = sum(r["tokens"] == ref["tokens"] for r in batch)
                row["qk"] = batch[0].get("qk", 0)
                row["pv"] = batch[0].get("pv", 0)
                rows.append(row)
    save("summary.csv", sorted(rows, key=lambda r: r["length"]))


def kernels():
    with (ROOT / "long.csv").open() as f:
        raw = list(csv.DictReader(f))
    rows = []
    for length in (128, 1024, 4096, 8192, 16384):
        for m in (1, 64):
            batch = [r for r in raw if int(r["length"]) == length and int(r["m"]) == m]
            assert sorted(int(r["rep"]) for r in batch) == [0, 1, 2]
            row = dict(length=length, m=m, layers=int(batch[0]["layers"]))
            for key in ("cpu_ms", "npu_ms", "pack_workers_ms", "run_workers_ms", "softmax_workers_ms"):
                row[key] = round(median(float(r[key]) for r in batch), 3)
            row["speedup"] = round(row["cpu_ms"] / row["npu_ms"], 3)
            row["max_abs"] = max(float(r["max_abs"]) for r in batch)
            rows.append(row)
    save("long_summary.csv", rows)


if __name__ == "__main__":
    performance()
    kernels()
