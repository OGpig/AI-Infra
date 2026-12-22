"""Recompute RK3576 medians and check native KV output parity."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "results" / "resident-kv"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def model():
    data = []
    for name in ("speed", "long_model", "boundary"):
        data.extend(read(ROOT / (name + ".jsonl")))
    result = []
    for length in (103, 999, 1023, 4071):
        group = [r for r in data if r["length"] == length]
        modes = ["npu", "npu-resident"]
        if length in (103, 999):
            modes.append("npu-prefill")
        for mode in modes:
            runs = [r for r in group if r["mode"] == mode]
            assert sorted(r["rep"] for r in runs) == (list(range(3)) if len(modes)==3 else [0])
            for r in runs:
                assert r["command"].split("--ids ")[1] == group[0]["command"].split("--ids ")[1]
                assert len(r["tokens"]) == (24 if length==4071 else 12)
                if mode == "npu-resident":
                    assert r["tokens"] == group[0]["tokens"]
                    assert r["pre_rows"] == 48 * length
                    assert r["dec_rows"] == 48 * (len(r["tokens"])-1)
            row = dict(length=length, mode=mode, runs=len(runs))
            for key in ("ttft_ms","tpot_ms","pre_attn_ms","dec_attn_ms","pre_rows","dec_rows",
                        "dec_moved","dec_sync","active_bytes","allocated_bytes","maxrss_kib"):
                row[key] = round(median(r[key] for r in runs), 3)
            row["same_output_as_npu"] = all(r["tokens"] == group[0]["tokens"] for r in runs)
            result.append(row)
    save("summary.csv", result)


def kernels():
    with (ROOT / "long_final.csv").open() as f:
        data = list(csv.DictReader(f))
    rows = []
    for target in (128,1024,4096,8192,16384):
        batch = [x for x in data if int(x["target"]) == target]
        assert [int(x["length"]) for x in batch] == list(range(target-2, target+1))
        for x in batch:
            assert int(x["resident_rows"]) == 48 and int(x["repack_rows"]) == 48*int(x["length"])
            assert x["bitwise_equal"] == "1"
        row = dict(target=target)
        for key in ("cpu_ms","repack_ms","resident_ms","repack_pack_workers_ms",
                    "resident_pack_workers_ms","kv_bytes","resident_bytes"):
            row[key] = round(median(float(x[key]) for x in batch),3)
        row["speedup"] = round(row["repack_ms"] / row["resident_ms"],3)
        rows.append(row)
    save("long_summary.csv",rows)


def quality():
    manifest = ROOT.parent / "attention-npu" / "quality_neon" / "manifest.jsonl"
    ref = {r["case"]:r for r in read(manifest) if r["mode"]=="npu"}
    native = read(ROOT / "quality" / "manifest.jsonl")
    assert len(native)==len(ref)==10 and {x["case"] for x in native}==ref.keys()
    for x in native:
        peer=ref[x["case"]]
        assert x["mode"]=="npu-resident" and x["ids"]==peer["ids"]
        assert x["sha256"]==peer["sha256"], x["case"]
    print("All 10 hidden-state files match the NPU reference hashes.")


if __name__=="__main__":
    model()
    kernels()
    quality()
