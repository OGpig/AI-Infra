#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RK3576: 同一批输入 ID，对比直连 W4A8（当前/最新）与 rkllm 三档。

用法（板端）：
  python3 compare_direct_rkllm.py --ids IDS --steps 16 --rounds 2 --out compare.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

IDS = None
PROGRAMS = {
    "direct": dict(cwd="/userdata/ai-infra/research/direct-matmul-dec06/cpp",
                   argv=["./qwen-run", "generate", "pkg9"]),
    "latest": dict(cwd="/userdata/ai-infra/research/serving-budget-dec07",
                   argv=["./budget-run", "generate", "../direct-matmul-dec06/cpp/pkg9",
                         "--greedy-head", "tile"]),
    "rk_fp16": dict(cwd="/userdata/ai-infra/research/ttft-dec07",
                    argv=["./rk", "--model", "/userdata/ai-infra/models/qwen2.5-0.5b_fp16.rkllm"]),
    "rk_w8a8": dict(cwd="/userdata/ai-infra/research/ttft-dec07",
                    argv=["./rk", "--model", "/userdata/ai-infra/models/qwen2.5-0.5b_w8a8.rkllm"]),
    "rk_w4a16": dict(cwd="/userdata/ai-infra/research/ttft-dec07",
                     argv=["./rk", "--model", "/userdata/ai-infra/models/qwen2.5-0.5b_w4a16.rkllm"]),
}


def sample(pid):
    def rd(p):
        try:
            return Path(p).read_text()
        except Exception:
            return ""
    status = rd(f"/proc/{pid}/status")
    rss = re.search(r"^VmRSS:\s+(\d+)", status, re.M)
    hwm = re.search(r"^VmHWM:\s+(\d+)", status, re.M)
    npu = [int(x) for x in re.findall(r"(\d+)\s*%", rd("/sys/kernel/debug/rknpu/load"))]
    temp = rd("/sys/class/thermal/thermal_zone0/temp").strip()
    return dict(ns=time.monotonic_ns(), rss=int(rss[1]) if rss else -1,
                hwm=int(hwm[1]) if hwm else -1, npu=npu,
                temp=int(temp) / 1000 if temp.isdigit() else -1)


def run(name, steps, idx):
    cfg = PROGRAMS[name]
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/out.json"
        if name.startswith("rk_"):
            argv = cfg["argv"] + ["--ids", IDS, "--prompt-tokens", "36",
                                  "--max-new-tokens", str(steps), "--no-warmup", "--out", out]
        else:
            argv = cfg["argv"] + ["--ids", IDS, "--steps", str(steps), "--out", out]
        env = dict(os.environ)
        env.pop("QWEN_PROFILE", None)
        t0 = time.monotonic_ns()
        with open(f"{tmp}/stdout", "w") as so, open(f"{tmp}/stderr", "w") as se:
            p = subprocess.Popen(argv, cwd=cfg["cwd"], stdout=so, stderr=se, env=env)
            samples = []
            while p.poll() is None:
                try:
                    samples.append(sample(p.pid))
                except Exception:
                    pass
                time.sleep(0.02)
        wall = (time.monotonic_ns() - t0) / 1e6
        if p.returncode:
            raise RuntimeError(name + " " + Path(f"{tmp}/stderr").read_text()[-600:])
        payload = json.loads(Path(out).read_text())
    inside = samples[2:] if len(samples) > 4 else samples
    row = dict(name=name, round=idx, steps=steps, wall_ms=wall, argv=argv,
               text=payload.get("text", payload.get("output_text")),
               generated=payload.get("generated", payload.get("generated_tokens")),
               program_s=payload.get("seconds"),
               ttft_ms=payload.get("ttft_ms"),
               decode_tok_s=payload.get("decode_tok_s"),
               rss_mib=max((s["rss"] for s in inside), default=-1) / 1024,
               hwm_mib=max((s["hwm"] for s in inside), default=-1) / 1024,
               npu_avg=sum(sum(s["npu"]) / max(len(s["npu"]), 1) for s in inside) / max(len(inside), 1),
               temp_c=max((s["temp"] for s in inside), default=-1),
               samples=len(samples))
    if "mem_kb" in payload:
        row["rk_rss_after_load_mib"] = payload["mem_kb"]["rss_after_load"] / 1024
        row["rk_hwm_peak_mib"] = payload["mem_kb"]["hwm_peak"] / 1024
        row["rk_model_bytes"] = payload["model_bytes"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global IDS
    IDS = a.ids
    names = list(PROGRAMS)
    with open(a.out, "x", encoding="utf-8") as f:
        for r in range(a.rounds):
            order = names[r % len(names):] + names[:r % len(names)]
            for name in order:
                row = run(name, a.steps, r)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{r} {name:9s} wall={row['wall_ms']:.0f}ms "
                      f"ttft={row['ttft_ms']} decode={row['decode_tok_s']} "
                      f"rss={row['rss_mib']:.0f}MiB hwm={row['hwm_mib']:.0f}MiB "
                      f"text={row['text']!r}", flush=True)


if __name__ == "__main__":
    main()
