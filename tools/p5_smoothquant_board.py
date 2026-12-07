#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5 SmoothQuant：同输入对比 pkg9（基线 W4A8）与 pkg_sq（平滑后 W4A8）。"""
import json, os, subprocess, tempfile, time
from pathlib import Path

CWD = "/userdata/ai-infra/research/direct-matmul-dec06/cpp"
CASES = {
    "edge": "151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,14880,11622,75108,100908,100157,106655,100768,151645,198,151644,77091,198",
    "cloud": "151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,104136,100158,106582,107692,151645,198,151644,77091,198",
    "poem": "151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,61443,108462,101888,109127,9370,99534,100045,151645,198,151644,77091,198",
}


def run(pkg, ids, steps=24):
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/r.json"
        env = dict(os.environ)
        env.pop("QWEN_ACT_CLIP", None)
        t0 = time.monotonic()
        p = subprocess.run(["./qwen-run", "generate", pkg, "--ids", ids,
                            "--steps", str(steps), "--out", out],
                           cwd=CWD, env=env, capture_output=True, text=True)
        wall = time.monotonic() - t0
        if p.returncode:
            raise RuntimeError(p.stderr[-800:])
        d = json.loads(Path(out).read_text())
    return d["text"], d["seconds"], wall


if __name__ == "__main__":
    for name, ids in CASES.items():
        for pkg in ["pkg9", "pkg_sq_attn", "pkg_sq_mlp"]:
            text, sec, wall = run(pkg, ids)
            print(f"{name:6s} {pkg:7s} {sec:6.3f}s  {text!r}")
