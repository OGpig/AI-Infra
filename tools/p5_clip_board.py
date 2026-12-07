#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5: 扫描激活裁剪系数，输出同输入下的生成文本与耗时。"""
import json, os, subprocess, tempfile, time
from pathlib import Path

CWD = "/userdata/ai-infra/research/direct-matmul-dec06/cpp"
PKG = "pkg9"
IDS_CLOUD = "151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,104136,100158,106582,107692,151645,198,151644,77091,198"
IDS_POEM = "151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,61443,108462,101888,109127,9370,99534,100045,151645,198,151644,77091,198"


def run(clip, ids, steps=24):
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/r.json"
        env = dict(os.environ, QWEN_ACT_CLIP=str(clip))
        t0 = time.monotonic()
        p = subprocess.run(["./qwen-run", "generate", PKG, "--ids", ids,
                            "--steps", str(steps), "--out", out],
                           cwd=CWD, env=env, capture_output=True, text=True)
        wall = time.monotonic() - t0
        if p.returncode:
            raise RuntimeError(p.stderr[-500:])
        d = json.loads(Path(out).read_text())
    return d["text"], d["seconds"], wall


if __name__ == "__main__":
    for clip in [1.0, 0.85, 0.7, 0.5]:
        tc, sc, wc = run(clip, IDS_CLOUD)
        tp, sp, wp = run(clip, IDS_POEM)
        print(f"clip={clip:<4} cloud={tc!r} ({sc:.2f}s)")
        print(f"           poem ={tp!r} ({sp:.2f}s)")
