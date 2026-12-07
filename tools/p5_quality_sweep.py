#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5 质量扫描：多 prompt x 多包，输出 JSONL 供参考模型算条件 PPL。"""
import json, os, subprocess, tempfile
from pathlib import Path

CWD = "/userdata/ai-infra/research/direct-matmul-dec06/cpp"
PROMPTS = [
    "请用五句话介绍边缘计算。",
    "解释一下什么是云计算。",
    "写一首关于秋天的短诗。",
    "什么是机器学习？请举例说明。",
    "请列出三个提高睡眠质量的方法。",
    "用一句话解释什么是量子计算。",
    "介绍一下你的家乡。",
    "为什么天空是蓝色的？",
    "请给出三个学习编程的建议。",
    "解释一下什么是区块链。",
    "写一段关于数据质量的短文。",
    "总结延迟和吞吐量的区别。",
]
PKGS = ["pkg9", "pkg_sq_a015"]


def run(pkg, prompt, steps=32):
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/r.json"
        env = dict(os.environ)
        env.pop("QWEN_ACT_CLIP", None)
        p = subprocess.run(["./qwen-run", "generate", pkg, "--prompt", prompt,
                            "--steps", str(steps), "--out", out],
                           cwd=CWD, env=env, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-500:])
        d = json.loads(Path(out).read_text())
    return d["text"], d["generated"]


if __name__ == "__main__":
    out = Path("/userdata/ai-infra/results/p5_quality_final.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for prompt in PROMPTS:
            for pkg in PKGS:
                text, ids = run(pkg, prompt)
                row = dict(pkg=pkg, prompt=prompt, text=text, ids=ids)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(pkg, repr(text))
    print(out)
