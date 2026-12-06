#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/convert/hf2rkllm.py   [VM 执行, conda 环境 RKLLM-Toolkit]

HuggingFace 模型 -> RKLLM(.rkllm)，支持三档精度：
    fp16   : 不量化，权重 FP16（基线）
    w8a8   : 权重量化 8bit，激活 8bit（bias/RMSNorm 保持 FP16）
    w4a16  : 权重量化 4bit（group=128），激活 FP16

输出一份机器可读的 JSON 摘要（RESULT_JSON 行），供实验台账解析。

用法:
    conda activate RKLLM-Toolkit
    python scripts/convert/hf2rkllm.py \
        --model models/Qwen2.5-0.5B-Instruct \
        --out   build/rkllm/qwen2.5-0.5b_w8a8.rkllm \
        --dtype w8a8 --target rk3576 --npu-core 1
"""
import argparse
import hashlib
import json
import os
import sys
import time

DTYPE_CONFIG = {
    "fp16":  {"do_quantization": False, "quantized_dtype": None},
    "w8a8":  {"do_quantization": True,  "quantized_dtype": "w8a8"},
    "w4a16": {"do_quantization": True,  "quantized_dtype": "w4a16_g128"},
    "w4a16_g32": {"do_quantization": True, "quantized_dtype": "w4a16_g32"},
}


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp) and not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 模型目录")
    ap.add_argument("--out", required=True, help="输出 .rkllm 路径")
    ap.add_argument("--dtype", required=True, choices=list(DTYPE_CONFIG.keys()))
    ap.add_argument("--target", default="rk3576")
    ap.add_argument("--npu-core", type=int, default=1)
    ap.add_argument("--algorithm", default="normal", help="w4a16 可选 gdq")
    ap.add_argument("--opt-level", type=int, default=1)
    args = ap.parse_args()

    if not os.path.isdir(args.model):
        sys.exit(f"[ERROR] 模型目录不存在: {args.model}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    cfg = DTYPE_CONFIG[args.dtype]
    print(f"[VM  ] model    = {args.model}")
    print(f"[VM  ] dtype    = {args.dtype} -> {cfg}")
    print(f"[VM  ] target   = {args.target}, npu_core={args.npu_core}")

    from rkllm.api import RKLLM
    import importlib.metadata as md
    try:
        toolkit_ver = md.version("rkllm-toolkit")
    except Exception:
        toolkit_ver = "unknown"

    src_bytes = dir_size_bytes(args.model)
    t_load0 = time.time()
    llm = RKLLM()
    print("[VM  ] load_huggingface ...")
    ret = llm.load_huggingface(model=args.model)
    if ret != 0:
        sys.exit(f"[ERROR] load_huggingface 失败: {ret}")
    t_load = time.time() - t_load0

    t_build0 = time.time()
    print("[VM  ] build ...")
    kwargs = dict(
        do_quantization=cfg["do_quantization"],
        optimization_level=args.opt_level,
        target_platform=args.target,
        num_npu_core=args.npu_core,
    )
    if cfg["do_quantization"]:
        kwargs["quantized_dtype"] = cfg["quantized_dtype"]
        kwargs["quantized_algorithm"] = args.algorithm
    ret = llm.build(**kwargs)
    if ret != 0:
        sys.exit(f"[ERROR] build 失败: {ret}")
    t_build = time.time() - t_build0

    t_exp0 = time.time()
    print(f"[VM  ] export_rkllm -> {args.out}")
    ret = llm.export_rkllm(args.out)
    if ret != 0:
        sys.exit(f"[ERROR] export_rkllm 失败: {ret}")
    t_export = time.time() - t_exp0

    size = os.path.getsize(args.out)
    digest = sha256_of(args.out)
    summary = {
        "model": os.path.basename(args.model.rstrip("/")),
        "dtype": args.dtype,
        "quantized_dtype": cfg["quantized_dtype"],
        "target": args.target,
        "npu_core": args.npu_core,
        "toolkit": toolkit_ver,
        "src_bytes": src_bytes,
        "rkllm_bytes": size,
        "ratio_vs_fp16_source": round(size / src_bytes, 4),
        "load_s": round(t_load, 2),
        "build_s": round(t_build, 2),
        "export_s": round(t_export, 2),
        "sha256": digest,
        "file": args.out,
    }
    print("RESULT_JSON: " + json.dumps(summary, ensure_ascii=False))
    print(f"[VM  ] 完成 {args.out} : {size/1024/1024:.1f} MiB, build {t_build:.1f}s")


if __name__ == "__main__":
    main()
