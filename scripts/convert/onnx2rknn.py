#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/convert/onnx2rknn.py   [VM 执行, conda 环境 RKNN-Toolkit2]

把 ONNX 模型转换为 RK3576 可用的 .rknn（支持 FP16 / INT8 量化）。

用法（在虚拟机上）:
    conda activate RKNN-Toolkit2
    python scripts/convert/onnx2rknn.py \
        --onnx  models/xxx.onnx \
        --out   models/xxx.rknn \
        --dataset datasets/calib.txt \      # INT8 时必填，每行一个图片路径
        --target rk3576

    # 不做量化（FP16）
    python scripts/convert/onnx2rknn.py --onnx models/xxx.onnx --out models/xxx_fp16.rknn --no-quant
"""
import argparse
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="ONNX -> RKNN (RK3576)")
    p.add_argument("--onnx", required=True, help="输入 onnx 路径")
    p.add_argument("--out", required=True, help="输出 rknn 路径")
    p.add_argument("--target", default="rk3576", help="目标平台，默认 rk3576")
    p.add_argument("--dataset", default=None, help="量化校准集列表文件（每行一个样本）")
    p.add_argument("--no-quant", action="store_true", help="跳过量化，导出 FP16")
    p.add_argument("--mean", nargs=3, type=float, default=[0, 0, 0], help="mean_values (RGB)")
    p.add_argument("--std", nargs=3, type=float, default=[255, 255, 255], help="std_values (RGB)")
    p.add_argument("--input-name", default=None, help="指定输入节点名（可选）")
    p.add_argument("--eval", action="store_true", help="额外做精度分析 accuracy_analysis")
    return p.parse_args()


def main():
    a = parse_args()

    for f in (a.onnx,):
        if not os.path.isfile(f):
            sys.exit(f"[ERROR] 文件不存在: {f}")
    if not a.no_quant and not a.dataset:
        sys.exit("[ERROR] INT8 量化需要 --dataset；若只要 FP16 请加 --no-quant")

    try:
        from rknn.api import RKNN
    except ImportError:
        sys.exit("[ERROR] 当前 Python 环境没有 rknn。请先: conda activate RKNN-Toolkit2")

    print(f"[VM  ] onnx   = {a.onnx}")
    print(f"[VM  ] target = {a.target}")
    print(f"[VM  ] mode   = {'FP16 (no quant)' if a.no_quant else 'INT8 (quant)'}")

    rknn = RKNN(verbose=True)
    rknn.config(
        mean_values=[list(a.mean)],
        std_values=[list(a.std)],
        target_platform=a.target,
        quantized_dtype="w8a8",
        quantized_algorithm="normal",
    )

    print("[VM  ] load_onnx ...")
    ret = rknn.load_onnx(model=a.onnx, input_name_list=[a.input_name] if a.input_name else None)
    if ret != 0:
        sys.exit(f"[ERROR] load_onnx 失败: {ret}")

    print("[VM  ] build ...")
    ret = rknn.build(do_quantization=not a.no_quant, dataset=a.dataset)
    if ret != 0:
        sys.exit(f"[ERROR] build 失败: {ret}")

    if a.eval:
        ds = a.dataset or ""
        print("[VM  ] accuracy_analysis ...")
        rknn.accuracy_analysis(inputs=[], output_dir="build/accuracy", target=a.target)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    print(f"[VM  ] export_rknn -> {a.out}")
    ret = rknn.export_rknn(a.out)
    if ret != 0:
        sys.exit(f"[ERROR] export_rknn 失败: {ret}")

    rknn.release()
    size = os.path.getsize(a.out) / 1024.0
    print(f"[VM  ] 完成: {a.out} ({size:.1f} KB)")


if __name__ == "__main__":
    main()
