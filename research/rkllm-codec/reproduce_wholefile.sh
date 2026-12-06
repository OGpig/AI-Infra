#!/usr/bin/env bash
# VM, experimental, Qwen2.5-0.5B / RK3576 / Toolkit 1.1.4 only.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    echo "usage: bash reproduce_wholefile.sh HF_DIR NEW_OUTPUT_DIR [fp16|w8a8|w4a16]" >&2
    exit 2
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
hf=$(cd -- "$1" && pwd)
out=$2
mode=${3:-fp16}
case "$mode" in fp16|w8a8|w4a16) ;; *) exit 2;; esac
mkdir -- "$out"  # must be new; never overwrite prior models
cd -- "$out"
py=${PY_RKLLM:-/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python}
oracle_level=${ORACLE_OPT_LEVEL:-1}
case "$oracle_level" in 0|1) ;; *) exit 2;; esac
sdk_entry="$script_dir/../../scripts/convert/hf2rkllm.py"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
control="control/$(basename -- "$hf")"
"$py" -B "$script_dir/make_control.py" "$hf" "$control"
"$py" -B "$sdk_entry" --model "$control" --dtype "$mode" --target rk3576 --npu-core 1 --opt-level "$oracle_level" --out ./control.rkllm
"$py" -B "$script_dir/fixed_plan.py" control.rkllm "$control" plan.zip
"$py" -B "$script_dir/convert_fixed.py" "$hf" plan.zip candidate.rkllm
"$py" -B "$sdk_entry" --model "$hf" --dtype "$mode" --target rk3576 --npu-core 1 --opt-level "$oracle_level" --out ./oracle.rkllm
# Exit 1 is intentional when the independent candidate differs.
"$py" -B "$script_dir/compare_image.py" oracle.rkllm candidate.rkllm plan.zip --require-identical
