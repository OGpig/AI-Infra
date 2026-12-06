#!/usr/bin/env bash
# [WIN / Git Bash] Convert an ONNX file using the VM's RKNN interpreter.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

cd "${PROJECT_ROOT}"
input=${1:?usage: convert_on_vm.sh models/name.onnx [--no-quant | --dataset VM_PATH]}
shift
[[ -f "$input" && "$input" == *.onnx ]] || { echo "Not an ONNX file: $input" >&2; exit 1; }
name=$(basename -- "$input")
mode=int8
for arg in "$@"; do
    if [[ "$arg" == --no-quant ]]; then mode=fp16; fi
done
output="${name%.onnx}_${mode}.rknn"
python="${VM_CONDA_ROOT}/envs/${VM_RKNN_ENV}/bin/python"
ssh_cmd=(ssh -o BatchMode=yes "${VM_SSH}")

bash scripts/sync/push_to_vm.sh
tar -czf - -C "$(dirname -- "$input")" -- "$name" |
    "${ssh_cmd[@]}" "mkdir -p '${VM_DIR}/models' && tar -xzf - -C '${VM_DIR}/models'"
# SSH passes a command string to the VM's bash; preserve individual arguments.
printf -v command '%q ' "$python" scripts/convert/onnx2rknn.py --onnx "models/$name" --out "models/$output" "$@"
"${ssh_cmd[@]}" "cd '${VM_DIR}' && $command"
printf -v remote_file '%q' "${VM_DIR}/models/$output"
mkdir -p models
temp=$(mktemp models/.rknn-XXXXXX)
trap 'rm -f -- "$temp"' EXIT
"${ssh_cmd[@]}" "cat -- $remote_file" > "$temp"
test -s "$temp"
mv -- "$temp" "models/$output"
echo "[WIN] models/$output"
