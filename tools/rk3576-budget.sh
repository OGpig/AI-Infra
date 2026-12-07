#!/bin/sh
# Run the single-request Qwen worker with an explicit CPU affinity and OpenMP budget.
set -eu
case "${1:-}" in
    dedicated|balanced|passive) cpus=4-7; threads=4; places='{4},{5},{6},{7}' ;;
    shared) cpus=4,5; threads=2; places='{4},{5}' ;;
    *) echo "usage: sh rk3576-budget.sh dedicated|balanced|passive|shared command [args...]" >&2; exit 2 ;;
esac
unset GOMP_SPINCOUNT GOMP_CPU_AFFINITY OMP_WAIT_POLICY
case "$1" in
    balanced) export GOMP_SPINCOUNT=4096 ;;
    passive|shared) export OMP_WAIT_POLICY=PASSIVE ;;
esac
shift
[ "$#" -gt 0 ] || exit 2
export OMP_PLACES="$places" OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
export OMP_THREAD_LIMIT="$threads" OMP_NUM_THREADS="$threads" QWEN_COMPUTE_THREADS="$threads"
export QWEN_LANES=hybrid QWEN_PAGE_THREADS=1 QWEN_DECODE_PAIR=0 QWEN_PAIR_PIPE=0
exec taskset -c "$cpus" "$@"
