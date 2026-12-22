#!/bin/sh
# Isolated benchmark on the RK3576 A72 cluster. No governor or DDR changes.
set -eu
p=/sys/devices/system/cpu/cpufreq/policy4
original=$(cat "$p/scaling_max_freq")
test "$original" = 1608000
test "$(cat "$p/scaling_governor")" = performance
test "$(cat "$p/scaling_min_freq")" -le 816000
restore() {
    echo "$original" > "$p/scaling_max_freq"
    test "$(cat "$p/scaling_max_freq")" = "$original"
}
trap restore EXIT
trap 'exit 1' INT TERM HUP
echo 816000 > "$p/scaling_max_freq"
sleep 1
test "$(cat "$p/scaling_cur_freq")" = 816000
OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 ./long_kernel clock > low.jsonl
restore
sleep 1
test "$(cat "$p/scaling_cur_freq")" = "$original"
trap - EXIT
OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 ./long_kernel clock > high.jsonl
cat "$p/scaling_max_freq" "$p/scaling_cur_freq"
