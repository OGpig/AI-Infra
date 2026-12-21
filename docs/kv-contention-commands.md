# KV Cache 与带宽实验命令

[实验报告](kv-contention.md)。本轮从 Windows 工作树发起。ssh rk3576 引号内是板端 Linux 命令，scp 用于传输。ssh vm-ai 尝试连接超时，虚拟机没有执行编译。板端临时目录由 mktemp 创建，重新运行时请替换为新路径。现有 int8-mixed 的模型、程序与日志仅作读取。

## Windows PowerShell 与远程调用

~~~powershell
git status --short --branch; git log -2 --oneline; rg -n 'kcache_|vcache_|max_pos|attention_threads|pos0 \+|kvh|capacity =|full_kv' src/cpp/model/qwen.hpp src/cpp/main.cpp; rg -n -i 'dmc|ddr|stream benchmark|GB/s|memory.bound|带宽' docs -g '*.md' -g '!*-commands*' | Select-Object -First 65; ssh -o BatchMode=yes -o ConnectTimeout=5 rk3576 'uname -a; ls /sys/bus/event_source/devices; ls /sys/class/devfreq; ls /sys/kernel/debug | grep -Ei "dram|ddr|dfi|dmc|bandwidth|rknpu"; command -v perf; ls /userdata/ai-infra/research/int8-mixed; cat /proc/loadavg'
ssh -o BatchMode=yes rk3576 'ls /sys/kernel/debug/rknpu; ls /sys/class/devfreq/27700000.npu; ls /sys/kernel/debug | head -100; ls /sys/devices/platform | grep -Ei "dram|ddr|dfi|dmc|bandwidth|noc"; ls /usr/bin | grep -Ei "perf|rock|ddr|npu"; ls /sys/class/devfreq-event; cat /proc/meminfo | head -6; cat /sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq; command -v gcc; command -v python3; ls /sys/class/thermal/thermal_zone*/temp; cat /sys/class/devfreq/27700000.npu/cur_freq; ls /userdata/ai-infra/research | grep -iE "bench|band|kv|int8"' ; Get-Content -Encoding utf8 results/exp-20261209-npu-dma-bandwidth.json -First 42; Get-Content src/cpp/model/qwen.hpp -Encoding utf8 | Select-Object -Skip 336 -First 52; ssh -o BatchMode=yes -o ConnectTimeout=4 vm-ai 'which aarch64-linux-gnu-g++; ls ~/Desktop/AI\ Infra/research/int8-mixed | head'
ssh -o BatchMode=yes rk3576 'ls -la /sys/class/devfreq-event/event0/; ls -la /sys/devices/platform/2a000000.dfi/; cat /sys/class/devfreq-event/event0/name; cat /sys/devices/system/cpu/online; cat /sys/class/thermal/thermal_zone*/temp; cat /proc/loadavg; df -h /tmp; ls /sys/devices/system/cpu/cpu0/cache; ls /sys/devices/system/cpu/cpu4/cache; command -v taskset; cd /userdata/ai-infra/research/int8-mixed && sha256sum infer && python3 -c "import ctypes,os;print(os.sched_getaffinity(0))"'; Get-Content -Encoding UTF8 tools/int8_eval/board.py -First 84; Get-Content docs/int8-mixed-commands.md -Encoding utf8 -First 16; git branch --show-current; git ls-files results/exp-20261209-npu-dma-bandwidth.json
git switch -c codex/kv-bandwidth-evidence; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/int8-mixed && sha256sum w60.pack && cat /sys/class/devfreq-event/event0/enable_count && mktemp -d /tmp/kv-check.XXXXXX'; Get-Content tools/int8_eval/board.py -Encoding utf8 | Select-Object -Skip 84 -First 23
scp -o BatchMode=yes tools/int8_eval/kv_contention.py rk3576:/tmp/kv-check.1heKz6/; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/int8-mixed && python3 /tmp/kv-check.1heKz6/kv_contention.py /tmp/kv-check.1heKz6/trials.jsonl'
New-Item -ItemType Directory -Path results/kv-contention; scp -o BatchMode=yes rk3576:/tmp/kv-check.1heKz6/trials.jsonl results/kv-contention/; python -X utf8 -B tools/int8_eval/kv_summary.py; git status --short --untracked-files=all
python -X utf8 -B -c "import json; rows=list(map(json.loads,open('results/kv-contention/trials.jsonl',encoding='utf8'))); [print(t['kind'],t['round'],[[(round((ns-t['marks'][2][1])/1e6)) for ns,z in worker if ns>t['marks'][1][1]] for worker in t['copy_progress']],[s for s in t['log'] if 'NPU 执行' in s or 'greedy 合计' in s]) for t in rows]"
scp -o BatchMode=yes tools/int8_eval/kv_contention.py rk3576:/tmp/kv-check.1heKz6/length.py; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/int8-mixed && python3 /tmp/kv-check.1heKz6/length.py /tmp/kv-check.1heKz6/length.jsonl length'
python -X utf8 -B tools/int8_eval/kv_summary.py
ssh -o BatchMode=yes rk3576 'cat /sys/class/thermal/thermal_zone*/temp; cat /proc/loadavg; cat /proc/meminfo | head -4; wc -l /tmp/kv-check.1heKz6/length.jsonl'
scp -o BatchMode=yes tools/int8_eval/kv_contention.py rk3576:/tmp/kv-check.1heKz6/length2.py; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/int8-mixed && python3 /tmp/kv-check.1heKz6/length2.py /tmp/kv-check.1heKz6/length2.jsonl length'
ssh -o BatchMode=yes rk3576 'cd /tmp/kv-check.1heKz6 && python3 -c "import json; rows=list(map(json.loads,open(\"length2.jsonl\")));print(len(rows));print([s for s in rows[1][\"log\"] if \"ms\" in s][:18])"'
scp -o BatchMode=yes rk3576:/tmp/kv-check.1heKz6/length2.jsonl results/kv-contention/length.jsonl; python -X utf8 -B tools/int8_eval/kv_summary.py; python -X utf8 -B -c "import json,statistics as st; rows=list(map(json.loads,open('results/kv-contention/length.jsonl',encoding='utf8'))); [print(row['round'],row['kind'],len(row['argv'][6].split(',')),[s for s in row['log'] if 'NPU 执行' in s or 'CPU 算子' in s or 'greedy 合计' in s],max(t[3] for t in row['samples']),row['marks'][2][0]) for row in rows]"; git status --short --untracked-files=all
~~~

## 开发板脚本内的子进程

工作目录为 /userdata/ai-infra/research/int8-mixed。精确推理命令记录在两个 JSONL 每行的 argv 字段。推理启用 INT8_EVAL=1，去掉 OMP_ 与 GOMP_ 前缀的覆盖。三种条件为 idle、hot、stream。每组先以当前 Python 解释器依次运行两个辅助进程，使用相同脚本、worker、核号 0 或 1 和条件名作为参数。成功和异常均在 finally 内终止本轮辅助进程。两次正式测试的子进程调用见 [脚本](../tools/int8_eval/kv_contention.py)。

~~~bash
python3 SCRIPT worker 0 CONDITION
python3 SCRIPT worker 1 CONDITION
taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct --ids CSV --steps 24 --pack w60.pack --bits 8 --mode npu-all --kbatch 64 --head-threads 4 --drop-pack-pages --reuse-workers --split-cores --threads 4 --decode-m1
~~~

争用组最初采用 25 秒单进程保护、35 秒辅助进程上限。长度组第一次实验中 999 输入触发保护，弃用整个未完成的 length.jsonl。延长到 90/100 秒后重新跑完整组，温度保护一直为 80°C。最终 length2.jsonl 取回为 length.jsonl。首次汇总时部分解码段内复制进度点不足两个，改用首个 ID 前与末个 ID 后最近的两个进度边界估计辅助进程复制速率。TPOT 保留精确 ID 时间戳区间。

## Windows 版本记录

~~~powershell
git add -- docs/kv-contention.md docs/kv-contention-commands.md tools/int8_eval/kv_contention.py tools/int8_eval/kv_summary.py results/kv-contention/length.jsonl results/kv-contention/trials.jsonl
git diff --cached --stat; git diff --cached --check
git commit -m "Measure RK3576 decode sensitivity to context length and concurrent memory copies"
git push -u origin codex/kv-bandwidth-evidence
git status --short --branch; git rev-parse HEAD; git ls-remote origin refs/heads/codex/kv-bandwidth-evidence
~~~
