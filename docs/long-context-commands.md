# 长上下文实验命令

[实测报告](long-context-memory.md) · [结果目录](../results/long-context)

分支 `codex/long-context-memory` 基于 `0308fe0`。Windows 工作树下的 build/long-context 保留程序和源码包，Linux 虚拟机在 /home/tronlong/Desktop/AI Infra/research/long-context 使用 aarch64-linux-gnu-g++，RK3576 在 /userdata/ai-infra/research/long-context 执行。PowerShell 命令均由 Windows 启动，ssh 后面为相应远端命令。脚本内部的调频和恢复命令见 [long_clock.sh](../tools/int8_eval/long_clock.sh)。它临时降低整组大核的最高频率并恢复原值，复跑时请在空闲板上执行。请在新的结果路径重测，避免重定向覆盖旧样本。

| 实测程序 | 源码版本 | SHA-256 |
|---|---|---|
| long_model | a7f5f6c | b401cb315fc2904b0e3f4975bff27cb15ff387adcc8ce0dc7aeec2e8c69f483b |
| long_kernel | 615091f | 19b8f832665da7a5c67887b4221ad90c8253ea8a493774dc7e2829be2f99d39a |
| long_reuse | 最后一次提交的 long_kernel.cpp，新增 reuse 模式 | cd97e8655e29e4f8f9286e5178c82f3b0f077805ed94d7a2001ff60f020a342c |

初次模型运行因 fd 软限制导致 RKNN 分配失败，已在进程内将软限提高到不超过硬限的 8192 并从头重跑。后续为支持热页视图，将内核参数改成模板类型。重编后文件和代码段摘要发生变化，完整模型的结果对应上表第一行。模板改动后的 x86 与 ARM 核对均通过。内核探测模式与正式测量分开，探测输出未计入结果。录入全部尝试，包含第一次 SSH 超时及补传测试文件。

## 1 · Windows / RK3576

```powershell
git status --short --branch; git log -1 --oneline; Get-Location; ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'uname -a; cat /proc/loadavg; head -6 /proc/meminfo; ls /sys/class/devfreq /sys/bus/event_source/devices /sys/class/devfreq-event; command -v perf; ls /sys/kernel/debug | grep -Ei "dram|ddr|dmc|dfi|rk|bus|pmu"; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_available_frequencies; ls /userdata/ai-infra/research/serving-lab'
```

## 2 · Windows / Linux 虚拟机 / RK3576

```powershell
git switch -c codex/long-context-memory; New-Item -ItemType Directory -Force build/long-context,results/long-context | Out-Null
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'hostname; cd ~/Desktop/AI\ Infra && mkdir research/long-context; which aarch64-linux-gnu-g++'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research && mkdir long-context; id; cat /proc/sys/kernel/perf_event_paranoid; cat /sys/bus/event_source/devices/armv8_cortex_a72/{type,cpus}; ls /sys/bus/event_source/devices/armv8_cortex_a72/events; cat /sys/devices/system/cpu/cpu4/cache/index*/{level,size,coherency_line_size,shared_cpu_list}; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_governor; ls /sys/class/devfreq-event/event0; cat /sys/class/devfreq/27700000.npu/cur_freq; cat /userdata/ai-infra/models/Qwen2.5-0.5B-Instruct/config.json'
Get-Content tools/int8_eval/serving_lab.cpp -Encoding utf8 | Select-Object -Skip 218 -First 62; Get-Content src/cpp/model/kv_attention.hpp -Encoding utf8 | Select-Object -Last 92; Get-Content src/cpp/model/qwen.hpp -Encoding utf8 | Select-Object -Skip 330 -First 50
```

## 3 · Windows / Linux 虚拟机 / RK3576

```powershell
& 'F:/App/VMW/vmrun.exe' -T ws list; Get-Content 'C:/ProgramData/VMware/vmnetdhcp.leases' -Tail 14; ssh -o ConnectTimeout=3 -o BatchMode=yes vm-ai 'hostname; cd ~/Desktop/AI\ Infra && mkdir research/long-context'; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && ls /sys/devices/system/cpu/cpu4; cat /sys/bus/event_source/devices/armv8_cortex_a72/events/{l2d_cache_refill,cpu_cycles,inst_retired,bus_access,l1d_cache_refill}; cat /sys/class/devfreq-event/event0/name; ls /sys/class/devfreq-event/event0/device; cat /sys/kernel/debug/clk/clk_summary | grep -Ei "dmc|ddr|dfi" | head -18'
```

## 4 · Windows / RK3576

```powershell
& 'F:/App/VMW/vmrun.exe' -T ws start 'F:/resources/VirtualMachine/VM1/Ubuntu64bit.vmx' nogui; & 'F:/App/VMW/vmrun.exe' -T ws list; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && cat /sys/kernel/debug/clk/scmi_clk_ddr/clk_rate; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq; cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor; ls /sys/kernel/debug/rknpu; cat /sys/class/thermal/thermal_zone0/temp'; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 448 -First 38
```

## 5 · Windows / Linux 虚拟机

```powershell
Get-Content 'C:/ProgramData/VMware/vmnetdhcp.leases' -Tail 10; ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'hostname; cd ~/Desktop/AI\ Infra && mkdir -p research/long-context; which aarch64-linux-gnu-g++'; Get-Content -Encoding utf8 tools/int8_eval/long_load.hpp,tools/int8_eval/long_pmu.hpp
```

## 6 · Windows

```powershell
Get-Content -Encoding UTF8 -Raw tools/int8_eval/serving_lab.cpp
```

## 7 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/long-context/long_model.tar.gz src/cpp tools/int8_eval/long_load.hpp tools/int8_eval/long_pmu.hpp tools/int8_eval/long_model.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/long-context/long_model.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && tar xzf long_model.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -pthread -fopenmp -Isrc/cpp tools/int8_eval/long_model.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o long_model'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/long_model" build/long-context/
scp build/long-context/long_model rk3576:/userdata/ai-infra/research/long-context/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && chmod +x long_model && sha256sum long_model'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && sha256sum ../int8-mixed/{w60.pack,cases.json} && taskset -c 4-7 ./long_model ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json > model.jsonl'
if ($LASTEXITCODE -ne 0) {throw 'board failed'}
scp rk3576:/userdata/ai-infra/research/long-context/model.jsonl results/long-context/
```

## 8 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/long-context/long_model.tar.gz src/cpp tools/int8_eval/long_load.hpp tools/int8_eval/long_pmu.hpp tools/int8_eval/long_model.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/long-context/long_model.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && tar xzf long_model.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -pthread -fopenmp -Isrc/cpp tools/int8_eval/long_model.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o long_model'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/long_model" build/long-context/
scp build/long-context/long_model rk3576:/userdata/ai-infra/research/long-context/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && chmod +x long_model && sha256sum long_model'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && sha256sum ../int8-mixed/{w60.pack,cases.json} && taskset -c 4-7 ./long_model ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json > model.jsonl'
if ($LASTEXITCODE -ne 0) {throw 'board failed'}
scp rk3576:/userdata/ai-infra/research/long-context/model.jsonl results/long-context/
```

## 9 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && ls -lah; wc -l model.jsonl; tail -1 model.jsonl; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_max_freq; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_min_freq; cat /sys/class/thermal/thermal_zone0/temp'; git status --short
```

## 10 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; tail -1 model.jsonl; cat /sys/class/thermal/thermal_zone0/temp; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_{governor,max_freq}; ls -l /sys/devices/system/cpu/cpufreq/policy4/scaling_max_freq; ls /sys/kernel/debug | grep -E "dmc|ddr|dfi|perf|pwr"; ls /sys/bus/platform/drivers/rockchip-dfi; ls /sys/bus/platform/devices | grep -iE "dmc|ddr|dfi"'
```

## 11 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/long-context/long_kernel.tar.gz src/cpp tools/int8_eval/long_load.hpp tools/int8_eval/long_pmu.hpp tools/int8_eval/long_kernel.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/long-context/long_kernel.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && tar xzf long_kernel.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -pthread -fopenmp -Isrc/cpp tools/int8_eval/long_kernel.cpp  -o long_kernel'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/long_kernel" build/long-context/
scp build/long-context/long_kernel rk3576:/userdata/ai-infra/research/long-context/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && chmod +x long_kernel && sha256sum long_kernel'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; tail -1 model.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp'
```

## 12 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp; cat /proc/meminfo | head -6'; Get-Content tools/int8_eval/long_model.cpp -Encoding utf8 | Select-Object -First 48
```

## 13 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; tail -1 model.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp'
```

## 14 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp; ls /sys/devices/system/cpu/cpufreq/policy4/; cat /sys/kernel/debug/clk/scmi_clk_ddr/clk_rate'
```

## 15 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 ./long_kernel probe; date -u'
```

## 16 · Windows / RK3576

```powershell
scp tools/int8_eval/long_clock.sh rk3576:/userdata/ai-infra/research/long-context/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp; ls -la long_clock.sh; head -3 long_clock.sh | od -t x1 | head -2'
```

## 17 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && for i in $(seq 1 360); do if test $(wc -l < model.jsonl) -eq 72; then break; fi; sleep 2; done; test $(wc -l < model.jsonl) -eq 72 && sleep 3 && OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 ./long_kernel full > kernel.jsonl && sh long_clock.sh && wc -l *.jsonl'
if ($LASTEXITCODE -ne 0) {throw 'kernel or clock run failed'}
scp rk3576:/userdata/ai-infra/research/long-context/kernel.jsonl rk3576:/userdata/ai-infra/research/long-context/low.jsonl rk3576:/userdata/ai-infra/research/long-context/high.jsonl results/long-context/
```

## 18 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; tail -1 model.jsonl; cat /sys/class/thermal/thermal_zone0/temp; date -u'; git status --short --branch; git diff --check -- src/cpp/model/kv_attention.hpp; python -m py_compile tools/int8_eval/long_report.py
```

## 19 · Windows / Linux 虚拟机

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && aarch64-linux-gnu-g++ -O3 -std=c++17 -pthread -fopenmp -Isrc/cpp tools/int8_eval/long_model.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o long_check && sha256sum long_check long_model; g++ -O3 -std=c++17 -Isrc/cpp tools/int8_eval/kv_test.cpp -o kv_test && ./kv_test'
```

## 20 · Windows / Linux 虚拟机 / RK3576

```powershell
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 tools/int8_eval/kv_test.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/tools/int8_eval/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && for f in long_model long_check; do aarch64-linux-gnu-objcopy -O binary --only-section=.text $f $f.text; done; sha256sum *.text; g++ -O3 -std=c++17 -Isrc/cpp tools/int8_eval/kv_test.cpp -o kv_test && ./kv_test && aarch64-linux-gnu-g++ -O3 -std=c++17 -Isrc/cpp tools/int8_eval/kv_test.cpp -o kv_test_arm'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/kv_test_arm" build/long-context/
scp build/long-context/kv_test_arm rk3576:/userdata/ai-infra/research/long-context/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; date -u'
```

## 21 · Windows / RK3576

```powershell
git add -- tools/int8_eval/long_load.hpp tools/int8_eval/long_model.cpp; git diff --cached --check; if ($LASTEXITCODE -eq 0) {git commit -m "Probe real Qwen decode up to 8192 positions under controlled CPU read pressure"}
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l model.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp'
```

## 22 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && date -u; wc -l *.jsonl; tail -1 model.jsonl'
```

## 23 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l *.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp; cat /proc/meminfo | head -3'; git diff -- src/cpp/model/kv_attention.hpp
```

## 24 · Windows / RK3576

```powershell
python -c "import sys; sys.path.insert(0,'tools/int8_eval');import long_report as r; r.model()"; Get-Content results/long-context/model.csv; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l *.jsonl; date -u; tail -1 kernel.jsonl'
```

## 25 · Windows / RK3576

```powershell
python -c "import json;print([(x['length'],x['rep'],x['mode'],x['majflt']) for x in map(json.loads,open('results/long-context/model.jsonl')) if x['majflt']])"
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && wc -l *.jsonl; date -u; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_max_freq'
```

## 26 · Windows / RK3576

```powershell
python tools/int8_eval/long_report.py; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && chmod +x kv_test_arm && ./kv_test_arm; cat /sys/devices/system/cpu/cpufreq/policy4/scaling_{cur_freq,max_freq}'
Get-Content results/long-context/effects.csv -ErrorAction SilentlyContinue
```

## 27 · Windows

```powershell
@'
import csv
for r in csv.DictReader(open('results/long-context/kernel.csv')):
 if r['suite']=='kernel' and r['threads']=='2' and (r['length']=='32768' or r['load']=='idle' and r['group']=='7'):
  print(*(r[k] for k in ("length","group","view","load")),*(round(float(r[k]),3) for k in ('ms','min_ms','max_ms','kv_logical_gbs','ipc','l2_refills_mib','l2_mpki','ins_mib')))
'@ | python -
```

## 28 · Windows

```powershell
git add -- src/cpp/model/kv_attention.hpp tools/int8_eval/long_pmu.hpp tools/int8_eval/long_kernel.cpp tools/int8_eval/long_clock.sh; git diff --cached --check; if ($LASTEXITCODE -eq 0) {git commit -m "Measure A72 PMU events, KV locality, contention and clock sensitivity"}
```

## 29 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/long-context/long_reuse.tar.gz src/cpp tools/int8_eval/long_load.hpp tools/int8_eval/long_pmu.hpp tools/int8_eval/long_kernel.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/long-context/long_reuse.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && tar xzf long_reuse.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -pthread -fopenmp -Isrc/cpp tools/int8_eval/long_kernel.cpp  -o long_reuse'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/long_reuse" build/long-context/
scp build/long-context/long_reuse rk3576:/userdata/ai-infra/research/long-context/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && chmod +x long_reuse && sha256sum long_reuse'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 ./long_reuse reuse > reuse.jsonl && wc -l reuse.jsonl'
if ($LASTEXITCODE -ne 0) {throw 'reuse failed'}
scp rk3576:/userdata/ai-infra/research/long-context/reuse.jsonl results/long-context/
```

## 30 · Windows

```powershell
@'
import json,statistics
d=[json.loads(l) for l in open("results/long-context/reuse.jsonl")]
for n in (128,512,2048,8192,32768):
 print(n,len(set(r["checksum"] for r in d if r["length"]==n)))
 for p in (1,7):
  for h in (0,1):
   print(p,h,[round(statistics.median(r["ns"]/r["loops"]/1e6 for r in d if r["length"]==n and r["passes"]==p and r["mode"]==m and r["hot"]==h),3) for m in range(3)])
'@ | python -
```

## 31 · Windows / Linux 虚拟机

```powershell
python tools/int8_eval/long_report.py; Get-Content results/long-context/reuse.csv -Last 12; python tools/int8_eval/long_chart.py
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 results/long-context/memory.svg "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && /usr/bin/python3 -c "import gi; gi.require_version(\"Rsvg\", \"2.0\"); from gi.repository import Rsvg; Rsvg.Handle.new_from_file(\"memory.svg\").get_pixbuf().savev(\"preview.png\",\"png\",[],[])"'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/preview.png" build/long-context/
```

## 32 · Windows / Linux 虚拟机

```powershell
python tools/int8_eval/long_chart.py
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 results/long-context/memory.svg "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/long-context && /usr/bin/python3 -c "import gi; gi.require_version(\"Rsvg\", \"2.0\"); from gi.repository import Rsvg; Rsvg.Handle.new_from_file(\"memory.svg\").get_pixbuf().savev(\"preview.png\",\"png\",[],[])"'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/long-context/preview.png" build/long-context/
```

## 33 · Windows / RK3576

```powershell
git status --short --branch; Get-ChildItem results/long-context | Select-Object Name,Length; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/long-context && cat /sys/devices/system/cpu/cpufreq/policy4/scaling_{cur_freq,max_freq}; cat /sys/kernel/debug/clk/scmi_clk_ddr/clk_rate; wc -l *.jsonl'
```

## 34 · Windows

```powershell
python tools/int8_eval/long_report.py
if ($LASTEXITCODE -ne 0) {throw 'report failed'}
python tools/int8_eval/long_chart.py
@'
import re,xml.etree.ElementTree as ET
from pathlib import Path
doc=Path("docs/long-context-memory.md")
for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
    assert (doc.parent/link).exists(),link
ET.parse("results/long-context/memory.svg")
print("links and SVG OK")
'@ | python -
if ($LASTEXITCODE -ne 0) {throw 'link check failed'}
git add -- README.md docs/long-context-memory.md docs/long-context-commands.md tools/int8_eval/long_kernel.cpp tools/int8_eval/long_chart.py tools/int8_eval/long_report.py results/long-context
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'diff check failed'}
git diff --cached --stat; git status --short --branch
```

## 35 · Windows

```powershell
git commit -m "Quantify long-context KV pressure with matched seven-head workloads and board traces"
if ($LASTEXITCODE -ne 0) {throw 'commit failed'}
git push -u origin codex/long-context-memory
if ($LASTEXITCODE -ne 0) {throw 'push failed'}
git rev-parse HEAD; git ls-remote --heads origin codex/long-context-memory; git status --short --branch
```
