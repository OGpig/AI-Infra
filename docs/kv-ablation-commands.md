# KV 消融命令记录

[实验设计和结果](kv-ablation.md) · [脚本](../tools/int8_eval/kv_bench.py) · [数据目录](../results/kv-ablate)

本次基于 `fcd234c` 在独立分支运行。Windows PowerShell 负责编辑、打包、SSH、SCP、结果复核和 Git。Linux 虚拟机使用 `/home/tronlong/Desktop/AI Infra/research/kv-ablate`，编译器为 `/usr/bin/aarch64-linux-gnu-g++` 11.4.0。开发板使用 `/userdata/ai-infra/research/kv-ablate`。Windows 工作树下的 `build/kv-ablate` 存放程序和中间文件，不提交权重、二进制或原始隐藏状态。

VM 的旧地址超时，启动后通过 VMware NAT 租约定位并复用原 SSH 主机密钥校验，没有修改用户的连接配置。第一次取回质量压缩包时板端还在压缩，解包失败。压缩完毕后重新取回 56,471,779 字节的完整包，90 份隐藏状态的 SHA-256 和维度都通过校验。重新整理 main.cpp 缩进后在虚拟机重新编译，cmp 与板端实测程序对应的构建文件完全一致。

| 对象 | SHA-256 |
|---|---|
| infer | `056babb2b9c27de86af10e14d052d310d80d84e35566e7f6309ddb5f39776409` |
| w60.pack | `18d2aa2db74f2044278f91ea8b0e5a6b96ed2ee33c57ec71f43eb5cba73de346` |
| cases.json | `48d55d4ca4cce02dc91785c1aa2fd79ca2edecd7b6fa884d29ab8f64c52dcd43` |

## 板端子进程

以下文件保留脚本实际展开的命令行，包括完整输入 ID、选项和每轮模式顺序。输出目录按新建方式保护，重新运行时需要使用新的目录名。

- [short](../results/kv-ablate/short/commands.jsonl)
- [medium](../results/kv-ablate/medium/commands.jsonl)
- [long](../results/kv-ablate/long/commands.jsonl)
- [quality](../results/kv-ablate/quality/commands.jsonl)
- [dual](../results/kv-ablate/dual/commands.jsonl)
- [stack](../results/kv-ablate/stack/commands.jsonl)
- [shortdual](../results/kv-ablate/shortdual/commands.jsonl)
- [compact](../results/kv-ablate/compact/commands.jsonl)
- [单请求核对](../results/kv-ablate/standalone.jsonl)

## 实际命令

按启动顺序记录，包含失败尝试和诊断。命令块由 Windows 发起，ssh 后面的命令或标准输入脚本在标明的目标系统执行。编辑文件使用工作区补丁。记录用于追溯，不建议整段重复运行。

### 1 · Windows / Linux 虚拟机 / RK3576

```powershell
git status --short --branch; git log -2 --oneline; Get-Command wsl,clang++,aarch64-linux-gnu-g++,g++,docker -ErrorAction SilentlyContinue | Select-Object Name,Source; ssh -o BatchMode=yes -o ConnectTimeout=3 rk3576 'uname -a; ls /userdata/ai-infra/research/int8-mixed/infer; cat /proc/loadavg; head -10 /proc/meminfo; grep Features /proc/cpuinfo | head -1; command -v g++'; ssh -o BatchMode=yes -o ConnectTimeout=3 vm-ai 'pwd; which aarch64-linux-gnu-g++; ls ~/Desktop/AI\ Infra/research/int8-mixed | head'; Get-ChildItem -Name; Get-ChildItem -Path build/ -Name | Select-Object -First 40
```

### 2 · Windows

```powershell
git switch -c codex/kv-attention-ablation; wsl.exe --list --verbose; Get-Process -Name vmware-vmx,VBoxHeadless,VirtualBoxVM -ErrorAction SilentlyContinue; Get-ChildItem -Path 'C:/Program Files (x86)/VMware','C:/Program Files/VMware','C:/Program Files/Oracle','F:/' -ErrorAction SilentlyContinue -Name; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -First 75; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -Skip 236 -First 156; Get-Content -Encoding utf8 src/cpp/base/common.hpp; Get-ChildItem build/int8-mixed; Get-ChildItem -Recurse -Filter 'AGENTS.md' | Select-Object -First 8 FullName
```

### 3 · Windows

```powershell
Get-ChildItem -LiteralPath 'F:/VMWorkStation','F:/Program Files (x86)/VMware','C:/Program Files (x86)/VMware/VMware VIX' -ErrorAction SilentlyContinue | Select-Object FullName; Get-ChildItem -Path F:/VMWorkStation -Recurse -Include *.vmx,vmrun.exe | Select-Object FullName; Get-Command vmrun -ErrorAction SilentlyContinue; Get-Content "$env:APPDATA/VMware/inventory.vmls" -ErrorAction SilentlyContinue | Select-String 'config ='; Get-Content -Encoding utf8 src/cpp/model/kv_cache.hpp; Get-ChildItem -Path 'F:/Program Files*/*/vmrun.exe','F:/Program Files*/*/*/vmrun.exe','F:/App/*/vmrun.exe' -ErrorAction SilentlyContinue | Select-Object FullName
```

### 4 · Windows

```powershell
Get-Content -Encoding utf8 "$env:APPDATA/VMware/inventory.vmls" | Select-String 'config =|DisplayName'; & 'F:/App/VMW/vmrun.exe' -T ws list; Get-Content -Encoding utf8 src/cpp/model/kv_attention.hpp; Get-Content -Encoding utf8 tools/int8_eval/kv_test.cpp | Select-Object -Last 58; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -Skip 455 -First 20
```

### 5 · Windows / Linux 虚拟机

```powershell
& 'F:/App/VMW/vmrun.exe' -T ws start 'F:/resources/VirtualMachine/VM1/Ubuntu64bit.vmx' nogui; & 'F:/App/VMW/vmrun.exe' -T ws list; ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'pwd; which aarch64-linux-gnu-g++'
```

### 6 · Windows / Linux 虚拟机 / RK3576

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 vm-ai 'hostname; which aarch64-linux-gnu-g++; cd ~/Desktop/AI\ Infra && ls third_party/rknn && ls models/Qwen2.5-0.5B-Instruct | head && mkdir research/kv-ablate'; & 'F:/App/VMW/vmrun.exe' -T ws getGuestIPAddress 'F:/resources/VirtualMachine/VM1/Ubuntu64bit.vmx'; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research && mkdir kv-ablate && df -h . && ls -l int8-mixed/w60.pack'; Get-Content src/cpp/main.cpp -Encoding UTF8 | Select-Object -Skip 276 -First 62; Get-Content -Encoding UTF8 tools/int8_eval/affine_score.py -First 100
```

### 7 · Windows / Linux 虚拟机

```powershell
& 'F:/App/VMW/vmrun.exe' -T ws getGuestIPAddress 'F:/resources/VirtualMachine/VM1/Ubuntu64bit.vmx'
ssh -o BatchMode=yes -o ConnectTimeout=4 vm-ai 'hostname; which aarch64-linux-gnu-g++; cd ~/Desktop/AI\ Infra && ls third_party/rknn && ls models/Qwen2.5-0.5B-Instruct | head && mkdir -p research/kv-ablate'
git status --short --branch
```

### 8 · Windows

```powershell
New-Item -ItemType Directory -Force build/kv-ablate
& 'F:/App/VMW/vmrun.exe' -T ws captureScreen 'F:/resources/VirtualMachine/VM1/Ubuntu64bit.vmx' "$pwd/build/kv-ablate/boot.png"
Get-Content 'F:/resources/VirtualMachine/VM1/vmware.log' -Tail 16; Get-Content src/cpp/main.cpp -Encoding UTF8
```

### 9 · Windows

```powershell
& 'F:/App/VMW/vmrun.exe' -T ws getGuestIPAddress 'F:/resources/VirtualMachine/VM1/Ubuntu64bit.vmx'
Get-Content 'F:/resources/VirtualMachine/VM1/Ubuntu64bit.vmx' | Select-String 'ethernet0\.(connection|present|generatedAddress|startConnected)'
Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -First 60 -Skip 1; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 235 -First 155; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 458 -First 9; Get-Content src/cpp/model/kv_attention.hpp -Encoding UTF8
```

### 10 · Windows / Linux 虚拟机

```powershell
Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceAlias,IPAddress; Get-Content 'C:/ProgramData/VMware/vmnetdhcp.leases' -ErrorAction SilentlyContinue | Select-String -Pattern '00:0c:29:2c:6c:ad' -Context 4,0 | Select-Object -Last 3; ssh -G vm-ai | Select-String 'identityfile|hostname|hostkeyalias|^user '; Get-Content src/cpp/model/kv_cache.hpp -Encoding utf8; Get-Content src/cpp/base/profiling.hpp -First 50
```

### 11 · Windows / Linux 虚拟机

```powershell
Get-Content 'C:/ProgramData/VMware/vmnetdhcp.leases' -Tail 40; ssh -G vm-ai | Select-String 'identityfile|hostname|hostkeyalias|^user '; Get-ChildItem F:/resources/VirtualMachine -Recurse -Filter *.vmx | Select-Object FullName; Get-Content "$env:APPDATA/VMware/inventory.vmls" | Select-String 'config =|DisplayName'
```

### 12 · Windows / Linux 虚拟机

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'hostname; which aarch64-linux-gnu-g++; cd ~/Desktop/AI\ Infra && ls third_party/rknn && ls models/Qwen2.5-0.5B-Instruct | head && mkdir -p research/kv-ablate'; Get-Content tools/int8_eval/affine_score.py -Encoding utf8 -First 90
```

### 13 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/kv-ablate/src.tar.gz src/cpp tools/int8_eval/kv_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/kv-ablate/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && tar xzf src.tar.gz && g++ -O3 -std=c++17 -Isrc/cpp tools/int8_eval/kv_test.cpp -o host_test && ./host_test && aarch64-linux-gnu-g++ -O3 -std=c++17 -Isrc/cpp tools/int8_eval/kv_test.cpp -o board_test'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/board_test" build/kv-ablate/
scp build/kv-ablate/board_test rk3576:/userdata/ai-infra/research/kv-ablate/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && chmod +x board_test && ./board_test && python3 -V && ls ../../models/Qwen2.5-0.5B-Instruct && cat /sys/devices/system/cpu/cpufreq/policy4/scaling_governor'
```

### 14 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/kv-ablate/src.tar.gz src/cpp tools/int8_eval/kv_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/kv-ablate/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer'
if ($LASTEXITCODE -ne 0) { throw 'build failed' }
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/infer" build/kv-ablate/
scp build/kv-ablate/infer rk3576:/userdata/ai-infra/research/kv-ablate/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && chmod +x infer && ./infer --help 2>&1 | grep kv && ls -la ../int8-mixed/cases.json'
```

### 15 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && python3 -c "import json; print({k:len(v) for k,v in json.load(open(\"../int8-mixed/cases.json\")).items()})"'; Get-Content tools/int8_eval/kv_score.py -Encoding utf8; Get-Command python
```

### 16 · Windows / RK3576

```powershell
scp tools/int8_eval/kv_bench.py rk3576:/userdata/ai-infra/research/kv-ablate/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && python3 kv_bench.py short --rounds 3 && python3 kv_bench.py medium --length 359'
```

### 17 · Windows / Linux 虚拟机 / RK3576

```powershell
Get-FileHash -Algorithm SHA256 build/kv-ablate/infer,results/int8-mixed/cases.json | Format-Table -AutoSize; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && ls -l short && cat /sys/class/thermal/thermal_zone0/temp; cat /proc/loadavg; sha256sum ../int8-mixed/cases.json infer; cat /proc/device-tree/compatible | tr "\000" " "'
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && ~/miniforge3/envs/RKLLM-Toolkit/bin/python -c "import torch,safetensors;print(torch.__version__)"'
```

### 18 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && ls -l short; cat /sys/class/thermal/thermal_zone0/temp; cat /proc/loadavg; ps | grep "[i]nfer " | cut -c 1-125'; Get-Content -Encoding utf8 tools/int8_eval/kv_test.cpp -First 54; Get-Content -Encoding utf8 src/cpp/base/common.hpp | Select-String -Pattern 'parallel_ranges' -Context 2,24; git diff --stat
```

### 19 · Windows / RK3576

```powershell
Get-ChildItem -Name docs/*kv*; Get-Content -Encoding utf8 docs/kv-contention.md -First 70; Get-ChildItem results/kv-contention -Name; Select-String -Path src/cpp/model/qwen.hpp -Pattern 'void parallel_ranges' -Context 0,25; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l short/* && cat /sys/class/thermal/thermal_zone0/temp'
```

### 20 · Windows

```powershell
Get-Content -Encoding UTF8 src/cpp/model/kv_attention.hpp,src/cpp/model/kv_cache.hpp,tools/int8_eval/kv_bench.py; git diff -- src/cpp/model/qwen.hpp src/cpp/main.cpp
```

### 21 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && for i in $(seq 1 120); do if test -s medium/raw.jsonl; then break; fi; sleep 2; done; test -s medium/raw.jsonl && python3 kv_bench.py long --length 999 --rounds 3 --modes legacy,gqa+neon+head && python3 kv_bench.py quality --quality --modes legacy,gqa,neon,gqa+neon,gqa+neon+head,gqa+neon+head+online,gqa+neon+head+f16,gqa+neon+head+i8,gqa+neon+head+paged && tar -czf quality.tar.gz quality'
```

### 22 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && ls -l short medium; cat /sys/class/thermal/thermal_zone0/temp; date -u'; Get-Content -Encoding utf8 src/cpp/main.cpp | Select-Object -Last 28
```

### 23 · Windows / RK3576

```powershell
New-Item -ItemType Directory -Force results/kv-ablate | Out-Null
scp -r rk3576:/userdata/ai-infra/research/kv-ablate/short results/kv-ablate/
python -c "import json; from statistics import median as m; a=[json.loads(l) for l in open('results/kv-ablate/short/raw.jsonl')];print([(k, [round(m(r[x] for r in a if r['mode']==k),2) for x in ('ttft_ms','tpot_ms','pre_attn_ms','dec_attn_ms')], [next((i+1 for i,(t,v) in enumerate(zip(r['tokens'],a[0]['tokens'])) if t!=v),0) for r in a if r['mode']==k]) for k in dict.fromkeys(r['mode'] for r in a)])"
```

### 24 · Windows / RK3576

```powershell
@'
from pathlib import Path
p = Path("src/cpp/main.cpp")
s = p.read_text(encoding="utf8")
i = s.index("        const double warm_attn")
j = s.index("        };\n        for (size_t i = 0; i < requests.size();", i)
p.write_text(s[:i] + "".join("    "+line if line.strip() else line for line in s[i:j].splitlines(keepends=True)) + s[j:], encoding="utf8", newline="\n")
'@ | python -
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l medium/*; cat /sys/class/thermal/thermal_zone0/temp'
```

### 25 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/kv-ablate/src.tar.gz src/cpp tools/int8_eval/kv_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/kv-ablate/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && tar xzf src.tar.gz && g++ -O3 -std=c++17 -Isrc/cpp tools/int8_eval/kv_test.cpp -o host_test && ./host_test && aarch64-linux-gnu-g++ -O3 -std=c++17 -Isrc/cpp tools/int8_eval/kv_test.cpp -o board_test && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer-check && sha256sum infer infer-check && cmp infer infer-check'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/board_test" build/kv-ablate/
scp build/kv-ablate/board_test rk3576:/userdata/ai-infra/research/kv-ablate/
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 tools/int8_eval/kv_score.py results/int8-mixed/cases.json "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/"
```

### 26 · Windows / RK3576

```powershell
New-Item -ItemType Directory -Force results/kv-ablate | Out-Null
scp -r rk3576:/userdata/ai-infra/research/kv-ablate/medium results/kv-ablate/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && ls -l long; date -u'
```

### 27 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && for i in $(seq 1 300); do if test -s quality.tar.gz; then break; fi; sleep 2; done; test -s quality.tar.gz && chmod +x board_test && ./board_test && sha256sum ../int8-mixed/w60.pack && python3 kv_bench.py dual --length 999 --threads 2 --rounds 3 --modes legacy,gqa+neon+head && python3 kv_bench.py stack --length 359 --rounds 3 --modes gqa+neon+head,gqa+neon+head+f16,gqa+neon+head+i8,gqa+neon+head+online,gqa+neon+head+paged,gqa+neon+head+i8+online+paged'
```

### 28 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l long/*; cat /sys/class/thermal/thermal_zone0/temp'; Get-Content results/kv-ablate/short/raw.jsonl -First 1; Get-Content results/kv-contention/length.jsonl -First 1 | ForEach-Object { $_.Substring(0,420) }; git status --short
```

### 29 · Windows / RK3576

```powershell
python tools/int8_eval/kv_report.py
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l long/* quality/manifest.jsonl; cat /sys/class/thermal/thermal_zone0/temp; date -u'
Get-Content -Encoding utf8 README.md -First 20
```

### 30 · Windows / Linux 虚拟机 / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && for i in $(seq 1 240); do if test -s quality.tar.gz; then break; fi; sleep 2; done; test -s quality.tar.gz && sleep 3 && ls -l quality.tar.gz'
if ($LASTEXITCODE -ne 0) { throw 'missing quality archive' }
scp rk3576:/userdata/ai-infra/research/kv-ablate/quality.tar.gz build/kv-ablate/
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/kv-ablate/quality.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && tar xzf quality.tar.gz && ~/miniforge3/envs/RKLLM-Toolkit/bin/python kv_score.py ../../models/Qwen2.5-0.5B-Instruct cases.json quality quality.json'
if ($LASTEXITCODE -ne 0) { throw 'scoring failed' }
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/quality.json" results/kv-ablate/
tar -xzf build/kv-ablate/quality.tar.gz -C results/kv-ablate quality/manifest.jsonl quality/commands.jsonl
```

### 31 · Windows / RK3576

```powershell
Get-Content results/kv-ablate/summary.csv -First 4; Get-Content -Encoding utf8 docs/int8-mixed.md | Select-String 'w60|困惑度' | Select-Object -First 8; git diff -w -- src/cpp/main.cpp | Select-Object -Last 83; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l long/*; date -u'
```

### 32 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l long/*; date -u'; git ls-remote --heads origin codex/kv-attention-ablation
```

### 33 · Windows / RK3576

```powershell
New-Item -ItemType Directory -Force results/kv-ablate | Out-Null
scp -r rk3576:/userdata/ai-infra/research/kv-ablate/long results/kv-ablate/
python tools/int8_eval/kv_report.py
Get-Content results/kv-ablate/summary.csv | Select-String '(^long|^short.*(legacy|neon\+head))'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l quality/manifest.jsonl; date -u'
```

### 34 · Windows / RK3576

```powershell
python tools/int8_eval/kv_chart.py
Get-Content tools/int8_eval/kv_chart.py -Encoding utf8 | Select-Object -Last 68; Get-Command magick,inkscape -ErrorAction SilentlyContinue; python -c "from importlib.util import find_spec; print(find_spec('playwright'), find_spec('cairosvg'))"
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l quality/manifest.jsonl; date -u'
```

### 35 · Windows / Linux 虚拟机

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && which rsvg-convert; fc-list :lang=zh | head -1; /usr/bin/python3 -c "import gi; gi.require_version(\"Rsvg\", \"2.0\"); from gi.repository import Rsvg; print(Rsvg)"'
python -c "import csv; print(*[(r['mode'],r['first_diff_1based_or_0'],r['kv_bytes']) for r in csv.DictReader(open('results/kv-ablate/summary.csv')) if r['suite']=='medium'])"
```

### 36 · Windows / Linux 虚拟机

```powershell
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 results/kv-ablate/decode.svg "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && /usr/bin/python3 -c "import gi; gi.require_version(\"Rsvg\", \"2.0\"); from gi.repository import Rsvg; Rsvg.Handle.new_from_file(\"decode.svg\").get_pixbuf().savev(\"preview.png\",\"png\",[],[])"'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/preview.png" build/kv-ablate/
```

### 37 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l quality/manifest.jsonl; date -u'; git diff --check -- src/cpp/main.cpp src/cpp/model/qwen.hpp; git status --short --branch
```

### 38 · Windows

```powershell
python -c "import csv; d=list(csv.DictReader(open('results/kv-ablate/summary.csv'))); print(*['| '+r['mode']+' | '+' | '.join(f'{float(r[k]):.2f}' for k in ('ttft_ms','tpot_ms','pre_attn_ms','dec_attn_ms'))+' | '+' | '.join(f'{float(next(x for x in d if x[\"suite\"]==\"medium\" and x[\"mode\"]==r[\"mode\"])[k]):.2f}' for k in ('ttft_ms','tpot_ms','dec_attn_ms'))+' |' for r in d if r['suite']=='short'],sep='\n')"
```

### 39 · Windows

```powershell
Get-Content -Encoding utf8 results/kv-ablate/summary.csv
```

### 40 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l quality/manifest.jsonl; date -u; ls -l quality.tar.gz'
```

### 41 · Windows / Linux 虚拟机 / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && ls -l quality.tar.gz; wc -l quality/manifest.jsonl'
scp rk3576:/userdata/ai-infra/research/kv-ablate/quality.tar.gz build/kv-ablate/
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/kv-ablate/quality.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/kv-ablate && tar xzf quality.tar.gz && ~/miniforge3/envs/RKLLM-Toolkit/bin/python kv_score.py ../../models/Qwen2.5-0.5B-Instruct cases.json quality quality.json'
if ($LASTEXITCODE -ne 0) { throw 'scoring failed' }
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/kv-ablate/quality.json" results/kv-ablate/
tar -xzf build/kv-ablate/quality.tar.gz -C results/kv-ablate quality/manifest.jsonl quality/commands.jsonl
```

### 42 · Windows / RK3576

```powershell
New-Item -ItemType Directory -Force results/kv-ablate | Out-Null
scp -r rk3576:/userdata/ai-infra/research/kv-ablate/dual results/kv-ablate/
python tools/int8_eval/kv_report.py
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l stack/*; date -u; cat /sys/class/thermal/thermal_zone0/temp'
Get-Content results/kv-ablate/summary.csv -First 3
python -c "import json; m=json.load(open('results/kv-ablate/quality.json'))['modes']; print([(k,v['groups']['all']['n'],v['groups']['all']['matches_legacy']) for k,v in m.items()])"
```

### 43 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && for i in $(seq 1 120); do if test -s stack/raw.jsonl && test $(wc -l < stack/raw.jsonl) -eq 18; then break; fi; sleep 2; done; test $(wc -l < stack/raw.jsonl) -eq 18 && python3 kv_bench.py shortdual --threads 2 --rounds 3 --modes legacy,gqa+neon+head && python3 kv_bench.py compact --length 999 --rounds 3 --threads 2 --modes gqa+neon+head,gqa+neon+head+f16,gqa+neon+head+i8'
```

### 44 · Windows / RK3576

```powershell
@'
import json
a=[json.loads(l) for l in open("results/kv-ablate/quality/manifest.jsonl")]
for m in sorted(set(r["mode"] for r in a)):
 d={r["case"]:r["sha256"] for r in a if r["mode"]==m}
 print(m,"matches with neon",sum(r["sha256"]==d[r["case"]] for r in a if r["mode"]=="neon"))
'@ | python -
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l stack/*; date -u'
```

### 45 · Windows

```powershell
Get-Content -Raw -Encoding UTF8 results/kv-ablate/quality.json
```

### 46 · Windows / RK3576

```powershell
New-Item -ItemType Directory -Force results/kv-ablate | Out-Null
scp -r rk3576:/userdata/ai-infra/research/kv-ablate/stack results/kv-ablate/
scp -r rk3576:/userdata/ai-infra/research/kv-ablate/shortdual results/kv-ablate/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l compact/*; date -u'
python tools/int8_eval/kv_report.py
git status --short --branch
```

### 47 · Windows

```powershell
Get-Content -Encoding utf8 results/kv-ablate/summary.csv
```

### 48 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && wc -l compact/*; date -u; cat /sys/class/thermal/thermal_zone0/temp'
Get-ChildItem -Name results/kv-ablate/quality; git diff --stat -- src/cpp/main.cpp src/cpp/model/qwen.hpp README.md
python -m py_compile tools/int8_eval/kv_bench.py tools/int8_eval/kv_chart.py tools/int8_eval/kv_report.py tools/int8_eval/kv_score.py
```

### 49 · Windows / RK3576

```powershell
New-Item -ItemType Directory -Force results/kv-ablate | Out-Null
scp -r rk3576:/userdata/ai-infra/research/kv-ablate/compact results/kv-ablate/
python tools/int8_eval/kv_report.py
python tools/int8_eval/kv_chart.py
Get-Content results/kv-ablate/summary.csv -First 4
@'
import json, os, shlex, subprocess
from kv_bench import BASE, CASES, measure
ids = json.loads(CASES.read_bytes())["long"]
for mode in ["legacy","gqa+neon+head"]:
    ref = next(json.loads(x) for x in open("short/raw.jsonl") if json.loads(x)["mode"]==mode)
    argv = BASE + ["--ids", ",".join(map(str,ids))]
    if mode!="legacy": argv += ["--kv-mode",mode]
    p = subprocess.run(argv,env=dict(os.environ,INT8_EVAL="1"),capture_output=True,check=True)
    r = measure(p.stderr.decode(errors="replace"))
    assert r["tokens"]==ref["tokens"] and r["kv_bytes"]==ref["kv_bytes"]
    print(mode, "single request matches plan")
    with open("standalone.jsonl","a") as f:
        print(json.dumps(dict(mode=mode, command="INT8_EVAL=1 "+shlex.join(argv), **r)),file=f)
for invalid in ["i8+f16","gqa+gqa","plain+neon","paged+","bogus"]:
    p = subprocess.run(["./infer",".","--ids","1","--kv-mode",invalid],capture_output=True)
    assert p.returncode==1 and b"ERROR" in p.stderr
print("invalid options rejected")
'@ | ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/kv-ablate && python3 -'
scp rk3576:/userdata/ai-infra/research/kv-ablate/standalone.jsonl results/kv-ablate/
```

### 50 · Windows

```powershell
@'
import json, csv, math, re
from pathlib import Path
r = Path("results/kv-ablate")
for f in [Path("docs/kv-ablation.md"),Path("docs/kv-ablation-commands.md")]:
    s = f.read_text(encoding="utf8")
    assert "@@" not in s
    for link in re.findall(r"\]\(([^)]+)\)",s.split("## 实际命令")[0]):
        assert (f.parent/link).exists(), link
m=json.loads((r/"quality.json").read_text())["modes"]
assert len(m)==9 and len((r/"quality/manifest.jsonl").read_text().splitlines())==90
for d in m.values():
    assert len(d["cases"])==10 and d["groups"]["all"]["n"]==1868
    assert abs(math.exp(sum(v["nll"] for v in d["cases"].values())/1868)-d["groups"]["all"]["ppl"])<1e-6
print("Links and 90 quality records OK")
'@ | python -
if ($LASTEXITCODE -ne 0) {throw 'Check failed'}
git add -- README.md src/cpp/main.cpp src/cpp/model/qwen.hpp src/cpp/model/kv_attention.hpp src/cpp/model/kv_cache.hpp tools/int8_eval/kv_test.cpp tools/int8_eval/kv_bench.py tools/int8_eval/kv_report.py tools/int8_eval/kv_chart.py tools/int8_eval/kv_score.py docs/kv-ablation.md docs/kv-ablation-commands.md results/kv-ablate
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'Diff check failed'}
git diff --cached --stat; git status --short --branch
```

### 51 · Windows

上一个校验脚本匹配到命令记录中自己的检查语句。将占位符检查限制在正文和命令索引后重新执行。

```powershell
@'
import json, csv, math, re
from pathlib import Path
r = Path("results/kv-ablate")
for f in [Path("docs/kv-ablation.md"),Path("docs/kv-ablation-commands.md")]:
    s = f.read_text(encoding="utf8")
    assert "@@" not in s.split("## 实际命令")[0]
    for link in re.findall(r"\]\(([^)]+)\)",s.split("## 实际命令")[0]):
        assert (f.parent/link).exists(), link
m=json.loads((r/"quality.json").read_text())["modes"]
assert len(m)==9 and len((r/"quality/manifest.jsonl").read_text().splitlines())==90
for d in m.values():
    assert len(d["cases"])==10 and d["groups"]["all"]["n"]==1868
    assert abs(math.exp(sum(v["nll"] for v in d["cases"].values())/1868)-d["groups"]["all"]["ppl"])<1e-6
print("Links and 90 quality records OK")
'@ | python -
if ($LASTEXITCODE -ne 0) {throw 'Check failed'}
git add -- README.md src/cpp/main.cpp src/cpp/model/qwen.hpp src/cpp/model/kv_attention.hpp src/cpp/model/kv_cache.hpp tools/int8_eval/kv_test.cpp tools/int8_eval/kv_bench.py tools/int8_eval/kv_report.py tools/int8_eval/kv_chart.py tools/int8_eval/kv_score.py docs/kv-ablation.md docs/kv-ablation-commands.md results/kv-ablate
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'Diff check failed'}
git diff --cached --stat; git status --short --branch
```

### 52 · Windows

```powershell
git commit -m "Add switchable Qwen KV and CPU attention kernels with RK3576 ablations"
if ($LASTEXITCODE -ne 0) {throw 'Commit failed'}
git push -u origin codex/kv-attention-ablation
if ($LASTEXITCODE -ne 0) {throw 'Push failed'}
git rev-parse HEAD; git ls-remote --heads origin codex/kv-attention-ablation; git status --short --branch
```
