# 原生 KV 常驻与 RKLLM W8A8 对照的三端命令

2026-12-22。实验说明和结果见[对照报告](resident-vs-rk8.md)。所有终端从 Windows PowerShell 发起，每个命令块前设置 `[Console]::OutputEncoding = [Text.Encoding]::UTF8`。SSH 单引号内按目标在 Linux 虚拟机（vm-ai）或 RK3576（rk3576 或 root@192.168.31.153）执行，SCP 传输从 Windows 发起。直接用编辑工具写的代码见同一 Git 提交。命令保留了探测、失败与复查步骤，复跑时需为独占创建的输出和实验目录换名。

虚拟机目录为 `/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8`，开发板目录为 `/userdata/ai-infra/research/resident-vs-rk8`。编译产物和临时检查保存在 Windows 的 `build/resident-vs-rk8`。自研二进制沿用 [KV 常驻版构建](resident-kv-commands.md)，指纹见 [hashes.txt](../results/resident-vs-rk8/hashes.txt)。

板上 Python 为每次推理启动独立 C++ 进程，不覆盖 OMP/GOMP 环境选项并移除已有变量。含完整 ID 的子命令在 [主对照](../results/resident-vs-rk8/pairs.jsonl)、[长输出和绑核](../results/resident-vs-rk8/extended.jsonl)、[上下文上限](../results/resident-vs-rk8/cap4096.jsonl) 各行的 `command` 字段。所有运行先后串行，后两组由等待前组写完的命令触发。

## 1 · Windows、开发板

```powershell
git status --short --branch
git log -4 --oneline --decorate
Get-ChildItem -Name
Get-ChildItem docs -Name
Get-ChildItem tools -Name
Get-ChildItem results -Name
Get-Command ssh,plink,plink.exe,scp,python -ErrorAction SilentlyContinue | Select-Object Name,Source
ssh -o BatchMode=yes -o ConnectTimeout=4 root@192.168.31.153 'uname -a; uptime; free -m; ls /userdata/ai-infra/research; ls /userdata/ai-infra/models'
```

## 2 · Windows、开发板

```powershell
Get-ChildItem -Name tools/int8_eval
Get-Content -Encoding UTF8 docs/int8-eval-dec14.md -TotalCount 70
Get-Content -Encoding UTF8 docs/resident-kv-commands.md -TotalCount 55
ssh root@192.168.31.153 'cd /userdata/ai-infra/research && ls -lh resident-kv int8-dec14 int8-mixed && df -h /userdata; cat /sys/kernel/debug/rknpu/load; cat /sys/class/thermal/thermal_zone*/temp'
```

## 3 · Windows、开发板

```powershell
Get-Content -Encoding utf8 tools/int8_eval/rk.cpp,tools/int8_eval/attention_bench.py,tools/int8_eval/kv_bench.py
git ls-remote origin refs/heads/main
Get-Content docs/workflow.md -TotalCount 45 -Encoding UTF8
ssh rk3576 'cd /userdata/ai-infra/research/resident-kv; ldd ../int8-dec14/rk; ldd ./infer; cat /sys/kernel/debug/rknpu/version; python3 -V; ls -l ../../models/*w8*'
```

## 4 · Windows、Linux 虚拟机、开发板

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=3 vm-ai 'hostname; which aarch64-linux-gnu-g++; cd ~/Desktop/AI\ Infra && ls third_party/rkllm'
if ($LASTEXITCODE -ne 0) {ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=3 vm-ai 'hostname; which aarch64-linux-gnu-g++; cd ~/Desktop/AI\ Infra && ls third_party/rkllm'}
Get-Content tools/int8_eval/board.py -Encoding UTF8
Select-String docs/int8-eval-dec14-commands.md -Pattern 'rk.cpp.*-o |g\+\+.*rk.cpp' | Select-Object -First 3
Get-ChildItem build/resident-kv -Name
Get-ChildItem -Path results/int8-mixed -Name
git status --porcelain; git branch --show-current; git branch --list "*resident-vs*"
ssh rk3576 'ls -lh /usr/lib/*rkllm* /userdata/ai-infra/third_party/rkllm/lib/*; cd /userdata/ai-infra/research; ls -l ../lib; cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; ls /sys/class/devfreq/'
```

## 5 · Windows、开发板

```powershell
Get-Process -Name vmware-vmx,vmware,VirtualBoxVM -ErrorAction SilentlyContinue | Select-Object ProcessName,Path
Get-NetIPAddress -AddressFamily IPv4 | Select-Object IPAddress,InterfaceAlias
Get-Command vmrun -ErrorAction SilentlyContinue
Get-ChildItem -Path 'C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe','F:\ToolsForFuture\*vm*' -ErrorAction SilentlyContinue | Select-Object FullName
Get-ChildItem -Recurse -Path build -Filter rk* | Select-Object -First 25 FullName
ssh rk3576 'cd /userdata/ai-infra; ls -lh bin; ls research/compare*; ls /usr/bin/*++*; ls -lh research/resident-kv/infer; sha256sum research/resident-kv/infer research/int8-dec14/rk /usr/lib/librkllmrt.so; cat /sys/class/devfreq/27700000.npu/governor'
Get-FileHash build/resident-kv/infer
Get-Content third_party/rkllm/include/rkllm.h -Encoding utf8 | Select-Object -First 242
```

## 6 · Windows、开发板

```powershell
Get-ItemProperty -Path 'HKLM:\SOFTWARE\WOW6432Node\VMware, Inc.\VMware Workstation','HKLM:\SOFTWARE\VMware, Inc.\VMware Workstation' -ErrorAction SilentlyContinue | Select-Object InstallPath
Get-Content -LiteralPath "$env:APPDATA\VMware\inventory.vmls" -ErrorAction SilentlyContinue | Select-String '.vmx'
wsl.exe -l -q
Get-ChildItem -Name third_party/rkllm
Get-ChildItem -Name build
ssh rk3576 '/userdata/ai-infra/bin/llm_bench --help 2>&1 | head -40; ls /userdata/ai-infra/research/ttft-dec07; ls /userdata/ai-infra/research/stage-compare-dec07'
Get-ChildItem -Recurse src -Filter '*bench*' | Select-Object FullName
python -c "import json; print([(k,len(v)) for k,v in json.load(open('results/int8-mixed/cases.json')).items()])"
```

## 7 · Windows、开发板

```powershell
& 'F:\App\VMW\vmrun.exe' -T ws list
Get-ChildItem -Path 'F:\' -Name
Get-ChildItem -Path "$env:APPDATA\VMware" -Name
Get-ChildItem -Path 'F:\' -Recurse -Filter '*.vmx' -ErrorAction SilentlyContinue | Select-Object -First 5 FullName
ssh rk3576 'cd /userdata/ai-infra/research/stage-compare-dec07; ./stage-rk --help 2>&1 | head -25; grep -n "stage-rk\|max-context" stage_compare_board.py'
```

## 8 · Windows、开发板

```powershell
Get-ChildItem -Path 'F:\VMWorkStation' -Recurse -Filter '*.vmx' | Select-Object FullName
Get-Content -LiteralPath "$env:APPDATA\VMware\inventory.vmls" -First 20
Get-FileHash build/resident-kv/infer | Select-Object -ExpandProperty Hash
ssh rk3576 'cd /userdata/ai-infra/research/stage-compare-dec07; ./stage-rk --help 2>&1 | head -25; grep -n "stage-rk\|max-context" stage_compare_board.py'
Get-ChildItem -Recurse -Filter '*stage*rk*' | Select-Object -First 10 FullName
```

## 9 · Windows、开发板

```powershell
git switch -c codex/resident-vs-rk8
New-Item -ItemType Directory -Path build/resident-vs-rk8,results/resident-vs-rk8 | Select-Object FullName
ssh rk3576 'mkdir /userdata/ai-infra/research/resident-vs-rk8'
& 'F:\App\VMW\vmrun.exe' -T ws start 'F:\resources\VirtualMachine\VM1\Ubuntu64bit.vmx' nogui
```

## 10 · Windows、Linux 虚拟机

```powershell
& 'F:\App\VMW\vmrun.exe' -T ws getGuestIPAddress 'F:\resources\VirtualMachine\VM1\Ubuntu64bit.vmx'
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=3 vm-ai 'hostname; which aarch64-linux-gnu-g++; cd ~/Desktop/AI\ Infra && ls third_party/rkllm/lib/aarch64'
Get-Content -Encoding UTF8 .gitignore
Get-Content -Encoding UTF8 docs/resident-kv.md | Select-Object -Last 6
```

## 11 · Windows、Linux 虚拟机、开发板

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'mkdir ~/Desktop/AI\ Infra/research/resident-vs-rk8'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 tools/int8_eval/rk.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-vs-rk8 && aarch64-linux-gnu-g++ -std=c++17 -O2 rk.cpp -I../../third_party/rkllm/include -L../../third_party/rkllm/lib/aarch64 -lrkllmrt -o rk'
if ($LASTEXITCODE -ne 0) {throw "build failed"}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/rk" build/resident-vs-rk8/
scp build/resident-vs-rk8/rk build/resident-kv/infer tools/int8_eval/kv_bench.py tools/int8_eval/attention_bench.py rk3576:/userdata/ai-infra/research/resident-vs-rk8/
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && chmod +x rk infer && sha256sum rk infer ../int8-mixed/cases.json ../int8-mixed/w60.pack ../../models/*w8* /usr/lib/librkllmrt.so /usr/lib/librknnrt.so' | Tee-Object -FilePath build/resident-vs-rk8/hashes.txt
Get-FileHash results/int8-mixed/cases.json | Select-Object -ExpandProperty Hash
```

## 12 · Windows、开发板

```powershell
scp tools/int8_eval/board.py tools/int8_eval/resident_pair.py rk3576:/userdata/ai-infra/research/resident-vs-rk8/
ssh -o ServerAliveInterval=15 rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && python3 resident_pair.py pairs.jsonl --lengths 37 103 999 2023 4071 --rounds 3 --steps 24'
```

## 13 · Windows、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl build/resident-vs-rk8/progress.jsonl
@'
import json
for row in map(json.loads,open('build/resident-vs-rk8/progress.jsonl',encoding='utf8')):
    print(row['mode'],row['length'],row['rep'],row['tokens'],len(row['samples']))
    print(str(row['log'])[:1350])
    print(row['marks'][:3])
'@ | python -
Get-Content -Encoding UTF8 docs/int8-mixed.md -First 18
Get-ChildItem -Path results/resident-kv/quality
python -c "import importlib.util as u; print({x:bool(u.find_spec(x)) for x in ['matplotlib','PIL','tokenizers','numpy','pandas','seaborn']})"
Get-ChildItem -Name models
git diff --stat
```

## 14 · Windows、Linux 虚拟机、开发板

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && wc -l pairs.jsonl && ls -l ../../models/Qwen2.5-0.5B-Instruct/ && cat /sys/class/thermal/thermal_zone*/temp'
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra && ls -l models/ && ls -l ~/miniforge3/envs/RKLLM-Toolkit/bin/python'
Get-Content -Encoding utf8 tools/int8_eval/kv_score.py | Select-Object -First 125
Get-Content -Encoding utf8 tools/int8_eval/affine_score.py | Select-Object -First 80
Get-Content -Encoding utf8 tools/int8_eval/resident_report.py | Select-Object -First 110
Get-Content -Encoding utf8 src/cpp/main.cpp | Select-String 'EVAL|eval_mark|topk|step|n_gen|kv-plan' | Select-Object -First 28
```

## 15 · Windows、Linux 虚拟机、开发板

```powershell
ssh rk3576 'cd /userdata/ai-infra/research; ls -l resident-kv/quality/ | head -18; ls int8-affine/rk8*.f32; wc -l resident-vs-rk8/pairs.jsonl'
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra && ls -lh models/Qwen2.5-0.5B-Instruct && ~/miniforge3/envs/RKLLM-Toolkit/bin/python -c "import torch, tokenizers; print(torch.__version__,tokenizers.__version__)"'
Get-Content -Encoding utf8 results/resident-kv/quality/manifest.jsonl -First 1 | ForEach-Object { $_.Substring(0,145) }
Get-Content -Encoding utf8 tools/int8_eval/attention_quality.py | Select-Object -First 68
Get-Content -Encoding utf8 tools/int8_eval/board.py | Select-Object -Skip 43 -First 78
```

## 16 · Windows、Linux 虚拟机

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research && ls resident-kv/quality/ int8-affine/rk8*.f32; ls -l resident-kv/quality.tar.gz'
Get-Content -Encoding utf8 tools/int8_eval/resident_pair_plot.py
Get-ChildItem build/int8-affine -Name; Get-ChildItem -Name build/resident-kv
Get-Content -Encoding utf8 tools/int8_eval/score.py | Select-String "head|norm" | Select-Object -First 12
```

## 17 · Windows、开发板

```powershell
tar -tzf build/resident-kv/quality.tar.gz | Select-Object -First 15
Get-FileHash build/resident-kv/quality.tar.gz | Select-Object -ExpandProperty Hash
Get-Content -Encoding utf8 results/int8-affine/hidden.jsonl -First 1 | ForEach-Object {$_.Substring(0,180)}
Get-Content -Encoding utf8 build/resident-vs-rk8/progress.jsonl | Select-Object -Last 1 | ConvertFrom-Json | Select-Object -ExpandProperty log | Select-Object -Last 12
ssh rk3576 'wc -l /userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl; free -m'
```

## 18 · Windows、Linux 虚拟机

```powershell
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 tools/int8_eval/resident_pair_quality.py tools/int8_eval/kv_score.py results/int8-affine/hidden.jsonl results/int8-mixed/cases.json build/resident-kv/quality.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-vs-rk8 && tar xzf quality.tar.gz && ~/miniforge3/envs/RKLLM-Toolkit/bin/python resident_pair_quality.py'
if ($LASTEXITCODE -ne 0) {throw "quality evaluation failed"}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/quality.json" results/resident-vs-rk8/
```

## 19 · Windows、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl build/resident-vs-rk8/progress.jsonl
@'
import json
for r in map(json.loads, open('build/resident-vs-rk8/progress.jsonl',encoding='utf-8')):
    m=r["marks"]
    print(r["length"],r["mode"],r["rep"],round((m[2][1]-r['launch'])/1e9,3),r['tokens'][:6],len(r['samples']),[s for s in r['log'] if "RK_RESULT" in s or "NATIVE_KV" in s][:1])
'@ | python -
git status -sb
```

## 20 · Windows、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl build/resident-vs-rk8/progress.jsonl
@'
from pathlib import Path
p=Path("build/resident-vs-rk8/progress.jsonl")
r=p.read_bytes().splitlines(keepends=True)
print(len(r))
p.with_name("sample.jsonl").write_bytes(b"".join(r[:len(r)//6*6]))
'@ | python -
python tools/int8_eval/resident_pair_report.py build/resident-vs-rk8/sample.jsonl
Get-Content -Encoding UTF8 build/resident-vs-rk8/summary.csv
Get-Content -Encoding UTF8 build/resident-vs-rk8/hashes.txt
```

## 21 · Windows、开发板

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8; wc -l pairs.jsonl; cat /sys/kernel/debug/rknpu/load; free -m; cat /sys/class/thermal/thermal_zone*/temp'
Get-Content README.md -Encoding utf8 | Select-String "resident-kv|npu-resident|原生 KV|原生KV|混合 INT8|W8A8" | Select-Object -First 10
Get-Content -Encoding utf8 src/cpp/npu/attention.hpp | Select-String -Pattern "width=|width =|while\(width" -Context 1,1
git diff -- tools/int8_eval/rk.cpp
```

## 22 · Windows、开发板

```powershell
Get-Content -Encoding utf8 README.md | Select-Object -First 35
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8; wc -l pairs.jsonl; cat /sys/kernel/debug/rknpu/load; free -m'
Get-ChildItem 'build/resident-vs-rk8' | Select-Object Name,Length
Get-Content -Encoding utf8 .gitattributes
```

## 23 · Windows、开发板

```powershell
ssh -o ServerAliveInterval=15 rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && for i in $(seq 1 180); do if [ $(wc -l < pairs.jsonl) -eq 30 ]; then python3 resident_pair.py extended.jsonl --lengths 103 --rounds 3 --steps 96 --modes rk8 resident rk8-bound; exit $?; fi; sleep 4; done; exit 1'
```

## 24 · Windows、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl build/resident-vs-rk8/progress.jsonl
@'
import json
from pathlib import Path
p=Path("build/resident-vs-rk8/progress.jsonl")
r=p.read_bytes().splitlines(keepends=True)
print(len(r))
p.with_name("sample.jsonl").write_bytes(b"".join(r[:len(r)//6*6]))
for line in r[24:]:
    x=json.loads(line)
    print(x["mode"],x["rc"],str(x["log"])[:400])
'@ | python -
python tools/int8_eval/resident_pair_report.py build/resident-vs-rk8/sample.jsonl
Get-Content -Encoding UTF8 build/resident-vs-rk8/summary.csv | Select-Object -Last 2
Get-Content -Encoding UTF8 results/exp-20261206-qwen05b_conversion.json | Select-String -Pattern 'length|context|4096' | Select-Object -First 4 | ForEach-Object { $_.Line.Substring(0,[Math]::Min($_.Line.Length,160)) }
git diff --check -- tools/int8_eval/board.py tools/int8_eval/rk.cpp
```

## 25 · Windows、开发板

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8; wc -l pairs.jsonl; cat /sys/kernel/debug/rknpu/load; free -m'
Get-Content -Encoding utf8 tools/int8_eval/plot.py | Select-Object -First 56
Get-Content -Encoding utf8 tools/int8_eval/resident_pair.py -TotalCount 40
git status -sb
```

## 26 · Windows、Linux 虚拟机、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl build/resident-vs-rk8/progress.jsonl
@'
import json
for r in list(map(json.loads,open('build/resident-vs-rk8/progress.jsonl',encoding='utf-8')))[18:]:
    m=r["marks"]
    print(r["length"],r["mode"],r["rep"],[round((b[1]-a[1])/1e6) for a,b in zip(m[2:],m[3:])],r["tokens"][:9])
    if r["mode"]=="rk8":print(r["log"][:5])
'@ | python -
Get-ChildItem -Name results/resident-vs-rk8
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra && sha256sum models/Qwen2.5-0.5B-Instruct/model.safetensors models/Qwen2.5-0.5B-Instruct/tokenizer.json'
```

## 27 · Windows、开发板

```powershell
ssh -o ServerAliveInterval=15 rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && for i in $(seq 1 150); do if [ -f extended.jsonl ] && [ $(wc -l < extended.jsonl) -eq 9 ]; then python3 resident_pair.py cap4096.jsonl --lengths 103 --rounds 3 --steps 24 --modes rk8 --context 4096; exit $?; fi; sleep 5; done; exit 1'
```

## 28 · Windows、Linux 虚拟机、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl build/resident-vs-rk8/progress.jsonl
@'
import json
from pathlib import Path
p=Path("build/resident-vs-rk8/progress.jsonl")
data=list(map(json.loads,p.read_bytes().splitlines()))
outputs={}
for row in data:
    group=outputs.setdefault(row["length"],{})
    assert group.setdefault(row["mode"],row["tokens"])==row["tokens"]
p.with_name("ids.json").write_text(json.dumps(outputs,indent=2))
for n,d in outputs.items():
    print(n, len(d), next((i for i,(a,b) in enumerate(zip(d['resident'],d['rk8'])) if a!=b),24))
'@ | python -
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-vs-rk8/ids.json "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/"
@'
import json
from pathlib import Path
from tokenizers import Tokenizer
tok=Tokenizer.from_file("../../models/Qwen2.5-0.5B-Instruct/tokenizer.json")
outputs=json.loads(Path("ids.json").read_bytes())
examples={n:{s:tok.decode(arr,skip_special_tokens=False) for s,arr in group.items()} for n,group in outputs.items()}
Path("examples.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2)+chr(10))
'@ | ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-vs-rk8 && ~/miniforge3/envs/RKLLM-Toolkit/bin/python -'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/examples.json" results/resident-vs-rk8/
Get-Content -Encoding UTF8 results/resident-vs-rk8/examples.json
```

## 29 · Windows、开发板

```powershell
Copy-Item -LiteralPath build/resident-vs-rk8/hashes.txt -Destination results/resident-vs-rk8/hashes.txt
@'
from pathlib import Path
p = Path('results/resident-vs-rk8/hashes.txt')
s = p.read_text(encoding='utf-8-sig')
s += 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  VM:models/Qwen2.5-0.5B-Instruct/model.safetensors'+chr(10)
s += 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  VM:models/Qwen2.5-0.5B-Instruct/tokenizer.json'+chr(10)
p.write_bytes(s.encode('utf-8'))
'@ | python -
python -m py_compile tools/int8_eval/board.py tools/int8_eval/resident_pair.py tools/int8_eval/resident_pair_quality.py tools/int8_eval/resident_pair_plot.py tools/int8_eval/resident_pair_report.py
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8; ./rk dummy 1,2 511; echo default_context_status=$?; EVAL_RK_CONTEXT=-1 ./rk dummy 1,2 24; echo invalid_context_status=$?; wc -l pairs.jsonl'
git diff --stat; git status --short
```

## 30 · Windows、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/pairs.jsonl results/resident-vs-rk8/
python tools/int8_eval/resident_pair_report.py
Get-Content -Encoding utf8 results/resident-vs-rk8/summary.csv | Select-Object -Last 2
python tools/int8_eval/resident_pair_plot.py
@'
import json,csv
from pathlib import Path
from PIL import Image
root=Path('results/resident-vs-rk8')
ids=json.loads(Path('build/resident-vs-rk8/ids.json').read_bytes())
for r in map(json.loads,(root/'pairs.jsonl').read_bytes().splitlines()):
    assert r['tokens']==ids[str(r['length'])][r['mode']]
for name in ['latency','resources','gaps']:
    img=Image.open(root/(name+'.png'))
    img.thumbnail((960,500))
    img.save('build/resident-vs-rk8/'+name+'.png')
rows=list(csv.DictReader((root/'summary.csv').open()))
for a,b in zip(rows[::2],rows[1::2]):
    print(a['length'],*[round(100*(1-float(a[k])/float(b[k])),1) for k in ['ttft_ms','tpot_ms','start_first_ms','dec_cpu']],round(float(b['tpot_ms'])/float(a['tpot_ms']),2))
'@ | python -
```

## 31 · Windows

```powershell
@'
import json,csv
from pathlib import Path
from PIL import Image
root=Path('results/resident-vs-rk8')
outputs={}
for r in map(json.loads,(root/'pairs.jsonl').read_bytes().splitlines()):
    group=outputs.setdefault(r["length"],{})
    mode=r["mode"]
    if group.setdefault(mode,r["tokens"])!=r["tokens"]:
        group[mode+"-rep"+str(r["rep"])]=r["tokens"]
        print("difference",r["length"],mode,r["rep"],[i+1 for i,(x,y) in enumerate(zip(group[mode],r['tokens'])) if x!=y])
Path('build/resident-vs-rk8/ids.json').write_text(json.dumps(outputs,indent=2))
for name in ['latency','resources','gaps']:
    img=Image.open(root/(name+'.png'))
    img.thumbnail((960,500))
    img.save('build/resident-vs-rk8/'+name+'.png')
rows=list(csv.DictReader((root/'summary.csv').open()))
for a,b in zip(rows[::2],rows[1::2]):
    print(a['length'],*[round(100*(1-float(a[k])/float(b[k])),1) for k in ['ttft_ms','tpot_ms','start_first_ms','dec_cpu']],round(float(b['tpot_ms'])/float(a['tpot_ms']),2))
'@ | python -
```

## 32 · Windows、Linux 虚拟机、开发板

```powershell
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-vs-rk8/ids.json "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/"
@'
import json
from pathlib import Path
from tokenizers import Tokenizer
tok=Tokenizer.from_file("../../models/Qwen2.5-0.5B-Instruct/tokenizer.json")
outputs=json.loads(Path("ids.json").read_bytes())
examples={n:{s:tok.decode(arr,skip_special_tokens=False) for s,arr in group.items()} for n,group in outputs.items()}
Path("examples.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2)+chr(10))
'@ | ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-vs-rk8 && ~/miniforge3/envs/RKLLM-Toolkit/bin/python -'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/examples.json" results/resident-vs-rk8/
Get-Content -Encoding UTF8 results/resident-vs-rk8/examples.json
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8; wc -l extended.jsonl; free -m'
```

## 33 · Windows、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/extended.jsonl results/resident-vs-rk8/
python tools/int8_eval/resident_pair_report.py results/resident-vs-rk8/extended.jsonl --modes resident rk8 rk8-bound --prefix extended-
Get-Content results/resident-vs-rk8/extended-summary.csv
@'
import json,statistics
from pathlib import Path
for row in map(json.loads,Path('results/resident-vs-rk8/extended.jsonl').read_bytes().splitlines()):
    m=row['marks'][2:]
    gaps=[round((b[1]-a[1])/1e6,2) for a,b in zip(m,m[1:])]
    print(row['mode'],row['rep'],gaps[24:27],max(gaps),gaps.index(max(gaps))+1,statistics.median(gaps))
'@ | python -
git status --short
```

## 34 · Windows、Linux 虚拟机、开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-vs-rk8/cap4096.jsonl results/resident-vs-rk8/
python tools/int8_eval/resident_pair_report.py results/resident-vs-rk8/cap4096.jsonl --modes rk8 --prefix cap4096-
Get-Content results/resident-vs-rk8/cap4096-summary.csv
Get-ChildItem results/resident-vs-rk8/ | Select-Object Name,Length
git status --short --branch
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'who; uptime'
git remote -v
```

## 35 · Windows

```powershell
& 'F:\App\VMW\vmrun.exe' -T ws stop 'F:\resources\VirtualMachine\VM1\Ubuntu64bit.vmx' soft
& 'F:\App\VMW\vmrun.exe' -T ws list
@'
import json, csv, re
from pathlib import Path
root=Path('results/resident-vs-rk8')
trials=[json.loads(row) for name in ('pairs','extended','cap4096') for row in (root/(name+'.jsonl')).read_bytes().splitlines()]
assert len(trials)==42 and all(a['marks'][-1][1]<b['launch'] for a,b in zip(trials,trials[1:]))
assert all(r['rc']==0 and r['steps']==len(r['tokens']) for r in trials)
for n in (37,103,999,2023,4071):
    rows=[r for r in trials if r['length']==n]
    assert len({r['command'].split('--ids ')[-1] if r['mode']=='resident' else r['command'].split()[-2] for r in rows})==1
for key in ('resident','rk8'):
    score=json.loads((root/'quality.json').read_bytes())[key]
    assert score['groups']['all']['n']==1868
print('42 valid runs, no overlapping token time windows, 5 matched inputs, quality checked')
print('git files',len(list(root.iterdir())))
'@ | python -
git diff --check -- README.md tools/int8_eval/rk.cpp tools/int8_eval/board.py
git status -sb
```

## 36 · Windows

```powershell
@'
import re
from pathlib import Path
for fn in ('resident-vs-rk8.md','resident-vs-rk8-commands.md'):
    text=Path('docs',fn).read_text(encoding='utf-8').split(chr(96)*3+'powershell')[0]
    for link in re.findall(r'\]\(([^)]+)\)',text):
        assert (Path('docs')/link).is_file(),link
print("report links OK")
'@ | python -
git add -- README.md docs/resident-vs-rk8.md docs/resident-vs-rk8-commands.md results/resident-vs-rk8 tools/int8_eval/board.py tools/int8_eval/rk.cpp tools/int8_eval/resident_pair.py tools/int8_eval/resident_pair_plot.py tools/int8_eval/resident_pair_quality.py tools/int8_eval/resident_pair_report.py
git diff --cached --stat
git diff --cached --check
```

## 37 · Windows

```powershell
git commit -m "Benchmark resident KV against RKLLM W8A8 across prompt lengths on RK3576"
if ($LASTEXITCODE -ne 0) {throw "commit failed"}
git push -u origin codex/resident-vs-rk8
if ($LASTEXITCODE -ne 0) {throw "push failed"}
git rev-parse HEAD
git ls-remote origin refs/heads/codex/resident-vs-rk8
git status --short --branch
```

## 并行核对归档质量记录 · Windows

```powershell
Get-Content -Encoding UTF8 docs/resident-kv.md | Select-Object -Last 28
Get-ChildItem -Name results/resident-kv
Get-ChildItem -Name results/int8-mixed
Get-ChildItem -Name tools/int8_eval
Get-ChildItem -Name results/attention-npu,results/int8-dec14
Get-Content -Encoding UTF8 docs/attention-npu.md | Select-Object -Last 29
Get-Content -Encoding UTF8 docs/int8-eval-dec14.md | Select-String 'PPL|困惑|logit|语料|标签|中文|英语|隐藏|约束'
Get-Content -Encoding UTF8 tools/int8_eval/attention_quality.py
Get-Content -Encoding UTF8 docs/int8-mixed.md,docs/int8-affine.md | Select-String 'RKLLM|W8A8|目标|1868'
Get-Content -Encoding UTF8 tools/int8_eval/kv_score.py
@'
import json
for f in ['results/int8-mixed/mixed-score.json','results/attention-npu/quality_neon.json','results/int8-affine/score.json']:
    a=json.load(open(f,encoding='utf-8'))
    print(f,a.keys(),str(a)[:1200])
'@ | python -
Get-ChildItem -Name results/int8-affine
Get-Content -Encoding UTF8 tools/int8_eval/affine_score.py | Select-String 'weight|hidden|target'
@'
import json,glob
for f in glob.glob('results/int8-affine/*score*'):
    a=json.load(open(f,encoding='utf-8'))
    print(f,a.keys(),a['groups'].keys(),a['cases']['zh'].keys())
for f in glob.glob('results/int8-affine/*hidden*'):
    a=json.loads(next(open(f,encoding='utf-8')))
    print(f,a.keys(),str(a)[:300])
'@ | python -
@'
from pathlib import Path
import json
def load(p):return json.loads(Path('results/'+p).read_bytes())
def rows(p,mode):
    rs=[json.loads(t) for t in Path('results/'+p).read_bytes().splitlines()]
    return {r['case']:r for r in rs if r.get('mode',r.get('name'))==mode}
a=rows('resident-kv/quality/manifest.jsonl','npu-resident')
b=rows('attention-npu/quality_neon/manifest.jsonl','npu')
c=rows('int8-affine/hidden.jsonl','rk8')
assert a.keys()==b.keys()==c.keys() and len(a)==10
x=load('attention-npu/quality_neon.json')['modes']['npu']
y=load('int8-affine/affine-score.json')
for k in a:
    assert a[k]['sha256']==b[k]['sha256']
    assert a[k]['ids']==b[k]['ids']==list(map(int,c[k]['argv'][2].split(',')))==load('int8-affine/cases.json')[k]
    print(k, x['cases'][k]['ppl'],y['cases'][k]['rk8']['ppl'])
for k,group in [('all','all'),('zh','all_zh'),('wiki','all_wiki')]:
    l=x['groups'][k];r=y['groups'][group]['rk8']
    print(k, l, r, 'delta%', 100*(l['ppl']/r['ppl']-1))
'@ | python -
```

## 并行检查绘图排版 · Windows

```powershell
Get-Content -Encoding utf8 tools/int8_eval/kv_chart.py -TotalCount 115
Get-ChildItem -Name build/resident-vs-rk8
python -c "import matplotlib as m;from matplotlib.font_manager import fontManager;print(m.__version__);print([f.name for f in fontManager.ttflist if 'YaHei' in f.name])"
@'
import csv,pathlib
p=pathlib.Path('build/resident-vs-rk8/plot-test')
p.mkdir(exist_ok=True)
with (p/'summary.csv').open('w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow('length,mode,ttft_ms,start_first_ms,tpot_ms,dec_cpu,dec_rss_mib,dec_npu0,dec_npu1'.split(','))
    for n in [37,103,999,2023,4071]:
        for m,t in [('resident',1),('rk8',1.13)]:
            wr.writerow([n,m,11*n*t,11*n*t+4834,66*t+.01*n,0.72*t,923*t,32*t,14 if t==1 else 0])
'@ | python -
python tools/int8_eval/resident_pair_plot.py build/resident-vs-rk8/plot-test
python -c "from PIL import Image; from pathlib import Path; p=Path('build/resident-vs-rk8/plot-test'); [Image.open(p/(n+'.png')).resize((1000,472)).save(p/(n+'-preview.png')) for n in ('latency','resources')]"
```
