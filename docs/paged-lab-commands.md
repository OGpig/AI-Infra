# 多请求分页实验命令记录

[板测报告](paged-lab.md) · [原始时间戳](../results/paged-lab/raw.jsonl)

分支 `codex/paged-prefix-lab` 基于 `c7f3579`。所有命令从 Windows PowerShell 发起，ssh 的目标为 vm-ai 时在 Linux 编译虚拟机内执行，为 rk3576 时在开发板执行。Windows 在当前工作树的 build/paged-lab 保留可执行文件，仓库仅提交源码和测量数据。首次运行新建独立目录。重做实验时请用新的输出文件名，保留首次采样的数据。板端回归检查复用了之前 kv-ablate 目录下的脚本和短输入参考数据。

| 板端文件 | SHA-256 |
|---|---|
| paged_lab | `d92f3350c5d0a645175608f0fb04e650f462aa236a9344bfe88eb9cecf9da303` |
| ../int8-mixed/cases.json | `48d55d4ca4cce02dc91785c1aa2fd79ca2edecd7b6fa884d29ab8f64c52dcd43` |
| ../int8-mixed/w60.pack | `18d2aa2db74f2044278f91ea8b0e5a6b96ed2ee33c57ec71f43eb5cba73de346` |

## 1 · Windows / Linux 虚拟机 / RK3576

```powershell
git status --short --branch; git log -1 --oneline; Get-Location; Get-Content src/cpp/model/kv_cache.hpp -Encoding utf8 | Select-Object -First 120; Get-Content src/cpp/model/qwen.hpp -Encoding utf8 | Select-Object -Skip 285 -First 70; ssh -o BatchMode=yes -o ConnectTimeout=3 rk3576 'cat /proc/loadavg; head -3 /proc/meminfo; cd /userdata/ai-infra/research && ls -ld *paged* int8-mixed/w60.pack kv-ablate/infer'; ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'hostname; cd ~/Desktop/AI\ Infra && ls -d research/kv-ablate third_party/rknn'
```

## 2 · Windows

```powershell
Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -Skip 91 -First 78; Get-Content -Encoding utf8 src/cpp/io/tokenizer.hpp -First 52; Get-Content -Encoding utf8 src/cpp/main.cpp | Select-Object -Skip 175 -First 71; Get-Content -Encoding utf8 src/cpp/base/common.hpp -First 48; Get-Content src/cpp/model/kv_cache.hpp | Select-Object -Skip 118 -First 14; git worktree list | Select-Object -First 6
```

## 3 · Windows / Linux 虚拟机 / RK3576

```powershell
git switch -c codex/paged-prefix-lab
New-Item -ItemType Directory -Force build/paged-lab,results/paged-lab | Out-Null
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra && mkdir research/paged-lab'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research && mkdir paged-lab'
Get-Content tools/int8_eval/paged_prefix_test.cpp -Encoding utf8; Get-Content src/cpp/io/json.hpp -First 52
```

## 4 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/paged-lab/src.tar.gz src/cpp tools/int8_eval/kv_test.cpp tools/int8_eval/paged_prefix_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/paged-lab/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/paged-lab && tar xzf src.tar.gz && for t in kv_test paged_prefix_test; do g++ -std=c++17 -O3 -Isrc/cpp tools/int8_eval/$t.cpp -o ${t}_host && ./${t}_host && aarch64-linux-gnu-g++ -std=c++17 -O3 -Isrc/cpp tools/int8_eval/$t.cpp -o $t || exit 1; done'
if ($LASTEXITCODE -ne 0) {throw 'test build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/kv_test" "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/paged_prefix_test" build/paged-lab/
scp build/paged-lab/kv_test build/paged-lab/paged_prefix_test rk3576:/userdata/ai-infra/research/paged-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/paged-lab && chmod +x kv_test paged_prefix_test && ./kv_test && ./paged_prefix_test'
```

## 5 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/paged-lab/src.tar.gz src/cpp tools/int8_eval/paged_lab.cpp tools/int8_eval/kv_test.cpp tools/int8_eval/paged_prefix_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/paged-lab/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/paged-lab && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread tools/int8_eval/paged_lab.cpp -Isrc/cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o paged_lab'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/paged_lab" build/paged-lab/
scp build/paged-lab/paged_lab rk3576:/userdata/ai-infra/research/paged-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/paged-lab && chmod +x paged_lab && sha256sum paged_lab ../int8-mixed/cases.json ../int8-mixed/w60.pack && taskset -c 4-7 ./paged_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json > raw.jsonl'
if ($LASTEXITCODE -ne 0) {throw 'board run failed'}
scp rk3576:/userdata/ai-infra/research/paged-lab/raw.jsonl results/paged-lab/
```

## 6 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/paged-lab && head -2 raw.jsonl; wc -l raw.jsonl'; git diff --stat -- src/cpp/model; git status --short
```

## 7 · Windows / Linux 虚拟机 / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/paged-lab && wc -l raw.jsonl; cat /sys/class/thermal/thermal_zone0/temp'; git diff --check -- src/cpp/model/kv_cache.hpp src/cpp/model/qwen.hpp
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/paged-lab && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/infer" build/paged-lab/
scp build/paged-lab/infer rk3576:/userdata/ai-infra/research/paged-lab/
```

## 8 · Windows

```powershell
python tools/int8_eval/paged_report.py; Get-Content results/paged-lab/summary.csv; git status --short --branch
```

## 9 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/paged-lab && chmod +x infer'
@'
import json, subprocess, sys, os
sys.path.insert(0,"../kv-ablate")
from kv_bench import BASE,CASES,measure
ids=json.loads(CASES.read_bytes())["long"]
for mode in ("legacy","gqa+neon+head","gqa+neon+paged"):
    ref=next(json.loads(s) for s in open("../kv-ablate/short/raw.jsonl") if json.loads(s)["mode"]==mode)
    argv=BASE+["--ids",",".join(map(str,ids)),"--kv-mode",mode]
    p=subprocess.run(argv,env=dict(os.environ,INT8_EVAL="1"),capture_output=True,check=True)
    current=measure(p.stderr.decode(errors="replace"))
    assert current["tokens"]==ref["tokens"] and current["kv_bytes"]==ref["kv_bytes"]
    print(mode,"matches previous 24 tokens and KV bytes")
'@ | ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/paged-lab && python3 -'
@'
import json
d=[json.loads(l) for l in open("results/paged-lab/raw.jsonl")]
print("eos count",sum(t in (151645,151643) for r in d for t in r["tokens"]))
for r in d:
 if r["lcp"]==64 and r["rep"]==1 and r["mode"].startswith("share"):
  print(r["mode"],r["request"],[round(t) for t in r["token_ms"]])
'@ | python -
```

## 10 · Windows / Linux 虚拟机

```powershell
python tools/int8_eval/paged_report.py
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 results/paged-lab/timeline.svg "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/paged-lab && /usr/bin/python3 -c "import gi; gi.require_version(\"Rsvg\", \"2.0\"); from gi.repository import Rsvg; Rsvg.Handle.new_from_file(\"timeline.svg\").get_pixbuf().savev(\"preview.png\",\"png\",[],[])"'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/paged-lab/preview.png" build/paged-lab/
```

## 11 · Windows

```powershell
python tools/int8_eval/paged_report.py
if ($LASTEXITCODE -ne 0) { throw 'report validation failed' }
@'
import re
from pathlib import Path
doc=Path("docs/paged-lab.md")
for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
    assert (doc.parent/link).exists(),link
print("links OK")
'@ | python -
if ($LASTEXITCODE -ne 0) { throw 'link validation failed' }
git add -- README.md docs/paged-lab.md docs/paged-lab-commands.md src/cpp/model/kv_cache.hpp src/cpp/model/qwen.hpp tools/int8_eval/paged_prefix_test.cpp tools/int8_eval/paged_lab.cpp tools/int8_eval/paged_report.py results/paged-lab
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'diff check failed' }
git diff --cached --stat; git status --short --branch
```

## 12 · Windows

```powershell
git commit -m "Test request scheduling and immutable KV prefix sharing on RK3576"
if ($LASTEXITCODE -ne 0) { throw 'commit failed' }
git push -u origin codex/paged-prefix-lab
if ($LASTEXITCODE -ne 0) { throw 'push failed' }
git rev-parse HEAD; git ls-remote --heads origin codex/paged-prefix-lab; git status --short --branch
```
