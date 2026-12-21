# RK3576 连续合批实验命令

[实验报告](serving-lab.md) · [原始记录](../results/serving-lab)

分支 `codex/serving-ablation` 基于 `b3a4579`。Windows 工作树的 build/serving-lab 保存源码归档与交叉编译产物，虚拟机在 /home/tronlong/Desktop/AI Infra/research/serving-lab 编译，RK3576 在 /userdata/ai-infra/research/serving-lab 运行。ssh 参数使用本次 NAT 地址与已登记的虚拟机密钥别名。PowerShell 命令在 Windows 执行，ssh 后的命令和管道传入的代码在对应机器执行。以下按命令启动先后列出，板端每次只运行一个推理程序。重测请更换输出文件名，避免覆盖首轮数据。

| 板端二进制 | 来源及实验 | SHA-256 |
|---|---|---|
| serving_lab | def3629，主测 | 4e70f9783364de3a44866ef5cc0188b6652b1676b8de2809ab2566df7a9e17c4 |
| serving_supp | e9eb313，tune 与 long | b44cfcc4764f959e77eb7ec46b693aff8431d3f732b0fa5a2ddbc6c544b1c34d |
| serving_final | 1bf4de1，aligned | 61b2ebca5d2880b427c181ca218aa9011675be46bae781cc84c7e2dba7e59a41 |
| serving_eos | 最新版，新增 eos，兼容前面全部模式 | 045ee003d78d8d38290f719d347f400cdd67932b114e93609386f205423e7516 |

w60.pack 的 SHA-256 是 `18d2aa2db74f2044278f91ea8b0e5a6b96ed2ee33c57ec71f43eb5cba73de346`，cases.json 的 SHA-256 是 `48d55d4ca4cce02dc91785c1aa2fd79ca2edecd7b6fa884d29ab8f64c52dcd43`。在板端实验目录可用以下命令重测 EOS。标准输出是供复核脚本读取的 JSONL，标准错误是进度。

```sh
taskset -c 4-7 ./serving_eos ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json eos 32 3
```

## 1 · Windows / Linux 虚拟机 / RK3576

```powershell
git status --short --branch; git log -1 --oneline; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/paged-lab && ls ../int8-mixed/w60.pack; cat /proc/loadavg; head -3 /proc/meminfo'; ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/paged-lab && hostname; which aarch64-linux-gnu-g++'; Get-Content src/cpp/npu/backend.hpp -Encoding UTF8 | Select-Object -Skip 41 -First 85; Get-Content src/cpp/npu/backend.hpp -Encoding UTF8 | Select-Object -Skip 193 -First 66; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 384 -First 48; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 519 -First 17
```

## 2 · Windows / Linux 虚拟机 / RK3576

```powershell
git switch -c codex/serving-ablation; New-Item -ItemType Directory -Force build/serving-lab,results/serving-lab | Out-Null; ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra && mkdir research/serving-lab'; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research && mkdir serving-lab'; Get-Content -Encoding utf8 src/cpp/npu/backend.hpp | Select-Object -Skip 178 -First 15; Get-Content src/cpp/model/kv_cache.hpp -Encoding utf8 | Select-Object -First 164
```

## 3 · Windows

```powershell
git diff -- src/cpp/npu/backend.hpp; Get-Content -Encoding utf8 src/cpp/model/kv_cache.hpp | Select-Object -First 156; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 324 -First 35
```

## 4 · Windows

```powershell
Get-Content tools/int8_eval/serving_eviction.hpp -Encoding utf8; Get-Content src/cpp/model/kv_cache.hpp -Encoding utf8 | Select-Object -Skip 158 -First 78
```

## 5 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/serving-lab/test.tar.gz src/cpp tools/int8_eval/kv_test.cpp tools/int8_eval/paged_prefix_test.cpp tools/int8_eval/serving_cache_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/serving-lab/test.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-lab && tar xzf test.tar.gz && for t in kv_test paged_prefix_test serving_cache_test; do g++ -std=c++17 -O3 -Isrc/cpp tools/int8_eval/$t.cpp -o ${t}_host && ./${t}_host && aarch64-linux-gnu-g++ -std=c++17 -O3 -Isrc/cpp tools/int8_eval/$t.cpp -o $t || exit 1; done'
if ($LASTEXITCODE -ne 0) {throw 'test failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/kv_test" "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/paged_prefix_test" "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/serving_cache_test" build/serving-lab/
scp build/serving-lab/kv_test build/serving-lab/paged_prefix_test build/serving-lab/serving_cache_test rk3576:/userdata/ai-infra/research/serving-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && chmod +x kv_test paged_prefix_test serving_cache_test && ./kv_test && ./paged_prefix_test && ./serving_cache_test'
```

## 6 · Windows

```powershell
Get-Content -Raw -Encoding UTF8 tools/int8_eval/paged_lab.cpp
```

## 7 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/serving-lab/src.tar.gz src/cpp tools/int8_eval/kv_test.cpp tools/int8_eval/paged_prefix_test.cpp tools/int8_eval/serving_cache_test.cpp tools/int8_eval/serving_lab.cpp tools/int8_eval/serving_eviction.hpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/serving-lab/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-lab && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -std=c++17 -O3 -fopenmp -pthread tools/int8_eval/serving_lab.cpp -Isrc/cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o serving_lab'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/serving_lab" build/serving-lab/
scp build/serving-lab/serving_lab rk3576:/userdata/ai-infra/research/serving-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && chmod +x serving_lab && sha256sum serving_lab ../int8-mixed/w60.pack ../int8-mixed/cases.json'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json batch 64 3 > batch64.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json priority 64 3 > priority64.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json chunk 16 3 > chunk16.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json chunk 32 3 > chunk32.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json chunk 64 3 > chunk64.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json arrival 32 3 > arrival32.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json page 64 3 > page64.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json pool 32 3 > pool32.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json eviction 32 3 > eviction32.jsonl && taskset -c 4-7 ./serving_lab ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json cow 64 3 > cow64.jsonl'
```

## 8 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; head -c 850 batch64.jsonl; cat /sys/class/thermal/thermal_zone0/temp'
```

## 9 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; cat /sys/class/thermal/thermal_zone0/temp'
scp rk3576:/userdata/ai-infra/research/serving-lab/batch64.jsonl results/serving-lab/
@'
from statistics import median
import json
a=[json.loads(l) for l in open("results/serving-lab/batch64.jsonl")]
for k in ("m1","m2","m4"):
 s=[r for r in a if r["mode"]==k]
 print(k, [round(median(r[i] for r in s),2) for i in ("ms","decode_trunk_ms","decode_runs","head_runs")],all([u["digest"] for u in r["requests"]]==[u["digest"] for u in a[0]["requests"]] for r in s))
'@ | python -
```

## 10 · Windows / RK3576

```powershell
Get-Content src/cpp/model/kv_cache.hpp -Encoding utf8 | Select-Object -Skip 229 -First 38; git diff --check -- src/cpp/model/kv_cache.hpp src/cpp/model/qwen.hpp src/cpp/npu/backend.hpp; git status --short --branch; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; date -u'
```

## 11 · Windows / RK3576

```powershell
git add -- src/cpp/model/qwen.hpp src/cpp/model/kv_cache.hpp src/cpp/npu/backend.hpp tools/int8_eval/serving_cache_test.cpp tools/int8_eval/serving_eviction.hpp tools/int8_eval/serving_lab.cpp
git diff --cached --check
if ($LASTEXITCODE -eq 0) {git commit -m "Add multi-request Decode, shared NPU small batches and paged serving experiments"}
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; date -u'
```

## 12 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/serving-lab/supp.tar.gz src/cpp tools/int8_eval/kv_test.cpp tools/int8_eval/paged_prefix_test.cpp tools/int8_eval/serving_cache_test.cpp tools/int8_eval/serving_lab.cpp tools/int8_eval/serving_eviction.hpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/serving-lab/supp.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-lab && tar xzf supp.tar.gz && aarch64-linux-gnu-g++ -std=c++17 -O3 -fopenmp -pthread tools/int8_eval/serving_lab.cpp -Isrc/cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o serving_supp'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/serving_supp" build/serving-lab/
scp build/serving-lab/serving_supp rk3576:/userdata/ai-infra/research/serving-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && chmod +x serving_supp && sha256sum serving_supp ../int8-mixed/w60.pack ../int8-mixed/cases.json'
if ($LASTEXITCODE -ne 0) {throw 'supp failed'}
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && for i in $(seq 1 360); do if test -s cow64.jsonl && test $(wc -l < cow64.jsonl) -eq 12; then break; fi; sleep 2; done; test $(wc -l < cow64.jsonl) -eq 12 && sleep 2 && taskset -c 4-7 ./serving_supp ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json tune 32 3 > tune32.jsonl && taskset -c 4-7 ./serving_supp ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json long 64 1 > long64.jsonl'
```

## 13 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; cat /sys/class/thermal/thermal_zone0/temp'
```

## 14 · Windows / RK3576

```powershell
scp rk3576:/userdata/ai-infra/research/serving-lab/priority64.jsonl results/serving-lab/
scp rk3576:/userdata/ai-infra/research/serving-lab/chunk16.jsonl results/serving-lab/
scp rk3576:/userdata/ai-infra/research/serving-lab/chunk32.jsonl results/serving-lab/
scp rk3576:/userdata/ai-infra/research/serving-lab/chunk64.jsonl results/serving-lab/
@'
import json,statistics as st
from pathlib import Path
for p in sorted(Path("results/serving-lab").glob("*.jsonl")):
 a=[json.loads(x) for x in p.read_text().splitlines()]
 for m in sorted(set(r["mode"] for r in a)):
  b=[r for r in a if r["mode"]==m]
  print(p.stem,m,len(b),[round(st.median(f(r) for r in b),1) for f in (lambda r:r["ms"],lambda r:st.mean(q["marks"][0] for q in r["requests"]),lambda r:max(q["marks"][0] for q in r["requests"]),lambda r:max(y-x for q in r["requests"] for x,y in zip(q["marks"],q["marks"][1:])))])
'@ | python -
```

## 15 · Windows

```powershell
Get-Content -Encoding utf8 tools/int8_eval/serving_lab.cpp,tools/int8_eval/serving_eviction.hpp; git diff b3a4579 -- src/cpp/model/qwen.hpp src/cpp/model/kv_cache.hpp src/cpp/npu/backend.hpp
```

## 16 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; date -u'
```

## 17 · Windows / RK3576

```powershell
scp rk3576:/userdata/ai-infra/research/serving-lab/arrival32.jsonl results/serving-lab/
@'
import sys
sys.path.insert(0,"tools/int8_eval")
import serving_report as s
from statistics import median
ref={}
for tag in list(s.FILES)[:6]:
 for m in s.FILES[tag]:
  rows=[s.validate(r,ref) for r in s.read(tag) if r['mode']==m]
  print(tag,m,*[round(median(x[k] for x in rows),2) for k in ('ms','avg_ttft','last_ttft','avg_tpot','p95_gap','max_gap','kv_mib','decode_ms','head_ms')])
'@ | python -
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; date -u'
```

## 18 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; date -u; cat /sys/class/thermal/thermal_zone0/temp'
scp rk3576:/userdata/ai-infra/research/serving-lab/page64.jsonl results/serving-lab/
@'
import sys
sys.path.insert(0,"tools/int8_eval")
import serving_report as s
from statistics import median
ref={}
for m in s.FILES["page64"]:
 rows=[s.validate(r,ref) for r in s.read("page64") if r["mode"]==m]
 print(m,len(rows),[round(median(x[k] for x in rows),2) for k in ("ms","avg_ttft","kv_mib","pre_rows","pre_calls")])
'@ | python -
```

## 19 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l *.jsonl; date -u'; git status --short --branch; Get-Content tools/int8_eval/serving_cache_test.cpp -Encoding utf8 | Select-Object -First 70
```

## 20 · Windows

```powershell
git add -- tools/int8_eval/serving_lab.cpp; git commit -m "Add staggered M2 vs M4 and mixed output length controls"
```

## 21 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/serving-lab/final.tar.gz src/cpp tools/int8_eval/kv_test.cpp tools/int8_eval/paged_prefix_test.cpp tools/int8_eval/serving_cache_test.cpp tools/int8_eval/serving_lab.cpp tools/int8_eval/serving_eviction.hpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/serving-lab/final.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-lab && tar xzf final.tar.gz && aarch64-linux-gnu-g++ -std=c++17 -O3 -fopenmp -pthread tools/int8_eval/serving_lab.cpp -Isrc/cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o serving_final'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/serving_final" build/serving-lab/
scp build/serving-lab/serving_final rk3576:/userdata/ai-infra/research/serving-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && chmod +x serving_final && sha256sum serving_final ../int8-mixed/w60.pack ../int8-mixed/cases.json'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && for i in $(seq 1 300); do if test -s long64.jsonl && test $(wc -l < long64.jsonl) -eq 3; then break; fi; sleep 2; done; test $(wc -l < long64.jsonl) -eq 3 && sleep 2 && taskset -c 4-7 ./serving_final ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json aligned 64 3 > aligned64.jsonl'
```

## 22 · Windows / RK3576

```powershell
scp rk3576:/userdata/ai-infra/research/serving-lab/pool32.jsonl results/serving-lab/
@'
import sys
sys.path.insert(0,"tools/int8_eval")
import serving_report as s
from statistics import median
ref={}
for m in s.FILES["pool32"]:
 data=[s.validate(r,ref) for r in s.read("pool32") if r["mode"]==m]
 print(m,len(data),[round(median(x[k] for x in data),2) for k in ("ms","avg_ttft","last_ttft","max_wait","kv_mib","peak_pages","max_live","deferred_rounds")])
'@ | python -
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l eviction32.jsonl; date -u'
```

## 23 · Windows / Linux 虚拟机 / RK3576

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-lab && aarch64-linux-gnu-g++ -std=c++17 -O3 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer && aarch64-linux-gnu-g++ -std=c++17 -O3 -fopenmp -pthread ../paged-lab/tools/int8_eval/paged_lab.cpp -Isrc/cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o paged_check'
if ($LASTEXITCODE -ne 0) {throw 'regression compile failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/infer" build/serving-lab/
scp build/serving-lab/infer rk3576:/userdata/ai-infra/research/serving-lab/
```

## 24 · Windows / Linux 虚拟机 / RK3576

```powershell
python tools/int8_eval/serving_timeline.py
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 results/serving-lab/timeline.svg "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-lab && /usr/bin/python3 -c "import gi; gi.require_version(\"Rsvg\", \"2.0\"); from gi.repository import Rsvg; Rsvg.Handle.new_from_file(\"timeline.svg\").get_pixbuf().savev(\"preview.png\",\"png\",[],[])"'
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/preview.png" build/serving-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l eviction32.jsonl cow64.jsonl; date -u'
```

## 25 · Windows / RK3576

```powershell
scp rk3576:/userdata/ai-infra/research/serving-lab/cow64.jsonl results/serving-lab/
scp rk3576:/userdata/ai-infra/research/serving-lab/eviction32.jsonl results/serving-lab/
@'
import sys
sys.path.insert(0,"tools/int8_eval")
import serving_report as s
from statistics import median
ref={}
for m in s.FILES["cow64"]:
 data=[s.validate(r,ref) for r in s.read("cow64") if r["mode"]==m]
 print(m,[round(median(x[k] for x in data),3) for k in ("ms","avg_ttft","kv_mib","peak_pages","pre_rows")])
for key in ("AAABCADEAF","AAABCBCBCB"):
 for policy in ("none","lru","lfu"):
  rows=[r for r in s.read("eviction32") if r["trace"]==key and r["policy"]==policy]
  print(key,policy,rows[0]["hits"],rows[0]["evictions"],round(median(r["elapsed_ms"] for r in rows),2))
'@ | python -
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && wc -l tune32.jsonl; date -u'
```

## 26 · Windows / RK3576

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && for i in $(seq 1 160); do if test -s aligned64.jsonl && test $(wc -l < aligned64.jsonl) -eq 12; then break; fi; sleep 2; done; test $(wc -l < aligned64.jsonl) -eq 12 && sleep 2 && chmod +x infer'
if ($LASTEXITCODE -ne 0) {throw 'timed out'}
scp rk3576:/userdata/ai-infra/research/serving-lab/tune32.jsonl results/serving-lab/
scp rk3576:/userdata/ai-infra/research/serving-lab/long64.jsonl results/serving-lab/
scp rk3576:/userdata/ai-infra/research/serving-lab/aligned64.jsonl results/serving-lab/
python tools/int8_eval/serving_report.py
@'
import sys,os,json,subprocess
sys.path.insert(0,"../kv-ablate")
from kv_bench import BASE,CASES,measure
modes=["legacy","gqa+neon+head","gqa+neon+paged"]
argv=BASE+["--ids",",".join(map(str,json.loads(CASES.read_bytes())["long"])),"--kv-plan",",".join(modes)]
p=subprocess.run(argv,env=dict(os.environ,INT8_EVAL="1"),capture_output=True,check=True)
for mode,part in zip(modes,p.stderr.decode(errors="replace").split("KV_MODE ")[1:]):
    cur=measure(part)
    ref=next(json.loads(s) for s in open("../kv-ablate/short/raw.jsonl") if json.loads(s)["mode"]==mode)
    assert cur["tokens"]==ref["tokens"] and cur["kv_bytes"]==ref["kv_bytes"]
    print(mode,"matches all original 24 output tokens and KV bytes")
'@ | ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && python3 -'
```

## 27 · Windows

```powershell
Import-Csv results/serving-lab/summary.csv | Format-Table suite,mode,forced_after_eos,ms,kv_mib,avg_ttft,tps,m1,m2,m3,m4 -AutoSize; Get-Content results/serving-lab/eviction.csv; git status --short --branch
```

## 28 · Windows

```powershell
git add -- tools/int8_eval/serving_lab.cpp; git commit -m "Control page length comparisons with a common aligned prefix"
```

## 29 · Windows / Linux 虚拟机 / RK3576

```powershell
tar -czf build/serving-lab/eos.tar.gz src/cpp tools/int8_eval/kv_test.cpp tools/int8_eval/paged_prefix_test.cpp tools/int8_eval/serving_cache_test.cpp tools/int8_eval/serving_lab.cpp tools/int8_eval/serving_eviction.hpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/serving-lab/eos.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-lab && tar xzf eos.tar.gz && aarch64-linux-gnu-g++ -std=c++17 -O3 -fopenmp -pthread tools/int8_eval/serving_lab.cpp -Isrc/cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o serving_eos'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/serving-lab/serving_eos" build/serving-lab/
scp build/serving-lab/serving_eos rk3576:/userdata/ai-infra/research/serving-lab/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && chmod +x serving_eos && sha256sum serving_eos ../int8-mixed/w60.pack ../int8-mixed/cases.json'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/serving-lab && taskset -c 4-7 ./serving_eos ../../models/Qwen2.5-0.5B-Instruct ../int8-mixed/w60.pack ../int8-mixed/cases.json eos 32 3 > eos32.jsonl'
if ($LASTEXITCODE -ne 0) {throw 'eos experiment failed'}
scp rk3576:/userdata/ai-infra/research/serving-lab/eos32.jsonl results/serving-lab/
```

## 30 · Windows

```powershell
python tools/int8_eval/serving_report.py; Get-Content results/serving-lab/summary.csv -Last 4; git status --short --branch
```

## 31 · Windows

```powershell
python tools/int8_eval/serving_report.py
if ($LASTEXITCODE -ne 0) {throw 'audit failed'}
python tools/int8_eval/serving_timeline.py
@'
import re,xml.etree.ElementTree as ET
from pathlib import Path
doc=Path("docs/serving-lab.md")
for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
    assert (doc.parent/link).exists(),link
ET.parse("results/serving-lab/timeline.svg")
print("links and SVG OK")
'@ | python -
if ($LASTEXITCODE -ne 0) {throw 'links failed'}
git add -- README.md docs/serving-lab.md docs/serving-lab-commands.md tools/int8_eval/serving_lab.cpp tools/int8_eval/serving_timeline.py tools/int8_eval/serving_report.py results/serving-lab
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'diff failed'}
git diff --cached --stat; git status --short --branch
```

## 32 · Windows

```powershell
git commit -m "Validate RK3576 continuous batching, scheduling and KV policies including EOS release"
if ($LASTEXITCODE -ne 0) {throw 'commit failed'}
git push -u origin codex/serving-ablation
if ($LASTEXITCODE -ne 0) {throw 'push failed'}
git rev-parse HEAD; git ls-remote --heads origin codex/serving-ablation; git status --short --branch
```
