# KV 常驻实验指令记录

外层终端为 Windows PowerShell。SSH 引号内的命令按目标机分为 Linux 虚拟机 vm-ai 和开发板 rk3576。补丁编辑直接使用文件工具。源码和二进制见 Windows 仓库与 build/resident-kv，交叉编译目录为虚拟机的 /home/tronlong/Desktop/AI Infra/research/resident-kv，运行目录为开发板的 /userdata/ai-infra/research/resident-kv。未修改共享模型、权重包和旧实验目录。

下方按发起顺序记录，包含后台运行期间的中间进度查询。Python 启动的板端推理子命令含完整的 ID 列表，分别见 [103 和 999](../results/resident-kv/speed.jsonl)、[4071](../results/resident-kv/long_model.jsonl)、[1023](../results/resident-kv/boundary.jsonl) 的 command 字段，以及[质量命令](../results/resident-kv/quality/commands.jsonl)。速度与质量脚本以独占模式新建输出，复跑时更改输出名。初版二进制为 infer_c6885b5，最终版为 infer。

## 1 · Windows 和 Linux 虚拟机 和开发板

```powershell
git status --short --branch; git log -1 --oneline; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && free -m; ls -l ../int8-mixed/w60.pack; ulimit -n'; ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && which aarch64-linux-gnu-g++'; Get-Content src/cpp/npu/attention.hpp -Encoding utf8; Select-String -Path third_party/rknn/include/rknn_api.h -Pattern 'sync|_mem_from|_mem2|cacheable'
```

## 2 · Windows 和 Linux 虚拟机 和开发板

```powershell
git switch -c codex/resident-kv
New-Item -ItemType Directory -Force build/resident-kv,results/resident-kv | Select-Object FullName
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'mkdir -p ~/Desktop/AI\ Infra/research/resident-kv'
ssh -o BatchMode=yes rk3576 'mkdir -p /userdata/ai-infra/research/resident-kv'
Get-Content third_party/rknn/include/rknn_api.h | Select-Object -Skip 699 -First 40; Select-String -Path src/cpp/npu/*.hpp -Pattern 'set_io_mem|create_mem2|share_b' -Context 1,2; Get-Content src/cpp/model/kv_cache.hpp -Encoding utf8 -First 203
```

## 3 · Windows

```powershell
Get-Content -Encoding utf8 tools/int8_eval/resident_test.cpp; Select-String -Path third_party/rknn/include/rknn_matmul_api.h -Pattern 'rknn_matmul_set_io_mem|rknn_matmul_io_attr|rknn_matmul_tensor_attr' -Context 2,4; Select-String -Path third_party/rknn/include/rknn_api.h -Pattern 'NO_CONTEXT'; Select-String -Path src/cpp/npu/*.hpp -Pattern 'set_io_mem' | Select-Object -First 14
```

## 4 · Windows 和 Linux 虚拟机

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-kv && aarch64-linux-gnu-nm -D ../../third_party/rknn/lib/aarch64/librknnrt.so | grep -E "rknn_create_mem|rknn_destroy_mem"'; Get-Content tools/int8_eval/resident_long.cpp -First 140
```

## 5 · Windows

```powershell
Get-Content -Encoding UTF8 tools/int8_eval/attention_long.cpp; Get-Content -Encoding UTF8 src/cpp/model/kv_attention.hpp | Select-Object -Last 24
```

## 6 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/resident-kv/src.tar.gz src/cpp tools/int8_eval/resident_test.cpp tools/int8_eval/resident_long.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-kv/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-kv && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp tools/int8_eval/resident_test.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o resident_test'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/resident_test" build/resident-kv/
scp build/resident-kv/resident_test rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && chmod +x resident_test'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && taskset -c 4-7 ./resident_test'
```

## 7 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/resident-kv/src.tar.gz src/cpp tools/int8_eval/resident_test.cpp tools/int8_eval/resident_long.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-kv/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-kv && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp tools/int8_eval/resident_long.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o resident_long'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/resident_long" build/resident-kv/
scp build/resident-kv/resident_long rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && chmod +x resident_long'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && taskset -c 4-7 ./resident_long > long.csv && tail -4 long.csv'
if ($LASTEXITCODE -ne 0) {throw 'kernel test failed'}
scp rk3576:/userdata/ai-infra/research/resident-kv/long.csv results/resident-kv/
```

## 8 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/resident-kv/src.tar.gz src/cpp tools/int8_eval/resident_test.cpp tools/int8_eval/resident_long.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-kv/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-kv && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/infer" build/resident-kv/
scp build/resident-kv/infer rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && chmod +x infer'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp tools/int8_eval/attention_bench.py tools/int8_eval/kv_bench.py rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && python3 attention_bench.py speed.jsonl --lengths 103 999 --rounds 3 --steps 12 --modes npu npu-resident npu-prefill'
if ($LASTEXITCODE -ne 0) {throw 'perf failed'}
scp rk3576:/userdata/ai-infra/research/resident-kv/speed.jsonl results/resident-kv/
```

## 9 · Windows 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-kv/speed.jsonl build/resident-kv/
Get-Content build/resident-kv/speed.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Format-Table length,mode,rep,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms,pre_rows,dec_rows,active_bytes,allocated_bytes -AutoSize
```

## 10 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && wc -l speed.jsonl; free -m'; git diff --check -- src/cpp tools/int8_eval
```

## 11 · Windows 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/resident-kv/speed.jsonl build/resident-kv/
Get-Content build/resident-kv/speed.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Format-Table length,mode,rep,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms,pre_rows,dec_rows,active_bytes,allocated_bytes -AutoSize
Get-Content -Encoding utf8 tools/int8_eval/attention_quality.py | Select-Object -First 85
```

## 12 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && python3 attention_bench.py long_model.jsonl --lengths 4071 --rounds 1 --steps 24 --modes npu npu-resident'
if ($LASTEXITCODE -ne 0) {throw '4K run failed'}
scp rk3576:/userdata/ai-infra/research/resident-kv/long_model.jsonl results/resident-kv/
```

## 13 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/resident-kv/src.tar.gz src/cpp tools/int8_eval/resident_test.cpp tools/int8_eval/resident_long.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-kv/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-kv && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer_final'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/infer_final" build/resident-kv/
scp build/resident-kv/infer_final rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && chmod +x infer_final'
tar -czf build/resident-kv/src.tar.gz src/cpp tools/int8_eval/resident_test.cpp tools/int8_eval/resident_long.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-kv/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-kv && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp tools/int8_eval/resident_test.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o resident_test'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/resident_test" build/resident-kv/
scp build/resident-kv/resident_test rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && chmod +x resident_test'
tar -czf build/resident-kv/src.tar.gz src/cpp tools/int8_eval/resident_test.cpp tools/int8_eval/resident_long.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/resident-kv/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/resident-kv && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp tools/int8_eval/resident_long.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o resident_long'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-kv/resident_long" build/resident-kv/
scp build/resident-kv/resident_long rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && chmod +x resident_long'
```

## 14 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && wc -l long_model.jsonl; ps -C infer -o etime,rss,comm'; git status --short --branch
```

## 15 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && cp infer infer_c6885b5 && cp infer_final infer && taskset -c 4-7 ./resident_test > test.txt && cat test.txt && taskset -c 4-7 ./resident_long > long_final.csv && tail -1 long_final.csv'
if ($LASTEXITCODE -ne 0) {throw 'final test failed'}
scp rk3576:/userdata/ai-infra/research/resident-kv/test.txt rk3576:/userdata/ai-infra/research/resident-kv/long_final.csv results/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && python3 attention_bench.py boundary.jsonl --lengths 1023 --rounds 1 --steps 12 --modes npu npu-resident'
if ($LASTEXITCODE -ne 0) {throw 'boundary test failed'}
scp rk3576:/userdata/ai-infra/research/resident-kv/boundary.jsonl results/resident-kv/
```

## 16 · Windows 和开发板

```powershell
scp tools/int8_eval/attention_quality.py rk3576:/userdata/ai-infra/research/resident-kv/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && python3 attention_quality.py --resident-only && tar -czf quality.tar.gz quality'
if ($LASTEXITCODE -ne 0) {throw 'quality failed'}
scp rk3576:/userdata/ai-infra/research/resident-kv/quality.tar.gz build/resident-kv/
tar -xzf build/resident-kv/quality.tar.gz -C results/resident-kv quality/commands.jsonl quality/manifest.jsonl
```

## 17 · Windows 和开发板

```powershell
python -B -c "import sys;sys.path.insert(0,'tools/int8_eval');import resident_report as r;r.model();r.kernels()"
Get-Content results/resident-kv/summary.csv,results/resident-kv/long_summary.csv
Copy-Item -LiteralPath build/resident-kv/infer -Destination build/resident-kv/infer_c6885b5
Copy-Item -LiteralPath build/resident-kv/infer_final -Destination build/resident-kv/infer
Get-FileHash build/resident-kv/infer | Select-Object -ExpandProperty Hash
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && sha256sum infer; wc -l quality/manifest.jsonl'
```

## 18 · Windows 和开发板

```powershell
python -B -c "import json;rows=[json.loads(l) for l in open('results/resident-kv/boundary.jsonl')];print([(r['mode'],[round((int(b[1])-int(a[1]))/1e6,2) for a,b in zip(r['marks'][1:],r['marks'][2:])]) for r in rows])"
git status --short --branch; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-kv && wc -l quality/manifest.jsonl'
```

## 19 · Windows

```powershell
python -B tools/int8_eval/resident_report.py; git status --short --branch; Get-ChildItem results/resident-kv -Recurse | Select-Object Name,Length
```

## 20 · Windows

```powershell
python -B tools/int8_eval/resident_report.py
if ($LASTEXITCODE -ne 0) {throw 'metrics or hash check failed'}
@'
from pathlib import Path
import re
for name in ('resident-kv.md','resident-kv-commands.md'):
    f=Path('docs')/name
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
        assert (f.parent/link).exists(),link
print('links OK')
'@ | python -B -
if ($LASTEXITCODE -ne 0) {throw 'link check failed'}
git add -- README.md src/cpp/npu/attention.hpp tools/int8_eval/attention_quality.py tools/int8_eval/resident_test.cpp tools/int8_eval/resident_report.py results/resident-kv docs/resident-kv.md docs/resident-kv-commands.md
git diff --cached --stat
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'diff failed'}
```

## 21 · Windows

```powershell
git commit -m "Clear stale native padding on rewind and record RK3576 residency and quality benchmarks"
if ($LASTEXITCODE -ne 0) {throw 'commit failed'}
git push -u origin codex/resident-kv
if ($LASTEXITCODE -ne 0) {throw 'push failed'}
$remote = git ls-remote origin refs/heads/codex/resident-kv
if (($remote -split '\s+')[0] -ne (git rev-parse HEAD)) {throw 'remote mismatch'}
$remote
git status --short --branch
```
