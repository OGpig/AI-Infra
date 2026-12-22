# RK3576 Attention 实验命令

所有外层命令在 Windows 仓库根目录的 PowerShell 执行。带 SSH 的行按目标机标记，单引号内为远端 shell。SCP 和 tar 用于传输源码、二进制与结果。最初的环境检查与目录准备按等价命令补记，后续编译、测试、取数和检查列在下方。源码使用补丁工具编辑。

| 环境 | 位置与用途 |
|---|---|
| Windows | 仓库内 `build/attention-npu` 留存程序与完整隐藏状态，`results/attention-npu` 留存可公开的测量数据 |
| Linux 虚拟机 vm-ai | `/home/tronlong/Desktop/AI Infra/research/attention-npu` 下使用 aarch64-linux-gnu-g++ 交叉编译，使用 RKLLM-Toolkit 环境的 Python 离线评分 |
| 开发板 rk3576 | `/userdata/ai-infra/research/attention-npu` 下执行推理，复用相邻目录已有的 w60.pack 和 cases.json |

脚本逐次启动的开发板命令带完整 ID。记录见 [第一版速度](../results/attention-npu/speed.jsonl)、[向量版速度](../results/attention-npu/neon.jsonl) 的 command 字段，以及 [第一版质量](../results/attention-npu/quality/commands.jsonl)、[向量版质量](../results/attention-npu/quality_neon/commands.jsonl)。速度数据采用独占创建，复跑请换输出名。初版对应 5c4ab62，向量版对应 4a1d15a。期间的查看命令有些在异步任务完成前运行，出现过结果文件尚未创建以及 PowerShell 表格截断错误，后面已复查完整输出。以下是操作记录，部分命令与后台实验在时间上重叠。

## 1 · Windows

```powershell
git status --short --branch; git log -1 --oneline
```

## 2 · Windows

```powershell
git switch -c codex/npu-attention; New-Item -ItemType Directory -Force build/attention-npu,results/attention-npu
```

## 3 · Windows 和 Linux 虚拟机 和开发板

```powershell
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'mkdir -p ~/Desktop/AI\ Infra/research/attention-npu'; ssh -o BatchMode=yes rk3576 'mkdir -p /userdata/ai-infra/research/attention-npu'
```

## 4 · Windows

```powershell
Get-Content -Encoding utf8 tools/int8_eval/attention_npu_test.cpp -First 118; Get-Content tools/int8_eval/attention_quality.py -Encoding utf8; Get-Content third_party/rknn/include/rknn_matmul_api.h | Select-String 'include|core_mask|rknn_matmul_io_attr'
```

## 5 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/attention-npu/src.tar.gz src/cpp tools/int8_eval/attention_npu_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/attention-npu/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp tools/int8_eval/attention_npu_test.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o att_test'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/att_test" build/attention-npu/
scp build/attention-npu/att_test rk3576:/userdata/ai-infra/research/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && chmod +x att_test'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && taskset -c 4-7 ./att_test'
```

## 6 · Windows

```powershell
git status --short --branch; Get-Content -Encoding utf8 src/cpp/main.cpp; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -First 146; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -Skip 372 -First 165
```

## 7 · Windows

```powershell
Get-Content -Encoding utf8 src/cpp/npu/attention.hpp,tools/int8_eval/attention_quality.py; Select-String -Path src/cpp/base/profiling.hpp -Pattern 'attn|CPU'; Get-Content src/cpp/model/qwen.hpp -Encoding utf8 | Select-Object -Skip 335 -First 39
```

## 8 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/attention-npu/src.tar.gz src/cpp tools/int8_eval/attention_npu_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/attention-npu/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/infer" build/attention-npu/
scp build/attention-npu/infer rk3576:/userdata/ai-infra/research/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && chmod +x infer'
if ($LASTEXITCODE -ne 0) { throw 'transfer failed' }
scp tools/int8_eval/attention_quality.py rk3576:/userdata/ai-infra/research/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && python3 attention_quality.py && tar czf quality.tar.gz quality'
```

## 9 · Windows

```powershell
Get-Content -Encoding UTF8 tools/int8_eval/kv_bench.py; Get-Content -Encoding UTF8 src/cpp/main.cpp
Get-Content -Encoding UTF8 src/cpp/npu/attention.hpp
python -B -c "import sys;sys.path.insert(0,'tools/int8_eval');import attention_bench as a;assert a.expected_calls(103,12)==624 and a.expected_calls(999,12)==1296 and a.expected_calls(4096,12)==4128;print('ok')"
```

## 10 · Windows 和开发板

```powershell
Get-Content -Encoding utf8 tools/int8_eval/attention_bench.py,tools/int8_eval/kv_score.py,tools/int8_eval/long_model.cpp; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && ls -lah; ls quality'
```

## 11 · Windows 和开发板

```powershell
Get-Content -Encoding utf8 tools/int8_eval/kv_bench.py -First 120; Get-Content -Encoding utf8 results/long-context/model.csv -First 12; Get-Content -Encoding utf8 tools/int8_eval/attention_npu_test.cpp; Get-Content -Encoding utf8 src/cpp/model/kv_attention.hpp -First 140; Get-Content -Encoding utf8 README.md -First 42; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l quality/manifest.jsonl'
```

## 12 · Windows 和开发板

```powershell
Get-Content -Encoding utf8 src/cpp/main.cpp | Select-Object -Skip 362 -First 17; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l quality/manifest.jsonl; free -m'; git diff --stat
```

## 13 · Windows 和开发板

```powershell
Get-Content -Encoding utf8 tools/int8_eval/long_kernel.cpp -First 120; Get-Content -Encoding utf8 src/cpp/model/kv_cache.hpp | Select-Object -Last 132; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l quality/manifest.jsonl'
```

## 14 · Windows 和开发板

```powershell
scp tools/int8_eval/attention_bench.py tools/int8_eval/kv_bench.py rk3576:/userdata/ai-infra/research/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l quality/manifest.jsonl; ls -l'
```

## 15 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l quality/manifest.jsonl'; git ls-files '*CMakeLists.txt' | Select-Object -First 20; Get-Content -Encoding utf8 src/cpp/base/profiling.hpp -First 47
```

## 16 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && python3 attention_bench.py speed.jsonl --lengths 103 999 --rounds 3 --modes cpu npu npu-prefill'
if ($LASTEXITCODE -ne 0) {throw 'run failed'}
scp rk3576:/userdata/ai-infra/research/attention-npu/speed.jsonl results/attention-npu/
```

## 17 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l quality/manifest.jsonl; ls -l quality.tar.gz'; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-String -Pattern 'reset_kv|step\(|set_npu_attention|step_batch\(' -Context 2,6
```

## 18 · Windows 和 Linux 虚拟机 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/attention-npu/quality.tar.gz build/attention-npu/
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 tools/int8_eval/kv_score.py results/int8-mixed/cases.json build/attention-npu/quality.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && tar xzf quality.tar.gz && ~/miniforge3/envs/RKLLM-Toolkit/bin/python kv_score.py ../../models/Qwen2.5-0.5B-Instruct cases.json quality quality.json'
if ($LASTEXITCODE -ne 0) {throw 'scoring failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/quality.json" results/attention-npu/
tar -xzf build/attention-npu/quality.tar.gz -C results/attention-npu quality/commands.jsonl quality/manifest.jsonl
```

## 19 · Windows

```powershell
Get-Content -Encoding UTF8 src/cpp/npu/attention.hpp; Select-String -Path src/cpp/model/qwen.hpp,src/cpp/main.cpp -Pattern 'attention_|npu_attention|reset_kv|cpu_attn_ms|attention ==|attention !=|void step' -Context 2,3; Get-Content -Encoding UTF8 src/cpp/model/kv_cache.hpp -First 170
Get-Content -Encoding UTF8 src/cpp/model/kv_cache.hpp | Select-Object -Skip 170 -First 35; Select-String -Path third_party/rknn/include/rknn_matmul_api.h -Pattern '3576|NATIVE|FLOAT16_MM_FLOAT16_TO_FLOAT32' -Context 2,4; Select-String -Path src/cpp/npu/backend.hpp -Pattern 'sync|rknn_' | Select-Object -First 30
```

## 20 · Windows 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/attention-npu/speed.jsonl build/attention-npu/
Get-Content build/attention-npu/speed.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Format-Table length,mode,rep,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms,pack_ms,run_ms,softmax_ms -AutoSize
```

## 21 · Windows 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/attention-npu/speed.jsonl build/attention-npu/
Get-Content build/attention-npu/speed.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Format-Table length,mode,rep,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms,pack_ms,run_ms,softmax_ms -AutoSize
Get-Content results/attention-npu/quality.json -Raw | ConvertFrom-Json | ForEach-Object { $_.modes.npu.groups.all }; Get-Content -Encoding UTF8 src/cpp/model/kv_cache.hpp -First 201
```

## 22 · Windows 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/attention-npu/speed.jsonl build/attention-npu/
Get-Content build/attention-npu/speed.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Format-Table length,mode,rep,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms,pack_ms,run_ms,softmax_ms -AutoSize | Select-Object -Last 5; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && ps -C infer -o pid,stat,etime,rss,pcpu,comm'
```

## 23 · Windows 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/attention-npu/speed.jsonl build/attention-npu/
Get-Content build/attention-npu/speed.jsonl | Select-Object -Last 4 | ForEach-Object { $_ | ConvertFrom-Json } | Format-Table length,mode,rep,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms,pack_ms,run_ms,softmax_ms -AutoSize; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && ps -C infer -o pid,stat,etime,rss,pcpu,comm'
```

## 24 · Windows 和开发板

```powershell
git add -- src/cpp/main.cpp src/cpp/model/qwen.hpp src/cpp/npu/attention.hpp tools/int8_eval/attention_npu_test.cpp tools/int8_eval/attention_quality.py tools/int8_eval/attention_bench.py
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'check failed'}
git commit -m "Run causal GQA score and value products on both RK3576 NPU cores with phase selection"
git status --short --branch; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l speed.jsonl'
```

## 25 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l speed.jsonl'
```

## 26 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/attention-npu/src.tar.gz src/cpp tools/int8_eval/attention_npu_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/attention-npu/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp tools/int8_eval/attention_npu_test.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o att_test'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/att_test" build/attention-npu/
scp build/attention-npu/att_test rk3576:/userdata/ai-infra/research/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && chmod +x att_test'
tar -czf build/attention-npu/src.tar.gz src/cpp tools/int8_eval/attention_npu_test.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/attention-npu/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer_neon'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/infer_neon" build/attention-npu/
scp build/attention-npu/infer_neon rk3576:/userdata/ai-infra/research/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && chmod +x infer_neon'
```

## 27 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l speed.jsonl; ls -l infer*'
```

## 28 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && cp infer infer_scalar && cp infer_neon infer && taskset -c 4-7 ./att_test > test.txt && cat test.txt'
if ($LASTEXITCODE -ne 0) {throw 'NEON test failed'}
scp rk3576:/userdata/ai-infra/research/attention-npu/test.txt results/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && python3 attention_bench.py neon.jsonl --lengths 103 999 --rounds 3 --modes npu npu-prefill'
if ($LASTEXITCODE -ne 0) {throw 'run failed'}
scp rk3576:/userdata/ai-infra/research/attention-npu/neon.jsonl results/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && python3 attention_quality.py quality_neon && tar czf quality_neon.tar.gz quality_neon'
```

## 29 · Windows 和 Linux 虚拟机 和开发板

```powershell
tar -czf build/attention-npu/src.tar.gz src/cpp tools/int8_eval/attention_long.cpp
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 build/attention-npu/src.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && tar xzf src.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread -Isrc/cpp tools/int8_eval/attention_long.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o att_long'
if ($LASTEXITCODE -ne 0) {throw 'build failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/att_long" build/attention-npu/
scp build/attention-npu/att_long rk3576:/userdata/ai-infra/research/attention-npu/
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && chmod +x att_long'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l neon.jsonl; ls quality_neon'
```

## 30 · Windows 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/attention-npu/neon.jsonl build/attention-npu/
Get-Content build/attention-npu/neon.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Format-Table length,mode,rep,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms,pack_ms,run_ms,softmax_ms -AutoSize
Get-ChildItem -Recurse results/attention-npu | Select-Object Name,Length; Get-Content results/attention-npu/speed.jsonl | ForEach-Object {$_ | ConvertFrom-Json} | Select-Object -First 3 | ForEach-Object { $_.tokens -join ',' }
```

## 31 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && wc -l neon.jsonl; ls -lh infer*'; Get-ChildItem build/attention-npu | Select-Object Name,Length; git status --short
```

## 32 · Windows 和开发板

```powershell
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && OMP_DYNAMIC=false taskset -c 4-7 ./att_long > long.csv && tail -6 long.csv'
if ($LASTEXITCODE -ne 0) {throw 'long test failed'}
scp rk3576:/userdata/ai-infra/research/attention-npu/long.csv results/attention-npu/
```

## 33 · Windows 和 Linux 虚拟机 和开发板

```powershell
scp rk3576:/userdata/ai-infra/research/attention-npu/quality_neon.tar.gz build/attention-npu/
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 tools/int8_eval/kv_score.py results/int8-mixed/cases.json build/attention-npu/quality_neon.tar.gz "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/"
ssh -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/attention-npu && tar xzf quality_neon.tar.gz && ~/miniforge3/envs/RKLLM-Toolkit/bin/python kv_score.py ../../models/Qwen2.5-0.5B-Instruct cases.json quality_neon quality_neon.json'
if ($LASTEXITCODE -ne 0) {throw 'scoring failed'}
scp -o HostName=192.168.236.128 -o HostKeyAlias=192.168.31.17 -o BatchMode=yes -o ConnectTimeout=5 "vm-ai:/home/tronlong/Desktop/AI Infra/research/attention-npu/quality_neon.json" results/attention-npu/
tar -xzf build/attention-npu/quality_neon.tar.gz -C results/attention-npu quality_neon/commands.jsonl quality_neon/manifest.jsonl
```

## 34 · Windows

```powershell
python -B tools/int8_eval/attention_report.py
Get-Content results/attention-npu/long_summary.csv
$score = Get-Content results/attention-npu/quality_neon.json -Raw | ConvertFrom-Json
$score.modes.npu.groups.all; $score.modes.legacy.groups.all
Get-ChildItem -Recurse results/attention-npu | Select-Object Name,Length; git status --short --branch
```

## 35 · Windows 和开发板

```powershell
git diff --check -- README.md src/cpp/npu/attention.hpp
git add -- src/cpp/npu/attention.hpp tools/int8_eval/attention_long.cpp tools/int8_eval/attention_report.py
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'check failed'}
git commit -m "Vectorize causal softmax with NEON and measure matched M1 and M64 attention through 16K"
git status --short --branch
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/attention-npu && INT8_EVAL=1 taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct --prompt "你好" --steps 4 --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all --kbatch 64 --head-threads 4 --threads 4 --attention-threads 2 --split-cores --reuse-workers --decode-m1 --drop-pack-pages --attention npu 2>&1 | grep -E "ATTN_NPU|KV_MODE|EVAL token|ERROR"'
```

## 36 · Windows

```powershell
python -B tools/int8_eval/attention_report.py
if ($LASTEXITCODE -ne 0) {throw 'report failed'}
@'
from pathlib import Path
import json,re
base=Path('results/attention-npu')
for d in ('quality','quality_neon'):
    r=json.loads((base/(d+'.json')).read_text())
    assert all(s['groups']['all']['n']==1868 for s in r['modes'].values())
    assert len((base/d/'commands.jsonl').read_text().splitlines())==20
for name in ('attention-npu.md','attention-npu-commands.md'):
    f=Path('docs')/name
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
        if not link.startswith('https://'): assert (f.parent/link).exists(),link
print('metrics and documentation links OK')
'@ | python -B -
if ($LASTEXITCODE -ne 0) {throw 'validation failed'}
git add -- README.md docs/attention-npu.md docs/attention-npu-commands.md results/attention-npu
git diff --cached --stat
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'check failed'}
```

## 37 · Windows

```powershell
git commit -m "Document RK3576 attention offload, matched generation, quality and long-context measurements"
if ($LASTEXITCODE -ne 0) {throw 'commit failed'}
git push -u origin codex/npu-attention
if ($LASTEXITCODE -ne 0) {throw 'push failed'}
$remote = git ls-remote origin refs/heads/codex/npu-attention
if (($remote -split '\s+')[0] -ne (git rev-parse HEAD)) {throw 'remote mismatch'}
$remote
git status --short --branch
```
