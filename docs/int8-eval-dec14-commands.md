# 2026-12-14 · INT8 分环境实验命令

[实验报告](int8-eval-dec14.md)。主机为 Windows PowerShell 工作树。VM 在 /home/tronlong/Desktop/AI Infra，BOARD 在 /userdata/ai-infra，实验均位于各自的 research/int8-dec14。下表按实际调试顺序整理，含早期尝试和复查，不是单次执行脚本。若需复现请用新输出名；注意不要覆盖已有实验。分支记录操作列在末尾。由 board.py 拉起的每一条推理命令、输入、采样和日志见 [结果目录](../results/int8-dec14) 对应 JSONL 的 argv、log，native 环境含义见报告。

## 文件指纹

~~~text
SHA256                                                            文件
f79524f34e71879caa9a339e00226584912b367363bc54257be252874e6464ce  custom
9cbcd9b2df4f22dc3fcf189e479c26a8a13096abe22e9ea5040a38ad41cf6d2c  tuned
bf85b9c70b8da4194fb0df3e26dd1ecea2ec22666041d9423836c9b7fcb22f38  split
b7c9d52a9c7ae2ddb7ab5338d492a7f4f18f76d27ce46c3ac8f5c6e36647781b  rk
22935b2c294e3321eba0e465676dfa8a6ef74d92838c74d4f43c8f64b3a52006  q05_final.pack
8a6bcf7ee2465a14aeddab00cbd2da40be14bf6cba9032a95af3e4884d383ba2  qwen2.5-0.5b_w8a8.rkllm
4df93987a77d6e70aa2e0a895a986728f6c9b5fc4d8fbcea9d8cc9d67f2c1313  qwen2.5-0.5b_fp16.rkllm
fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  Qwen2.5-0.5B-Instruct/model.safetensors
~~~

## 主流程

SSH 行标注远端实际执行环境，SCP 行标注涉及的主机。custom 是首轮插桩版，tuned 增加分核与线程复用，split 是最终源码。先前的 summary.py 运行对应当时的数据，最终汇总在取回 comparison 后。

~~~powershell
# 1 WIN
git status --short --branch
# 2 WIN
git log --all -18 --oneline --decorate
# 3 WIN -> BOARD
ssh -o BatchMode=yes -o ConnectTimeout=5 rk3576 'ls -lh /userdata/ai-infra/models /userdata/ai-infra/research && free -m'
# 4 WIN
git -C 'F:\ToolsForFuture\AI Infra' status --short --branch
# 5 WIN
git ls-tree -r --name-only main | rg '^(src/|tools/|docs/|results/)' | Select-Object -First 160
# 6 WIN
git show main:src/cpp/main.cpp
# 7 WIN
git switch -c codex/int8-eval-dec14 main
# 8 WIN -> VM
ssh vm-ai 'cd ~/Desktop/AI\ Infra && ls -lh models && ls -l third_party/rkllm/lib/aarch64 && ls -d ~/miniconda*/envs/* && free -m'
# 9 WIN
rg -n 'conda|python|qwen_cpu|g\+\+' docs/environment.md Makefile
# 10 WIN
rg -n 'kbatch|q05_final|g\+\+|--mode npu-all|--pack' README.md docs/commands.md | Select-Object -Last 27
# 11 WIN
Get-Content src/cpp/main.cpp -Encoding utf8 | Select-Object -Skip 124 -First 78
# 12 WIN
rg -n 'step_batch|final_norm|kv_cache|hidden_out|last|kbatch|parallel|thread|attn|mutex' src/cpp/model/qwen.hpp
# 13 WIN
Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 248 -First 187
# 14 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -First 175
# 15 WIN
Get-Content tools/int8_eval/rk.cpp
# 16 WIN
Get-Content results/exp-20261209-vs-rkllm-final.json -Encoding utf8 -TotalCount 55
# 17 WIN
rg -n 'kb=|kbatch|q05_final|g\+\+|W8A8' docs/worklog-20261209.md | Select-Object -Last 14
# 18 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 236 -First 101
# 19 WIN -> VM
ssh vm-ai 'cd ~/Desktop/AI\ Infra && mkdir research/int8-dec14 && ls -lh models/Qwen2.5-0.5B-Instruct && free -m && ls -d ~/miniforge3/envs/*'
# 20 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra && mkdir research/int8-dec14 && ls -lh models/Qwen2.5-0.5B-Instruct && cat models/Qwen2.5-0.5B-Instruct/config.json && cat /sys/kernel/debug/rknpu/load'
# 21 WIN
Get-Content tools/int8_eval/score.py -Encoding utf8 -TotalCount 115
# 22 WIN
Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 105 -First 50
# 23 WIN
tar -czf "$env:TEMP/int8-dec14.tar.gz" src/cpp tools/int8_eval
# 24 WIN / VM
scp "$env:TEMP/int8-dec14.tar.gz" vm-ai:int8-dec14.tar.gz
# 25 WIN -> VM (SCP BOARD)
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-dec14 && tar xzf ~/int8-dec14.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o custom && aarch64-linux-gnu-g++ -std=c++17 -O2 tools/int8_eval/rk.cpp -I../../third_party/rkllm/include -L../../third_party/rkllm/lib/aarch64 -lrkllmrt -o rk && ~/miniforge3/envs/RKLLM-Toolkit/bin/python tools/int8_eval/score.py prepare && scp custom rk cases.json root@192.168.31.153:/userdata/ai-infra/research/int8-dec14/'
# 26 WIN / BOARD
scp tools/int8_eval/board.py rk3576:/userdata/ai-infra/research/int8-dec14/
# 27 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && python3 board.py hidden.jsonl --hidden --names rk8 opt fp16 custom && python3 board.py bench.jsonl --rounds 3'
# 28 WIN
Get-Content tools/int8_eval/score.py -Encoding utf8 | Select-Object -Last 38
# 29 WIN -> VM (SCP BOARD)
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-dec14 && scp root@192.168.31.153:/userdata/ai-infra/research/int8-dec14/\*.f32 . && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python tools/int8_eval/score.py output'
# 30 WIN
Get-Content src/cpp/npu/pack_format.hpp -Encoding utf8 | Select-Object -First 145
# 31 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 175 -First 55
# 32 WIN
Get-Content src/cpp/model/qwen.hpp -Encoding utf8 | Select-Object -Skip 150 -First 32
# 33 WIN
rg -n 't_npu_no_stats|\.nseg|K_LIMIT|stats->|q\.init' src/cpp/npu/backend.hpp | Select-Object -Last 26
# 34 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 340 -First 50
# 35 WIN
rg -n 'discard_uploads|split_cores|reuse_workers|set_scheduling' src/cpp
# 36 WIN
tar -czf "$env:TEMP/int8-tuned.tar.gz" src/cpp tools/int8_eval
# 37 WIN / VM
scp "$env:TEMP/int8-tuned.tar.gz" vm-ai:int8-tuned.tar.gz
# 38 WIN -> VM (SCP BOARD)
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-dec14 && tar xzf ~/int8-tuned.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o tuned && scp tuned tools/int8_eval/board.py root@192.168.31.153:/userdata/ai-infra/research/int8-dec14/ && scp root@192.168.31.153:/userdata/ai-infra/research/int8-dec14/bench.jsonl . && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python tools/int8_eval/score.py output'
# 39 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && python3 board.py sweep.jsonl --names kv drop pool dual all mask --steps 16 --cases long --rounds 2'
# 40 WIN
New-Item -Type Directory -Path results/int8-dec14,build/int8-dec14
# 41 WIN / VM
scp 'vm-ai:Desktop/AI Infra/research/int8-dec14/*.json' results/int8-dec14/
# 42 WIN
Get-Content results/int8-dec14/examples.json -Encoding UTF8 -Raw | ConvertFrom-Json | Select-Object -First 8 name,case,text | Format-Table -Wrap
# 43 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && python3 board.py dual-check.jsonl --hidden --names dual && python3 board.py final.jsonl --names dual rk8 custom fp16 --rounds 3 && sha256sum custom tuned rk ../../models/q05_final.pack ../../models/qwen2.5-0.5b_w8a8.rkllm ../../models/qwen2.5-0.5b_fp16.rkllm ../../models/Qwen2.5-0.5B-Instruct/model.safetensors'
# 44 WIN / BOARD
scp rk3576:/userdata/ai-infra/research/int8-dec14/bench.jsonl rk3576:/userdata/ai-infra/research/int8-dec14/sweep.jsonl rk3576:/userdata/ai-infra/research/int8-dec14/hidden.jsonl rk3576:/userdata/ai-infra/research/int8-dec14/dual-check.jsonl results/int8-dec14/
# 45 WIN
Get-Content results/int8-dec14/bench.jsonl -TotalCount 1 | ConvertFrom-Json | Select-Object -ExpandProperty log | Select-Object -First 39
# 46 WIN
Get-Content results/int8-dec14/bench.jsonl -TotalCount 2 | ConvertFrom-Json | Select-Object -Last 1 -ExpandProperty log | Select-Object -First 23
# 47 WIN
Get-Content src/cpp/main.cpp -Encoding utf8 | Select-Object -Skip 126 -First 24
# 48 WIN
git status --short --branch
# 49 WIN
Get-Content results/int8-dec14/sweep.jsonl | ConvertFrom-Json | Select-Object -First 6 name,@{n='rSS';e={$_.samples[-5][1]/1024}},@{n='npu0';e={$_.samples[-5][3]}},@{n='npu1';e={$_.samples[-5][4]}}
# 50 WIN
Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 525 -First 62
# 51 WIN
python tools/int8_eval/summary.py results/int8-dec14
# 52 WIN / BOARD
scp tools/int8_eval/board.py rk3576:/userdata/ai-infra/research/int8-dec14/
# 53 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && python3 board.py native.jsonl --native --names rk8 dual fp16 --rounds 3 --cases long'
# 54 WIN / BOARD
scp rk3576:/userdata/ai-infra/research/int8-dec14/final.jsonl results/int8-dec14/
# 55 WIN
python tools/int8_eval/summary.py results/int8-dec14
# 56 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && python3 board.py primary.jsonl --native --names custom rk8 dual fp16 --rounds 3'
# 57 WIN / BOARD
scp rk3576:/userdata/ai-infra/research/int8-dec14/custom rk3576:/userdata/ai-infra/research/int8-dec14/tuned rk3576:/userdata/ai-infra/research/int8-dec14/rk build/int8-dec14/
# 58 WIN / BOARD
scp rk3576:/userdata/ai-infra/research/int8-dec14/primary.jsonl rk3576:/userdata/ai-infra/research/int8-dec14/native.jsonl results/int8-dec14/
# 59 WIN
Get-Content tools/int8_eval/summary.py,tools/int8_eval/board.py -Encoding UTF8
# 60 WIN
git diff -- src/cpp
# 61 WIN
Get-Content src/cpp/main.cpp -Encoding utf8 | Select-Object -Last 170
# 62 WIN
rg -n 'usage|Usage|单核|无损|零召回|并行|omp|nt =|t_npu|set_scheduling|gate\.|up\.' src/cpp/main.cpp src/cpp/npu/backend.hpp src/cpp/model/qwen.hpp
# 63 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding UTF8 | Select-Object -Skip 195 -First 206
# 64 WIN
python tools/int8_eval/summary.py results/int8-dec14
# 65 WIN
python tools/int8_eval/summary.py results/int8-dec14
# 66 WIN
Get-Content results/int8-dec14/primary.jsonl -Encoding UTF8 | ConvertFrom-Json | Where-Object { $_.case -eq 'long' -and $_.name -eq 'dual' -and $_.trial -eq 1 } | Select-Object -ExpandProperty log
# 67 WIN
Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 256 -First 204
# 68 WIN
Get-Content src/cpp/main.cpp -Encoding utf8 | Select-Object -First 156
# 69 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && which taskset && cat /sys/devices/system/cpu/cpu*/cpu_capacity && cat /sys/devices/system/cpu/cpufreq/policy*/cpuinfo_max_freq'
# 70 WIN / BOARD
scp tools/int8_eval/board.py rk3576:/userdata/ai-infra/research/int8-dec14/
# 71 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && python3 board.py affinity.jsonl --native --names big prefill batch32 dual --rounds 2 --cases long'
# 72 WIN
Get-Content results/int8-dec14/summary.json -Raw | ConvertFrom-Json | ForEach-Object { $_.primary, $_.final, $_.sweep, $_.native } | ForEach-Object { $_.PSObject.Properties | ForEach-Object { $_.Name,($_.Value | Select-Object ttft,tpot,p95,init,start_last,pf_rss,dec_rss,dec_cpu,ttft_range,tpot_range | ConvertTo-Json -Compress) }}
# 73 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 44 -First 141
# 74 WIN
rg -n 'dynamic|shape|io_attr' third_party/rknn/include/rknn_matmul_api.h
# 75 WIN
Get-Content third_party/rknn/include/rknn_matmul_api.h | Select-Object -Skip 116 -First 36
# 76 WIN
rg -n 'dynamic_shape|动态.*M|动态形状' docs src/cpp
# 77 WIN
Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 105 -First 55
# 78 WIN
Get-Content third_party/rknn/include/rknn_matmul_api.h | Select-Object -Skip 89 -First 27
# 79 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -First 45
# 80 WIN
tar -czf "$env:TEMP/int8-split.tar.gz" src/cpp tools/int8_eval
# 81 WIN / VM
scp "$env:TEMP/int8-split.tar.gz" vm-ai:int8-split.tar.gz
# 82 WIN -> VM (SCP BOARD)
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-dec14 && tar xzf ~/int8-split.tar.gz && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o split && scp split tools/int8_eval/board.py root@192.168.31.153:/userdata/ai-infra/research/int8-dec14/'
# 83 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && sha256sum split && python3 board.py split.jsonl --native --names m32 m16 m64 --rounds 2 --cases long && python3 board.py split-check.jsonl --native --hidden --names m32 m64 m16'
# 84 WIN
Get-Content tools/int8_eval/plot.py -Encoding utf8
# 85 WIN -> BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-dec14 && python3 board.py comparison.jsonl --native --names custom rk8 m64 fp16 --rounds 3'
# 86 WIN
Get-Content README.md -Encoding UTF8 -TotalCount 19
# 87 WIN
Get-Content results/int8-dec14/primary.jsonl -Encoding utf8 | ConvertFrom-Json | ForEach-Object { $_.log -match 'topk ->|mlock|major|madvise' } | Group-Object | Select-Object Count,Name
# 88 WIN
Get-Content results/int8-dec14/examples.json -Encoding UTF8 -Raw | ConvertFrom-Json | Select-Object -First 8 name,case,text | Format-Table -Wrap
# 89 WIN
Get-Content docs/int8-eval-dec14-commands.md -TotalCount 3 -Encoding utf8
# 90 WIN / BOARD
scp rk3576:/userdata/ai-infra/research/int8-dec14/split build/int8-dec14/
# 91 WIN
Get-ChildItem build/int8-dec14 -File | Get-FileHash | Format-Table Hash,Path
# 92 WIN / BOARD
scp rk3576:/userdata/ai-infra/research/int8-dec14/affinity.jsonl rk3576:/userdata/ai-infra/research/int8-dec14/split.jsonl rk3576:/userdata/ai-infra/research/int8-dec14/split-check.jsonl rk3576:/userdata/ai-infra/research/int8-dec14/comparison.jsonl results/int8-dec14/
# 93 WIN
python tools/int8_eval/summary.py results/int8-dec14
# 94 WIN
python tools/int8_eval/plot.py results/int8-dec14
# 95 WIN
Get-Content results/int8-dec14/summary.json -Raw | ConvertFrom-Json | ForEach-Object { $_.comparison, $_.affinity, $_.split } | ForEach-Object { $_.PSObject.Properties | ForEach-Object { $_.Name,($_.Value | Select-Object ttft,tpot,p95,init,start_last,hwm,dec_rss,ttft_range,tpot_range | ConvertTo-Json -Compress) }}
# 96 WIN
Get-Content results/int8-dec14/comparison.jsonl -Encoding utf8 | ConvertFrom-Json | Where-Object { $_.case -eq 'long' -and $_.name -eq 'm64' } | ForEach-Object { $_.log -match 'warmup done|mlock|major|madvise|执行\(run|CPU 搬运|CPU 算子|greedy 合计|tokenize\+config' }
# 97 WIN
Get-Content results/int8-dec14/comparison.jsonl -Encoding utf8 -TotalCount 2 | ConvertFrom-Json | Select-Object -Last 1 -ExpandProperty log | Select-Object -First 14
# 98 WIN
git remote -v
# 99 WIN
git status --short --branch --untracked-files=all
# 100 WIN
git add -- README.md docs/int8-eval-dec14.md docs/int8-eval-dec14-commands.md src/cpp/main.cpp src/cpp/model/qwen.hpp src/cpp/npu/backend.hpp src/cpp/npu/pack_format.hpp tools/int8_eval results/int8-dec14
# 101 WIN
git diff --cached --check
# 102 WIN
git diff --cached --stat
# 103 WIN
git commit -m "Separate INT8 prefill and decode shapes and benchmark against RKLLM on RK3576"
# 104 WIN
git push -u origin codex/int8-eval-dec14
# 105 WIN
git status --short --branch
~~~

## Windows 性能与驱动审核

以下只读命令在 F:\ToolsForFuture\AI Infra 对应的主仓审核基线：

~~~powershell
git log -6 --oneline
git ls-files | rg '(quant|gptq|int8|npu|direct|decode|qwen)' | Select-Object -Last 110
rg -n 'QKV|head|decode|4\.\d|NPU|TTFT|K/V|K/V' docs/quant-report-20261209.md | Select-Object -Last 50
rg -n '(^[^ /#]|attn|head|gate|mlp|project|parallel|parallel_for|norm|tile|reorder|fuse|memcpy)' src/cpp/model/qwen.hpp | Select-Object -First 180
Get-Content src/cpp/npu/backend.hpp | Select-Object -First 290
rg -n '(mcap|m_cap|head_threads|matmul_set_core_mask|pool\[|thread\(|thread [a-z]+|#pragma omp|kbatch|K_LIMIT|auto scan|nseg)' src/cpp
Get-Content src/cpp/main.cpp | Select-Object -Skip 120 -First 204
Get-Content src/cpp/npu/backend.hpp | Select-Object -Skip 300 -First 96
rg -n -i 'gate_up|gate/up|绑|核|双核|固定.*线程|线程池|复用|亲和|mcap|K=256|64\.4' docs -g '*20261209*' -g '*review*' | Select-Object -Last 66
Get-Content src/cpp/model/qwen.hpp | Select-Object -Skip 257 -First 166
Get-Content src/cpp/model/qwen.hpp | Select-Object -Skip 123 -First 79
Get-Content src/cpp/npu/backend.hpp | Select-Object -Skip 119 -First 70
~~~

本工作树中审核头文件和绘图（最初的图是 primary，最终以 comparison 为准）：

~~~powershell
Get-Content third_party/rkllm/include/rkllm.h
Get-ChildItem tools/int8_eval,results/int8-dec14 | Select-Object Name,Length
Get-Content tools/int8_eval/summary.py
Get-Content results/int8-dec14/primary.jsonl | ConvertFrom-Json | Where-Object case -eq long | ForEach-Object { [pscustomobject]@{ name=$_.name;trial=$_.trial;samples=$_.samples.Count;main=$_.marks[0][1];load=($_.marks[1][1]-$_.marks[0][1])/1e9;prefill=($_.marks[2][1]-$_.marks[1][1])/1e9;decode=($_.marks[-1][1]-$_.marks[2][1])/1e9;tokens=$_.ids.Count;hwm=$_.marks[-1][3] } } | Format-Table
Get-Content tools/int8_eval/board.py -TotalCount 112
Get-Item C:/Windows/Fonts/msyh.ttc
python tools/int8_eval/plot.py results/int8-dec14
python tools/int8_eval/plot.py results/int8-dec14
~~~

## CPU 到 INT8 复盘查证

[复盘](hf-cpu-to-int8-retrospective.md) 仅在 Windows 阅读原有记录并重算汇总，没有在 VM 或 BOARD 启动新的推理。以下按查证任务归组。

~~~powershell
# WIN：主线、原始标记与复核
git status --short --branch
git log --oneline -30
rg -n '^##' docs/exp-20261208-cpu-to-npu-journey.md docs/worklog-20261209.md
rg --files results src/cpp | rg '2026120[89]|src/cpp' | Select-Object -First 85
Get-Content results/exp-20261209-head-rerank-pagefault.json,results/exp-20261209-cpu-ops-mt-neon.json,results/exp-20261209-fuse-qkv.json,results/exp-20261209-per-token-scale-and-warmup.json -Encoding UTF8
Get-Content docs/worklog-20261209.md -Encoding utf8 | Select-Object -Skip 568 -First 130
rg -n 'tps|prefill|decode|ms|→' results/exp-20261209-cpu-ops-mt-neon.json results/exp-20261209-npu-lm-head.json results/exp-20261209-prefill-kbatch-sweep.json | Select-Object -First 44
rg -n 'ms|MiB|阶段|结论|token' results/exp-20261209-npu-lm-head.json results/exp-20261209-head-sync-opt.json | Select-Object -First 29
rg -n 'tensor|data_offsets|scale|NATIVE|align|class |struct |tile|pack|qkv' src/cpp/io/safetensors.hpp src/cpp/base/quant.hpp src/cpp/quantize.cpp | Select-Object -First 53
Get-Content results/int8-dec14/comparison.jsonl -Encoding utf8 | ConvertFrom-Json | Where-Object { $_.case -eq 'long' -and $_.name -eq 'm64' -and $_.trial -eq 2 } | ForEach-Object { $_.launch; $_.marks[0,1,2,3,25] | ConvertTo-Json -Compress; $_.log -match 'by N|N=|warmup done|prefetch embed|greedy 合计|npu-all' }
rg -n 'GDB|gdb|vocab|regex|字节|精确|16\.05|全零|int32|线程|A/B|N=4864' docs/exp-20261208-cpu-to-npu-journey.md | Select-Object -First 41
Get-Content docs/exp-20261208-cpu-to-npu-journey.md -Encoding UTF8 | Select-Object -Skip 451 -First 35
Get-Content docs/exp-20261208-cpu-to-npu-journey.md -Encoding utf8 | Select-Object -Skip 72 -First 43
rg -n 'HQQ|DualQuant|剪枝|层剪|补偿|跳过|g128' docs/quant-report-20261209.md | Select-Object -First 17
Select-String -Path docs/hf-cpu-to-int8-retrospective.md -Pattern '\]\(([^)]+)\)' -AllMatches | ForEach-Object { $_.Matches } | ForEach-Object { Join-Path docs $_.Groups[1].Value } | Where-Object { -not (Test-Path -LiteralPath $_) }
python tools/int8_eval/summary.py results/int8-dec14
git status --short --branch

# WIN：历史 CPU 与权重常驻
Get-Content docs/exp-20261208-cpu-to-npu-journey.md -TotalCount 206
Get-Content results/exp-20261207-pure-cpu-ref.json,results/exp-20261208-qwen-cpu-vs-rkllm.json,results/exp-20261209-offline-quant-pack.json
rg -n '(^##|39\.25|18\.75|权重常驻|首次上传|耗时|NPU\s*次数|预量化|量化包|切片|精确|OOM|故障|768|111|系数)' docs/exp-20261208-cpu-to-npu-journey.md docs/worklog-20261209.md | Select-Object -First 118
Get-Content docs/exp-20261208-cpu-to-npu-journey.md | Select-Object -Skip 208 -First 225
Get-Content docs/exp-20261208-cpu-to-npu-journey.md | Select-Object -Skip 432 -First 121
Get-Content results/exp-20261207-pure-cpu-ref.json -Tail 8
git log --reverse --format='%h %s' -- src/cpp/qwen_cpu.cpp src/cpp/quantize.cpp research/direct-matmul-dec06/cpp/main.cpp | Select-Object -First 22

# WIN：量化与候选召回
rg -n '召回|K=32|K=64|词表头粗筛|recall|top.K' docs results -g '*2026120[89]*' -g '*dec09*' | Select-Object -First 70
Get-Content -Encoding utf8 results/exp-20261208-w4a8-vs-w8a8.json,results/exp-20261209-awq-gptq-perrow.json,results/exp-20261209-head-topk-sweep.json
rg -n '12\.76|2\.36|2\.14|生成文本|条件困惑|条件 PPL|自身|对齐 PPL|伪量化|256.*token|5\.4 倍|W4A8 vs' docs/exp-20261208-cpu-to-npu-journey.md research/eval/awq_gptq_perrow.py docs/quant-report-20261209.md | Select-Object -First 55
rg -n 'class |QLinear|model\.named_modules|isinstance|lm_head|calib_ids|range\(min|clip|H\[|named_children|wq|mode ==' research/eval/awq_gptq_perrow.py
Get-Content -Encoding utf8 research/eval/awq_gptq_perrow.py | Select-Object -Skip 198 -First 88

# WIN：Git
git add -- README.md docs/int8-eval-dec14-commands.md docs/hf-cpu-to-int8-retrospective.md
git diff --cached --check
git diff --cached --stat
git commit -m "Document CPU-to-INT8 inference debugging, failed experiments and RK3576 measurements"
git push origin codex/int8-eval-dec14
git status --short --branch
~~~

## Windows 质量审核

```powershell
git ls-tree -r --name-only main | rg -i 'ppl|w8a8|awq|gptq|quant.*(report|review)|fp16|baseline|校准|corpus|eval.*qwen'
git show main:docs/quant-report-20261209.md
git grep -n -E 'RKLLM_INFER_GET_LOGITS|RKLLM_RUN_GET_LOGITS|rkllm_output_logits|RKLLMLogits|RKLLM_LOGITS|INFER_GET_LAST_HIDDEN' main -- ':!*.ipynb' | Select-Object -First 70
git show main:third_party/rkllm/include/rkllm.h | Select-String -Pattern 'LOGIT|HIDDEN|logit|hidden|prompt_cache|history|KVCache' -Context 2,3
git ls-tree -r --name-only main | rg 'qwen_cpu|cpu-npu|cpu_npu|research/eval|wikitext|calib|rknpu.*hpp|hidden|rkllm.*\.cpp'
git show main:research/eval/awq_gptq_perrow.py | Select-String -Pattern 'ids|token|wikitext|model_path|MODEL|BASE|argparse|cross_entropy|lm_head|seq_len' -Context 1,1
git ls-tree -r --name-only main | rg '^(src/|research/.+/cpp/.*(main|head)|tools/.*(w8|ppl))'
git show main:src/cpp/model/qwen.hpp | Select-String -Pattern 'forward|rms_norm|token|logits|topk|rank|head|hidden' | Select-Object -Last 84
git show main:research/eval/awq_gptq_perrow.py | Select-Object -Skip 29 -First 27
git grep -n -i -E 'last_hidden_layer|RKLLM_INFER_.*LOGIT|rkllm_set.*callback|rkllm.*logits' main -- docs tools research third_party/rkllm | Select-Object -First 45
git show main:src/cpp/main.cpp | Select-String -Pattern 'step\(|model\.greedy|batch_step|prefill_batch|model\.batch|token_ids|input_ids|m\.greedy|logit' -Context 1,2
git show main:src/cpp/main.cpp | Select-Object -Skip 100 -First 160
git show main:src/cpp/model/qwen.hpp | Select-String -Pattern 'void step_batch|最后一行做 final|rmsnorm\(hidden.data\(\), final_norm_|void step\(' -Context 0,3
Get-Content -Raw -Encoding utf8 tools/int8_eval/score.py | python -c "import sys,ast; ast.parse(sys.stdin.read(),feature_version=(3,8)); print('Python 3.8 grammar ok')"
python -c "import ast,tokenize; ast.parse(tokenize.open('tools/int8_eval/score.py').read(),feature_version=(3,8)); print('Python 3.8 grammar ok')"
Get-ChildItem results/int8-dec14 | Select-Object Name,Length
Get-Content -Encoding utf8 results/int8-dec14/score.json
Get-Content -Encoding utf8 -Raw results/int8-dec14/examples.json | ConvertFrom-Json | ForEach-Object { '{0} {1} {2} {3}' -f $_.name,$_.case,$_.ids.Count,$_.text } | Sort-Object -Unique
Get-Content -Encoding utf8 results/int8-dec14/primary.jsonl,results/int8-dec14/bench.jsonl,results/int8-dec14/final.jsonl | ConvertFrom-Json | Group-Object name,case | ForEach-Object { '{0}: {1} trials; {2}' -f $_.Name,$_.Count,(($_.Group | ForEach-Object { $_.ids -join ',' } | Sort-Object -Unique) -join ' / ') }
Get-Content -Encoding utf8 tools/int8_eval/score.py | Select-Object -Last 110
Get-Content results/int8-dec14/dual-check.jsonl | ConvertFrom-Json | Select-Object -First 2 -Property name,case,hash,sha256,bytes
Get-Content results/int8-dec14/hidden.jsonl,results/int8-dec14/dual-check.jsonl | ConvertFrom-Json | Select-Object name,case,sha256 | Format-Table -AutoSize
Get-Content -Encoding utf8 -Raw results/int8-dec14/score.json | ConvertFrom-Json | ForEach-Object { $s=$_; 'hf','custom','rk8','fp16' | ForEach-Object { $a=$s.wiki.$_; $b=$s.zh.$_; '{0}: combined PPL {1:N4} / accuracy {2:P2} / top1 agreement {3:P2}' -f $_,[Math]::Exp(($a.nll+$b.nll)/381),(($a.n*$a.top1_accuracy+$b.n*$b.top1_accuracy)/381),(($a.n*$a.top1_agreement_hf+$b.n*$b.top1_agreement_hf)/381) } }
```
