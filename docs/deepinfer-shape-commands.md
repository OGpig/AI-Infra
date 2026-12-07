# DeepInfer 与 RK3576 形状实验：终端记录

WIN 为当前工作树；WIN:DS 为给定 F 盘 DeepInfer 检出；SSH 引号内在目标主机执行。运行脚本的进程参数随 bench.jsonl、boundary.jsonl 保存；verify 子命令由同一脚本和 ttft_check_logits.check 构造。shape-run 的 SHA-256：458066f2b325bb641d12cd0d0f6be061690eb83935adc46dc7e91ee7dea3b2f5。

**WIN**

```powershell
Get-Location
```

**WIN**

```powershell
Get-ChildItem -Force -LiteralPath 'F:\ToolsForFuture\AI Infra\third_party\DeepInfer' | Select-Object Mode,Name
```

**WIN:DS**

```powershell
git status --short --branch
```

**WIN:DS**

```powershell
Get-Content README.md -TotalCount 110
```

**WIN:DS**

```powershell
rg --files deepinfer examples csrc | rg -i 'schedul|offline_inference|engine\.py|batch_plan|stream|overlap|graph_runner|paged|microbatch' | Select-Object -First 120
```

**WIN:DS**

```powershell
rg -n 'class |schedule|batch|budget|prefill|decode|commit|rollback|async' csrc/engine/scheduler.hpp | Select-Object -First 200
```

**WIN:DS**

```powershell
rg -n 'def (step|.*async|.*execute|generate)|zos|last_output|postprocess|schedule\(|execute_model\(' deepinfer/engine/llm_engine.py | Select-Object -First 145
```

**WIN:DS**

```powershell
Get-Content deepinfer/engine/llm_engine.py | Select-Object -Skip 887 -First 184
```

**WIN:DS**

```powershell
rg -n 'def execute_model_step|pre_sampler_sync|def flush_inflight_reqs|prev_step_state|StepState' deepinfer/worker | Select-Object -First 130
```

**WIN:DS**

```powershell
Get-Content deepinfer/worker/worker.py | Select-Object -Skip 91 -First 215
```

**WIN:DS**

```powershell
Get-Content csrc/engine/scheduler.hpp | Select-Object -Skip 336 -First 139
```

**WIN**

```powershell
git status --short --branch
```

**WIN**

```powershell
git -C 'F:\ToolsForFuture\AI Infra' log -1 --oneline --decorate
```

**WIN**

```powershell
git -C 'F:\ToolsForFuture\AI Infra' show --stat -1
```

**WIN**

```powershell
rg -n '<h[123]|迁移|RK3576|推荐|chunk' 'F:\ToolsForFuture\AI Infra\docs\deepinfer-code-reading.html' | Select-Object -Last 66
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 226 -First 145
```

**WIN:DS**

```powershell
rg -n 'budget|estimate|cost|chunked' csrc/engine/scheduler.hpp
```

**WIN:DS**

```powershell
Get-Content csrc/engine/scheduler.hpp | Select-Object -Skip 498 -First 95
```

**WIN:DS**

```powershell
rg -n 'chunk_checkpoints|get_chunk_size|time_budget|chunk_size.*cost|budget.*cost' deepinfer csrc | Select-Object -First 100
```

**WIN**

```powershell
git diff --stat dfff545 HEAD -- research/direct-matmul-dec06/cpp
```

**WIN ↔ BOARD**

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'ls /userdata/ai-infra/research/stage-compare-dec07/stage-opt'
```

**WIN:DS**

```powershell
rg -n 'chunk_checkpoints|time_budget|solve.*chunk|estimate.*chunk' deep_cluster examples | Select-Object -First 100
```

**WIN**

```powershell
rg -n -C 4 'begin_last_chunk|batch_rows|void Backend::pin' research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -First 120
```

**WIN**

```powershell
git switch -c codex/deepinfer-shape-study
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/main.cpp -TotalCount 83
```

**WIN ↔ VM**

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research && mkdir deepinfer-shape-dec07'
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'mkdir /userdata/ai-infra/research/deepinfer-shape-dec07'
```

**WIN**

```powershell
$src = git ls-files 'research/direct-matmul-dec06/cpp/*.hpp' 'research/direct-matmul-dec06/cpp/*.cpp' 'research/direct-matmul-dec06/cpp/Makefile'; tar -czf "$env:TEMP/deepinfer-shape-src.tgz" tools/ttft_phase.hpp $src
```

**WIN ↔ VM**

```powershell
scp "$env:TEMP/deepinfer-shape-src.tgz" vm-ai:deepinfer-shape-src.tgz
```

**WIN → VM → BOARD**

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/deepinfer-shape-dec07 && tar xzf ~/deepinfer-shape-src.tgz && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/deepinfer-shape-dec07/shape-run'
```

**WIN ↔ BOARD**

```powershell
scp tools/deepinfer_shape_board.py tools/compute_split_board.py tools/ttft_check_logits.py rk3576:/userdata/ai-infra/research/deepinfer-shape-dec07/
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/deepinfer-shape-dec07 && python3 deepinfer_shape_board.py bench bench.jsonl && python3 deepinfer_shape_board.py verify verify.jsonl'
```

**WIN:DS**

```powershell
git rev-parse HEAD
```

**WIN:DS**

```powershell
git remote get-url origin
```

**WIN:DS**

```powershell
rg -n 'SLO|budget|chunk|调度|异步' doc/inference_deployment_qa.md | Select-Object -First 51
```

**WIN:DS**

```powershell
rg -n 'pipeline|communication|overlap|microbatch|stream' doc/inference_deployment_qa.md | Select-Object -First 42
```

**WIN**

```powershell
rg -n -A85 'Vec Head::forward' research/direct-matmul-dec06/cpp/matmul.cpp
```

**WIN**

```powershell
rg -n -A30 'Vec Linear::forward\(|if \(backend.decode_pair\)' research/direct-matmul-dec06/cpp/{decoder,matmul}.cpp
```

**WIN**

```powershell
rg -n -A20 'Vec Linear::forward\(|if \(backend.decode_pair\)' research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/matmul.cpp
```

**WIN:DS**

```powershell
Get-Content csrc/engine/scheduler.hpp | Select-Object -Skip 642 -First 60
```

**WIN**

```powershell
New-Item -ItemType Directory -Path results/deepinfer-shape-dec07
```

**WIN:DS**

```powershell
Get-Content examples/offline_inference.py -TotalCount 62
```

**WIN ↔ BOARD**

```powershell
scp rk3576:/userdata/ai-infra/research/deepinfer-shape-dec07/shape-run research/direct-matmul-dec06/cpp/build-local/
```

**WIN**

```powershell
Get-FileHash research/direct-matmul-dec06/cpp/build-local/shape-run | Format-List Hash
```

**WIN**

```powershell
rg -n 'static.*(kBatch|hidden|inner|vocab)|constexpr.*(kBatch|hidden|inner|vocab)' research/direct-matmul-dec06/cpp/model.hpp
```

**WIN**

```powershell
Get-Content 'F:\ToolsForFuture\AI Infra\third_party\DeepInfer\deepinfer\worker\cuda_graph_runner.py' | Select-String -Pattern 'def select\(|class .*Runner|def capture\(' | Select-Object -First 8
```

**WIN:DS**

```powershell
rg -n -A12 'def select\(' deepinfer/worker/cuda_graph_runner.py
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/deepinfer-shape-dec07 && python3 deepinfer_shape_board.py bench boundary.jsonl --lengths 64 && python3 deepinfer_shape_board.py verify boundary-check.jsonl --lengths 64'
```

**WIN ← BOARD**

```powershell
scp rk3576:/userdata/ai-infra/research/deepinfer-shape-dec07/bench.jsonl rk3576:/userdata/ai-infra/research/deepinfer-shape-dec07/verify.jsonl results/deepinfer-shape-dec07/
```

**WIN**

```powershell
Get-Content results/deepinfer-shape-dec07/bench.jsonl | ConvertFrom-Json | Group-Object n,m | ForEach-Object { $s=@($_.Group.ttft_ms | Sort-Object); '{0}: {1:N1} [{2:N1},{3:N1}]' -f $_.Name,$s[1],$s[0],$s[2] }
```

**WIN**

```powershell
Get-Content results/deepinfer-shape-dec07/bench.jsonl | ConvertFrom-Json | Where-Object repeat -eq 0 | Select-Object n,m,tile_calls,math_ms
```

**WIN ↔ BOARD**

```powershell
scp 'rk3576:/userdata/ai-infra/research/deepinfer-shape-dec07/boundary*.jsonl' results/deepinfer-shape-dec07/
```

**WIN**

```powershell
git add -- README.md docs/deepinfer-rk3576-scheduling.md docs/deepinfer-shape-commands.md research/direct-matmul-dec06/cpp/main.cpp tools/deepinfer_shape_board.py results/deepinfer-shape-dec07
```

**WIN**

```powershell
git diff --cached --check
```

**WIN**

```powershell
git commit -m "Study DeepInfer scheduling and measure RK3576 prefill shape buckets"
```

**WIN**

```powershell
git push -u origin codex/deepinfer-shape-study
```

**WIN**

```powershell
git status --short --branch
```
