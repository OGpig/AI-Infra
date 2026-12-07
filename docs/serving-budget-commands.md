# RK3576 工业共载与词表头实验：终端记录

WIN 为 Windows 工作树。ssh 引号内为 VM/BOARD 命令，scp 标注传输端。板上每次推理的完整 argv 在对应 JSONL，环境由启动脚本设定。Windows 保存的 budget-run SHA-256：f6d3b1d758714641fd222a6684c2a372ef342946c701267b00b6df0aaa15cf6c。

**WIN**

```powershell
git status --short --branch
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.hpp
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 174 -First 120
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.hpp
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 427 -First 48
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 146 -First 36
```

**WIN ↔ BOARD**

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'uptime && ls /userdata/ai-infra/research/deepinfer-shape-dec07/shape-run && free -m'
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 345 -First 24
```

**WIN**

```powershell
Get-Content tools/stage_compare_board.py | Select-Object -First 135
```

**WIN**

```powershell
git switch -c codex/rk3576-serving-cpu-budget
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/main.cpp | Select-Object -Skip 115 -First 63
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.cpp -Tail 43
```

**WIN ↔ VM**

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research && mkdir serving-budget-dec07'
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'mkdir /userdata/ai-infra/research/serving-budget-dec07'
```

**WIN**

```powershell
$src = git ls-files 'research/direct-matmul-dec06/cpp/*.hpp' 'research/direct-matmul-dec06/cpp/*.cpp' 'research/direct-matmul-dec06/cpp/Makefile'; tar -czf "$env:TEMP/serving-budget-src.tgz" tools/ttft_phase.hpp $src
```

**WIN ↔ VM**

```powershell
scp "$env:TEMP/serving-budget-src.tgz" vm-ai:serving-budget-src.tgz
```

**WIN → VM → BOARD**

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/serving-budget-dec07 && tar xzf ~/serving-budget-src.tgz && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/serving-budget-dec07/budget-run'
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'taskset --help 2>&1 | head -18 && ls /sys/class/thermal/'
```

**WIN**

```powershell
Get-Content tools/ttft_phase.hpp
```

**WIN ↔ BOARD**

```powershell
scp tools/rk3576-budget.sh tools/serving_budget_board.py rk3576:/userdata/ai-infra/research/serving-budget-dec07/
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/serving-budget-dec07 && python3 serving_budget_board.py bench bench.jsonl && python3 serving_budget_board.py verify checks.jsonl'
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/prefill_trace.hpp
```

**WIN**

```powershell
Get-Content tools/dualcore_analysis.py -TotalCount 105
```

**WIN ↔ BOARD**

```powershell
scp tools/serving_budget_colocate.py tools/serving_budget_trace.py tools/stage_compare_board.py tools/dualcore_analysis.py tools/compute_split_board.py tools/ttft_check_logits.py tools/ttft_board.py rk3576:/userdata/ai-infra/research/serving-budget-dec07/
```

**WIN**

```powershell
New-Item -ItemType Directory -Path results/serving-budget-dec07
```

**WIN**

```powershell
Get-Content research/direct-matmul-dec06/cpp/model.hpp | Select-Object -Skip 20 -First 8
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'uname -r && cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor && cat /sys/class/devfreq/*npu*/governor && cat /sys/class/thermal/thermal_zone0/temp'
```

**WIN ↔ BOARD**

```powershell
scp rk3576:/userdata/ai-infra/research/serving-budget-dec07/budget-run research/direct-matmul-dec06/cpp/build-local/
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/serving-budget-dec07 && wc -l bench.jsonl checks.jsonl'
```

**WIN ↔ BOARD**

```powershell
scp tools/rk3576-budget.sh tools/serving_budget_board.py rk3576:/userdata/ai-infra/research/serving-budget-dec07/
```

**WIN ↔ BOARD**

```powershell
scp rk3576:/userdata/ai-infra/research/serving-budget-dec07/bench.jsonl results/serving-budget-dec07/
```

**WIN ↔ BOARD**

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/serving-budget-dec07 && python3 serving_budget_colocate.py colocate.jsonl && python3 serving_budget_trace.py capture head.trace.gz && python3 serving_budget_trace.py analyze head.trace.gz && python3 serving_budget_board.py bench spin.jsonl --lengths 229 --modes dedicated/tile balanced/tile passive/tile --rounds 3'
```

**WIN**

```powershell
python -c "import json,statistics as s,itertools; r=[json.loads(x) for x in open('results/serving-budget-dec07/bench.jsonl')]; print(*[(k,[round(s.median(i[c] for i in v),2) for c in ['ttft','tpot','decode_cpu_ms','head_first_ms','prefill_cpu_ms','hwm_mib']], [round(f(i['tpot'] for i in v),2) for f in (min,max)]) for k,g in itertools.groupby(sorted(r,key=lambda x:(x['n'],x['mode'])),lambda x:(x['n'],x['mode'])) if (v:=list(g))],sep='\n')"
```

**WIN**

```powershell
git diff --stat
```

**WIN ↔ BOARD**

```powershell
scp rk3576:/userdata/ai-infra/research/serving-budget-dec07/checks.jsonl rk3576:/userdata/ai-infra/research/serving-budget-dec07/colocate.jsonl rk3576:/userdata/ai-infra/research/serving-budget-dec07/head.trace.gz results/serving-budget-dec07/
```

**WIN**

```powershell
python -c "import sys,pathlib;sys.path.insert(0,'tools');from serving_budget_summary import *;d=summarize(read(Path('results/serving-budget-dec07/colocate.jsonl')));print(json.dumps(d,indent=2))"
```

**WIN ↔ BOARD**

```powershell
scp rk3576:/userdata/ai-infra/research/serving-budget-dec07/spin.jsonl results/serving-budget-dec07/
```

**WIN**

```powershell
python tools/serving_budget_trace.py analyze results/serving-budget-dec07/head.trace.gz --plot results/serving-budget-dec07/head.png
```

**WIN**

```powershell
python tools/serving_budget_summary.py results/serving-budget-dec07
```

**WIN**

```powershell
Get-Content .gitattributes
```

**WIN**

```powershell
Get-FileHash research/direct-matmul-dec06/cpp/build-local/budget-run | Format-List Hash
```

**WIN**

```powershell
git add -- README.md docs/serving-budget-rk3576.md docs/serving-budget-commands.md research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/decoder.hpp research/direct-matmul-dec06/cpp/main.cpp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/matmul.hpp tools/stage_compare_board.py tools/rk3576-budget.sh tools/serving_budget_board.py tools/serving_budget_colocate.py tools/serving_budget_trace.py tools/serving_budget_summary.py results/serving-budget-dec07
```

**WIN**

```powershell
git diff --cached --check
```

**WIN**

```powershell
git commit -m "Measure RK3576 CPU budgets and overlap greedy head reductions with dual NPU"
```

**WIN**

```powershell
git push -u origin codex/rk3576-serving-cpu-budget
```

**WIN**

```powershell
git status --short --branch
```
