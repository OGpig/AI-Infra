# Qwen 单核与多核计算实验命令记录

[方法、统计口径、数值和复现入口](compute-split-rk3576.md)。入口为 Windows PowerShell，按实际调用顺序排列。标记远端命令的实际执行环境或文件传输方向，含探查、重编、校验和 Git 操作。板端脚本中循环的输入、模式和轮次另见各 JSONL；挂起检查只在上一个板测完成后才启动下一项。

### 1. WIN

```powershell
git status --short --branch
```

### 2. WIN

```powershell
git log -4 --oneline
```

### 3. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -First 340
```

### 4. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'uname -r; ls /userdata/ai-infra/research; ls /sys/bus/event_source/devices; ls /sys/class/devfreq; ls /sys/devices/system/cpu/cpufreq'
```

### 5. WIN → VM

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 vm-ai 'command -v aarch64-linux-gnu-g++'
```

### 6. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 162 -First 72
```

### 7. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 535 -First 45
```

### 8. WIN

```powershell
Get-Content -Encoding utf8 tools/dualcore_board.py -TotalCount 125
```

### 9. WIN → BOARD

```powershell
ssh rk3576 'ls /sys/bus/event_source/devices; ls /sys/class/devfreq; ls /sys/class/devfreq/*dmc*; cat /sys/devices/system/cpu/cpufreq/policy*/affected_cpus; ls /sys/kernel/debug | grep -E "ddr|dmc|dfi|rockchip"; ls /userdata/ai-infra/research; ps -eo pid,comm,pcpu --sort=-pcpu | head'
```

### 10. WIN → VM

```powershell
ssh vm-ai 'command -v aarch64-linux-gnu-g++'
```

### 11. WIN

```powershell
git worktree list
```

### 12. WIN

```powershell
git switch -c codex/rk3576-compute-split
```

### 13. WIN → BOARD

```powershell
ssh rk3576 'mkdir /userdata/ai-infra/research/qwen-compute-dec07'
```

### 14. WIN → VM

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra && mkdir -p research/qwen-compute-dec07/tools research/qwen-compute-dec07/research/direct-matmul-dec06/cpp'
```

### 15. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 414 -First 79
```

### 16. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 509 -First 35
```

### 17. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.hpp | Select-String 'paired|run_batch|prepare|decode_pair'
```

### 18. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/Makefile -TotalCount 22
```

### 19. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/*.cpp research/direct-matmul-dec06/cpp/*.hpp research/direct-matmul-dec06/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/qwen-compute-dec07/research/direct-matmul-dec06/cpp/"
```

### 20. WIN → VM

```powershell
scp tools/ttft_phase.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/qwen-compute-dec07/tools/"
```

### 21. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/qwen-compute-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/qwen-compute-dec07/qwen-compute'
```

### 22. WIN → BOARD

```powershell
scp tools/compute_split_board.py tools/ttft_check_logits.py tools/dualcore_board.py results/ttft-dec07-logits.jsonl rk3576:/userdata/ai-infra/research/qwen-compute-dec07/
```

### 23. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && python3 compute_split_board.py verify --modes 4:1 --out check-initial.jsonl && python3 -u compute_split_board.py bench --long --rounds 3 --modes 0:0,1:0,2:0,4:0,8:0,4:1,4:0:big --out long.jsonl && python3 -u compute_split_board.py bench --rounds 4 --modes 0:0,1:0,2:0,4:0,8:0,4:1,4:0:big --out short.jsonl'
```

### 24. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l check-initial.jsonl long.jsonl'
```

### 25. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/prefill_trace.hpp
```

### 26. WIN → BOARD

```powershell
ssh rk3576 'ls /sys/class/devfreq-event /sys/kernel/debug/rockchip* /sys/devices/platform/*dfi*; ls /sys/bus/platform/drivers | grep -E "ddr|dmc|dfi"; ls /sys/devices/system/cpu/cpu4/cache; cat /proc/sys/kernel/perf_event_paranoid'
```

### 27. WIN

```powershell
Get-Content -Encoding utf8 tools/ttft_phase.hpp
```

### 28. WIN → BOARD

```powershell
ssh rk3576 'ls -la /sys/class/devfreq-event/event0/; cat /sys/class/devfreq-event/event0/name; ls /sys/bus/event_source/devices/armv8_cortex_a72; ls /sys/kernel/debug | head -80; cat /proc/sys/kernel/perf_event_paranoid'
```

### 29. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l check-initial.jsonl long.jsonl'
```

### 30. WIN

```powershell
git diff --check
```

### 31. WIN

```powershell
Get-Content -Encoding utf8 tools/dualcore_analysis.py -TotalCount 79
```

### 32. WIN → BOARD

```powershell
scp tools/compute_split_board.py tools/dualcore_board.py tools/compute_split_trace.py rk3576:/userdata/ai-infra/research/qwen-compute-dec07/
```

### 33. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && python3 -c "import json; print([(r[\"mode\"],round(r[\"ttft_ms\"]),round(r[\"attn_ms\"]),round(r[\"mlp_ms\"])) for r in map(json.loads,open(\"long.jsonl\"))])"'
```

### 34. WIN → BOARD

```powershell
scp tools/compute_memory_control.py rk3576:/userdata/ai-infra/research/qwen-compute-dec07/
```

### 35. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && timeout 420 sh -c "until test -f short.jsonl && test \$(wc -l < short.jsonl) -eq 28; do sleep 2; done" && python3 compute_split_trace.py capture pipeline.trace.gz && python3 -u compute_split_board.py bench --long --rounds 3 --modes 0:0:one,1:0:one,0:0:big,4:0:big,4:1:big --out fixed.jsonl && python3 -u compute_memory_control.py --out pressure.jsonl && python3 compute_split_board.py verify --modes 4:0:big,8:0 --out check-final.jsonl'
```

### 36. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l long.jsonl short.jsonl'
```

### 37. WIN → BOARD

```powershell
ssh rk3576 'ls /sys/bus/event_source/devices/armv8_cortex_a72/events; ls /sys/bus/event_source/devices/armv8_cortex_a53/events; cat /sys/bus/event_source/devices/armv8_cortex_a72/cpus; cat /sys/class/devfreq-event/event0/enable_count'
```

### 38. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/model.hpp -TotalCount 18
```

### 39. WIN

```powershell
git status --short --branch
```

### 40. WIN → BOARD

```powershell
ssh rk3576 'cat /sys/bus/event_source/devices/armv8_cortex_a72/type /sys/bus/event_source/devices/armv8_cortex_a72/events/cpu_cycles /sys/bus/event_source/devices/armv8_cortex_a72/events/inst_retired /sys/bus/event_source/devices/armv8_cortex_a72/events/l2d_cache_refill'
```

### 41. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l long.jsonl short.jsonl'
```

### 42. WIN

```powershell
New-Item -ItemType Directory -Force results/compute-split-dec07 | Select-Object FullName
```

### 43. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/qwen-compute research/direct-matmul-dec06/cpp/build-local/qwen-compute
```

### 44. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/Makefile research/direct-matmul-dec06/cpp/prefill_pmu.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/qwen-compute-dec07/research/direct-matmul-dec06/cpp/"
```

### 45. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/qwen-compute-dec07 && make CROSS="aarch64-linux-gnu-g++ -DQWEN_PREFILL_PMU" -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/qwen-compute-dec07/qwen-pmu'
```

### 46. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/long.jsonl rk3576:/userdata/ai-infra/research/qwen-compute-dec07/check-initial.jsonl results/compute-split-dec07/
```

### 47. WIN

```powershell
Get-Command clang-format -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
```

### 48. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l short.jsonl'
```

### 49. WIN

```powershell
rg -n 'class GatePipeline|prefill_compute|paired\(' research/direct-matmul-dec06/cpp
```

### 50. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 443 -First 82
```

### 51. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/qwen-pmu research/direct-matmul-dec06/cpp/build-local/qwen-pmu
```

### 52. WIN → BOARD

```powershell
scp tools/compute_split_pmu.py rk3576:/userdata/ai-infra/research/qwen-compute-dec07/
```

### 53. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && timeout 450 sh -c "until test -f check-final.jsonl && test \$(wc -l < check-final.jsonl) -eq 8; do sleep 2; done" && python3 -u compute_split_pmu.py pmu.jsonl'
```

### 54. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l short.jsonl fixed.jsonl'
```

### 55. WIN

```powershell
Get-FileHash research/direct-matmul-dec06/cpp/build-local/qwen-compute | Select-Object -ExpandProperty Hash
```

### 56. WIN

```powershell
rg -n '双核与分页|时空图' README.md
```

### 57. WIN

```powershell
Get-Content third_party/rknn/include/rknn_matmul_api.h | Select-String 'rknn_matmul_set_core_mask' -Context 0,1
```

### 58. WIN

```powershell
python tools/compute_split_summary.py results/compute-split-dec07
```

### 59. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l short.jsonl fixed.jsonl'
```

### 60. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && ls -lh'
```

### 61. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/short.jsonl rk3576:/userdata/ai-infra/research/qwen-compute-dec07/pipeline.trace.gz results/compute-split-dec07/
```

### 62. WIN

```powershell
python tools/compute_split_summary.py results/compute-split-dec07 | Select-String '"short"|"4:0:big"|"pipeline"' -Context 0,9
```

### 63. WIN → BOARD

```powershell
scp tools/compute_split_board.py rk3576:/userdata/ai-infra/research/qwen-compute-dec07/
```

### 64. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && timeout 420 sh -c "until test -f pmu.jsonl && test \$(wc -l < pmu.jsonl) -eq 6; do sleep 2; done" && python3 -u compute_split_board.py bench --long --rounds 3 --modes 4:0:big,4:0:big:dual --out npu-long.jsonl && python3 -u compute_split_board.py bench --rounds 4 --modes 4:0:big,4:0:big:dual --out npu-short.jsonl && python3 compute_split_board.py verify --modes 4:0:big:dual --out check-dual.jsonl'
```

### 65. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l fixed.jsonl'
```

### 66. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && python3 -c "import json;print([(r[\"mode\"],round(r[\"ttft_ms\"]),round(r[\"attn_ms\"]),round(r[\"silu_region_ms\"])) for r in map(json.loads,open(\"fixed.jsonl\"))])"'
```

### 67. WIN

```powershell
python -m py_compile tools/compute_split_pmu.py tools/compute_split_board.py tools/compute_split_trace.py tools/compute_split_summary.py tools/compute_memory_control.py
```

### 68. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l fixed.jsonl pressure.jsonl'
```

### 69. WIN

```powershell
Get-Content -Encoding UTF8 results/compute-split-dec07/summary.json | ConvertFrom-Json | ForEach-Object { $_.short.PSObject.Properties | ForEach-Object { [PSCustomObject]@{Mode=$_.Name;TTFT=$_.Value.ttft_ms;Cores=$_.Value.cpu_cores} } } | Format-Table
```

### 70. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/matmul.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/qwen-compute-dec07/research/direct-matmul-dec06/cpp/"
```

### 71. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/qwen-compute-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/qwen-compute-dec07/qwen-rebuilt'
```

### 72. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l fixed.jsonl pressure.jsonl'
```

### 73. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/fixed.jsonl results/compute-split-dec07/
```

### 74. WIN

```powershell
python tools/compute_split_summary.py results/compute-split-dec07 | Select-String '"fixed"' -Context 0,64
```

### 75. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l pressure.jsonl'
```

### 76. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && sha256sum qwen-compute qwen-pmu qwen-rebuilt'
```

### 77. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && python3 -c "import json; print([(r[\"load\"],round(r[\"ttft_ms\"]),round(r[\"background_logical_GBs\"],2)) for r in map(json.loads,open(\"pressure.jsonl\"))])"'
```

### 78. WIN

```powershell
git diff --check
```

### 79. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l pressure.jsonl check-final.jsonl pmu.jsonl'
```

### 80. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/pressure.jsonl rk3576:/userdata/ai-infra/research/qwen-compute-dec07/check-final.jsonl results/compute-split-dec07/
```

### 81. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && cat pmu.jsonl'
```

### 82. WIN

```powershell
python tools/compute_split_summary.py results/compute-split-dec07 | Select-String '"pressure"' -Context 0,39
```

### 83. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && tail -3 pmu.jsonl'
```

### 84. WIN

```powershell
git status --short --branch
```

### 85. WIN

```powershell
Get-Content -Encoding utf8 results/compute-split-dec07/summary.json | ConvertFrom-Json | Select-Object -ExpandProperty short | Select-Object -ExpandProperty '8:0'
```

### 86. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l pmu.jsonl npu-long.jsonl'
```

### 87. WIN

```powershell
git diff --check
```

### 88. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l pmu.jsonl npu-long.jsonl'
```

### 89. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/pmu.jsonl results/compute-split-dec07/
```

### 90. WIN

```powershell
python tools/compute_split_summary.py results/compute-split-dec07 | Select-String '"pmu"' -Context 0,24
```

### 91. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l npu-long.jsonl'
```

### 92. WIN

```powershell
git diff --check
```

### 93. WIN

```powershell
git diff --check
```

### 94. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l npu-long.jsonl npu-short.jsonl'
```

### 95. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && python3 -c "import json; print([(r[\"mode\"],round(r[\"ttft_ms\"])) for r in map(json.loads,open(\"npu-long.jsonl\"))])"'
```

### 96. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l npu-short.jsonl check-dual.jsonl'
```

### 97. WIN

```powershell
git status --short
```

### 98. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l npu-long.jsonl npu-short.jsonl check-dual.jsonl'
```

### 99. WIN

```powershell
git status --porcelain=v1 --untracked-files=all
```

### 100. WIN

```powershell
Get-Item results/compute-split-dec07/pipeline.trace.gz | Select-Object Name,Length
```

### 101. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l npu-short.jsonl check-dual.jsonl'
```

### 102. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/npu-long.jsonl results/compute-split-dec07/
```

### 103. WIN

```powershell
git remote get-url origin
```

### 104. WIN

```powershell
git log -1 --oneline
```

### 105. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l npu-short.jsonl check-dual.jsonl'
```

### 106. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l npu-short.jsonl check-dual.jsonl'
```

### 107. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/npu-short.jsonl results/compute-split-dec07/
```

### 108. WIN

```powershell
python tools/compute_split_summary.py results/compute-split-dec07 | Select-String '"npu-short"' -Context 0,45
```

### 109. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/qwen-compute-dec07 && wc -l check-dual.jsonl'
```

### 110. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/qwen-compute-dec07/check-dual.jsonl results/compute-split-dec07/
```

### 111. WIN

```powershell
@'
from pathlib import Path
import json,re
doc=Path("docs/compute-split-rk3576.md")
assert all((doc.parent/u).exists() for u in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")))
root=Path("results/compute-split-dec07")
refs={r["case"]:r for r in map(json.loads,Path("results/ttft-dec07-logits.jsonl").read_text().splitlines())}
for name,n in [("long",21),("short",28),("fixed",15),("pmu",6),("pressure",9),("npu-long",6),("npu-short",8),("check-dual",4),("check-final",8),("check-initial",4)]:
 rows=list(map(json.loads,(root/(name+".jsonl")).read_text().splitlines()))
 assert len(rows)==n,(name,len(rows))
 if name.startswith("check"):
  for r in rows: assert {k:v for k,v in r.items() if k!="mode"}==refs[r["case"]]
 elif name!="pmu":
  assert len(set((r["trial"],r.get("load",r["mode"])) for r in rows))==n
  assert len(set(tuple(r["generated"]) for r in rows))==1
print("Verified 93 latency trials, 6 PMU runs, 16 full-logit cases and report links.")
'@ | python -
```

### 112. WIN

```powershell
git add -- README.md docs/compute-split-rk3576.md docs/compute-split-commands.md research/direct-matmul-dec06/cpp/Makefile research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/prefill_compute.hpp research/direct-matmul-dec06/cpp/prefill_pmu.hpp tools/dualcore_board.py tools/compute_memory_control.py tools/compute_split_board.py tools/compute_split_pmu.py tools/compute_split_summary.py tools/compute_split_trace.py results/compute-split-dec07
```

### 113. WIN

```powershell
git diff --cached --check
```

### 114. WIN

```powershell
git diff --cached --stat
```

### 115. WIN

```powershell
git commit -m "perf: split Qwen CPU computation and verify CPU/NPU scheduling on RK3576"
```

### 116. WIN

```powershell
git push -u origin codex/rk3576-compute-split
```

### 117. WIN

```powershell
git status --short --branch
```

### 118. WIN

```powershell
git rev-parse --short HEAD
```
