# gate/up 调度实验命令记录

[报告与复现入口](gate-timeline-rk3576.md)。按实际调用次序，含探查、首次编译告警、重试和校验。入口是隔离工作树的 Windows PowerShell；SSH 目标为实际运行环境，scp 标出传输方向。脚本内每次基准子进程的 argv 保存在结果 JSONL，私有 tracefs 操作见采集脚本。

### 1. WIN

```powershell
Get-Content -Encoding utf8 C:/Users/ADMIN/.codex/plugins/cache/openai-bundled/visualize/1.0.130/skills/visualize/SKILL.md
```

### 2. WIN

```powershell
git status --short --branch
```

### 3. WIN

```powershell
git log -4 --oneline
```

### 4. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=5 rk3576 'uname -r; ls /sys/kernel/tracing/events; ls /sys/kernel/debug/tracing/events; ls /userdata/ai-infra/research/ttft-dec07'
```

### 5. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'command -v aarch64-linux-gnu-g++'
```

### 6. WIN

```powershell
git status --short --branch
```

### 7. WIN

```powershell
git log -5 --oneline
```

### 8. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'ls /sys/kernel/tracing/events; ls /sys/kernel/debug/tracing/events; ls /userdata/ai-infra/research/ttft-dec07 | head'
```

### 9. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 vm-ai 'command -v aarch64-linux-gnu-g++'
```

### 10. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 318 -First 94
```

### 11. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.hpp | Select-Object -First 118
```

### 12. WIN → BOARD

```powershell
ssh rk3576 'grep -E "rknpu.*(job|irq|subcore)" /sys/kernel/debug/tracing/available_filter_functions | head -100; grep -i npu /proc/interrupts; ls /sys/kernel/debug/tracing/instances; cat /sys/kernel/debug/tracing/current_tracer; cat /sys/kernel/debug/tracing/trace_clock; cat /sys/kernel/debug/tracing/available_tracers'
```

### 13. WIN

```powershell
rg -n 'async|wait|fence|perf|run\(' third_party/rknn/include/rknn_matmul_api.h
```

### 14. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 115 -First 70
```

### 15. WIN

```powershell
rg -n 'tiles\(|Gate|Up|tile' research/direct-matmul-dec06/cpp/model.hpp
```

### 16. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/Makefile
```

### 17. WIN

```powershell
git branch --list
```

### 18. WIN

```powershell
git worktree list
```

### 19. WIN

```powershell
git log -5 --oneline exp/cpu-npu-overlap
```

### 20. WIN

```powershell
git -C "F:/ToolsForFuture/AI Infra" status --short --branch
```

### 21. WIN → BOARD

```powershell
ssh rk3576 'ls -lt /userdata/ai-infra/research | head -20; ps -eo pid,comm,pcpu --sort=-pcpu | head'
```

### 22. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/model.hpp | Select-Object -Skip 19 -First 88
```

### 23. WIN

```powershell
git show --stat exp/cpu-npu-overlap
```

### 24. WIN

```powershell
git -C "F:/ToolsForFuture/AI Infra" diff --stat
```

### 25. WIN

```powershell
git ls-tree -r --name-only exp/cpu-npu-overlap | Select-String 'overlap|timeline'
```

### 26. WIN → BOARD

```powershell
ssh rk3576 'ps -p 1140 -o args=; cat /sys/kernel/debug/tracing/events/irq/irq_handler_entry/format | head -25; df -h /userdata; ls /sys/kernel/debug/tracing/instances'
```

### 27. WIN

```powershell
python -c "import matplotlib; print(matplotlib.__version__)"
```

### 28. WIN

```powershell
git show exp/cpu-npu-overlap:results/exp-20261207-cpu-npu-overlap.json
```

### 29. WIN → BOARD

```powershell
ssh rk3576 'ls /sys/kernel/debug/tracing/instances; cat /sys/kernel/debug/tracing/trace_clock; grep -i rknpu /sys/kernel/debug/tracing/available_filter_functions | head -90'
```

### 30. WIN

```powershell
rg -n 'accumulate|calls\+|\+\+calls' research/direct-matmul-dec06/cpp/matmul.cpp
```

### 31. WIN

```powershell
git switch -c codex/rk3576-overlap-timeline
```

### 32. WIN → BOARD

```powershell
ssh rk3576 'ls /sys/kernel/debug/tracing/instances; test ! -e /userdata/ai-infra/research/overlap-timeline-dec07 && mkdir /userdata/ai-infra/research/overlap-timeline-dec07'
```

### 33. WIN → VM

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra && mkdir -p research/overlap-timeline-dec07/tools research/overlap-timeline-dec07/research/direct-matmul-dec06/cpp'
```

### 34. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 209 -First 118
```

### 35. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -First 15
```

### 36. WIN

```powershell
Get-Content tools/ttft_check_logits.py
```

### 37. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/pool.hpp
```

### 38. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/*.cpp research/direct-matmul-dec06/cpp/*.hpp research/direct-matmul-dec06/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/overlap-timeline-dec07/research/direct-matmul-dec06/cpp/"
```

### 39. WIN → VM

```powershell
scp tools/ttft_phase.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/overlap-timeline-dec07/tools/"
```

### 40. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/overlap-timeline-dec07 && make -C research/direct-matmul-dec06/cpp/ RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/overlap-timeline-dec07/qwen-probe'
```

### 41. WIN → BOARD

```powershell
ssh rk3576 'p=/sys/kernel/debug/tracing/instances/qwen_probe_check_$$; mkdir "$p" && ls "$p" && rmdir "$p"'
```

### 42. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 369 -First 55
```

### 43. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/prefill_trace.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/overlap-timeline-dec07/research/direct-matmul-dec06/cpp/"
```

### 44. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/overlap-timeline-dec07 && make -C research/direct-matmul-dec06/cpp/ RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/overlap-timeline-dec07/qwen-probe'
```

### 45. WIN → BOARD

```powershell
scp tools/gate_probe_board.py rk3576:/userdata/ai-infra/research/overlap-timeline-dec07/
```

### 46. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && python3 gate_probe_board.py trace --out gate30 && python3 -u gate_probe_board.py bench --rounds 8 --out short.jsonl && python3 -u gate_probe_board.py bench --long --rounds 4 --out long.jsonl'
```

### 47. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && ls -lh gate30*.gz short.jsonl'
```

### 48. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && zcat gate30-overlap.trace.gz | grep -A45 "tracing_mark_write: prep_gate" | head -49'
```

### 49. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && zcat gate30-overlap.trace.gz | head -24'
```

### 50. WIN

```powershell
New-Item -ItemType Directory -Force results/gate-timeline-dec07 | Select-Object -ExpandProperty FullName
```

### 51. BOARD → WIN

```powershell
scp "rk3576:/userdata/ai-infra/research/overlap-timeline-dec07/gate30-*.trace.gz" results/gate-timeline-dec07/
```

### 52. WIN

```powershell
python -c "import matplotlib.font_manager as f; print([i.name for i in f.fontManager.ttflist if i.name in ('Microsoft YaHei','SimHei','Noto Sans CJK SC')][:8])"
```

### 53. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l short.jsonl'
```

### 54. WIN

```powershell
python tools/gate_timeline.py results/gate-timeline-dec07
```

### 55. WIN

```powershell
Get-ChildItem results/gate-timeline-dec07
```

### 56. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l short.jsonl'
```

### 57. WIN

```powershell
python tools/gate_timeline.py results/gate-timeline-dec07
```

### 58. WIN → BOARD

```powershell
scp tools/gate_probe_board.py tools/ttft_check_logits.py results/ttft-dec07-logits.jsonl rk3576:/userdata/ai-infra/research/overlap-timeline-dec07/
```

### 59. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/overlap-timeline-dec07/qwen-probe research/direct-matmul-dec06/cpp/build-local/qwen-overlap-probe
```

### 60. WIN

```powershell
git status --short
```

### 61. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l short.jsonl long.jsonl'
```

### 62. WIN → BOARD

```powershell
ssh rk3576 'cat /sys/devices/system/cpu/cpufreq/policy*/affected_cpus; cat /sys/devices/system/cpu/cpufreq/policy*/cpuinfo_max_freq; cat /sys/class/devfreq/27700000.npu/governor'
```

### 63. WIN

```powershell
Get-FileHash research/direct-matmul-dec06/cpp/build-local/qwen-overlap-probe
```

### 64. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && sha256sum qwen-probe'
```

### 65. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l short.jsonl long.jsonl'
```

### 66. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/overlap-timeline-dec07/short.jsonl results/gate-timeline-dec07/
```

### 67. WIN

```powershell
@'
import json,sys,statistics as st
for name in sys.argv[1:]:
    rows=list(map(json.loads,open(name,encoding="utf8"))); m=len(set(x["trial"] for x in rows))
    assert len(rows)==4*m
    for mode in ("off","serial","overlap","reuse"):
        lookup={(x["trial"],x["mode"]):x["ttft_ms"] for x in rows}
        v=[lookup[i,mode] for i in range(m)]
        d=[lookup[i,mode]-lookup[i,"serial"] for i in range(m)]
        print(name,mode,"n",m,"median/min/max",*[round(f(v),2) for f in (st.median,min,max)],"paired delta/wins",round(st.median(d),2),sum(t<0 for t in d))
'@ | python - results/gate-timeline-dec07/short.jsonl
```

### 68. WIN

```powershell
Get-Content results/gate-timeline-dec07/short.jsonl | ForEach-Object { $r = $_ | ConvertFrom-Json; [PSCustomObject]@{Run=$r.trial; Mode=$r.mode; TTFT=[math]::Round($r.ttft_ms,2)} } | Format-Table -AutoSize
```

### 69. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l long.jsonl'
```

### 70. WIN

```powershell
git diff --stat
```

### 71. WIN

```powershell
python -m py_compile tools/gate_timeline.py tools/gate_probe_board.py
```

### 72. WIN

```powershell
python tools/gate_timeline.py results/gate-timeline-dec07
```

### 73. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l long.jsonl'
```

### 74. WIN

```powershell
rg -n '12 月 7 日同输入' README.md
```

### 75. WIN

```powershell
git check-ignore -v results/gate-timeline-dec07/gate30-overlap.trace.gz results/gate-timeline-dec07/prefill.png
```

### 76. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 123 -First 57
```

### 77. WIN

```powershell
git diff --check
```

### 78. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l long.jsonl'
```

### 79. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l long.jsonl'
```

### 80. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && python3 gate_probe_board.py verify --reference ttft-dec07-logits.jsonl --out logits.jsonl'
```

### 81. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/overlap-timeline-dec07/long.jsonl results/gate-timeline-dec07/
```

### 82. WIN

```powershell
@'
import json,sys,statistics as st
for name in sys.argv[1:]:
    rows=list(map(json.loads,open(name,encoding="utf8"))); m=len(set(x["trial"] for x in rows))
    assert len(rows)==4*m
    for mode in ("off","serial","overlap","reuse"):
        lookup={(x["trial"],x["mode"]):x["ttft_ms"] for x in rows}
        v=[lookup[i,mode] for i in range(m)]
        d=[lookup[i,mode]-lookup[i,"serial"] for i in range(m)]
        print(name,mode,"n",m,"median/min/max",*[round(f(v),2) for f in (st.median,min,max)],"paired delta/wins",round(st.median(d),2),sum(t<0 for t in d))
'@ | python - results/gate-timeline-dec07/long.jsonl
```

### 83. WIN → VM

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/overlap-timeline-dec07 && sha256sum research/direct-matmul-dec06/cpp/qwen-run'
```

### 84. WIN

```powershell
git status --short --branch
```

### 85. WIN

```powershell
git ls-remote --heads origin exp/cpu-npu-overlap
```

### 86. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l logits.jsonl'
```

### 87. WIN

```powershell
git status --short --branch
```

### 88. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l logits.jsonl'
```

### 89. WIN

```powershell
git diff --check
```

### 90. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/overlap-timeline-dec07 && wc -l logits.jsonl'
```

### 91. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/overlap-timeline-dec07/logits.jsonl results/gate-timeline-dec07/
```

### 92. WIN

```powershell
@'
from pathlib import Path
import json,re
d=Path("docs/gate-timeline-rk3576.md")
assert all((d.parent/u).exists() for u in re.findall(r"\]\(([^)]+)\)",d.read_text(encoding="utf8")) if not u.startswith("https:"))
for f,n in [("short",32),("long",16),("logits",12)]:
    rows=list(map(json.loads,(Path("results/gate-timeline-dec07")/(f+".jsonl")).read_text().splitlines()))
    assert len(rows)==n and len(set((r["mode"],r.get("trial",r.get("case"))) for r in rows))==n
print("links and 60 board records verified")
'@ | python -
```

### 93. WIN

```powershell
git add -- README.md docs/gate-timeline-rk3576.md docs/gate-timeline-commands.md research/direct-matmul-dec06/cpp/Makefile research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/matmul.hpp research/direct-matmul-dec06/cpp/gate_pipeline.hpp research/direct-matmul-dec06/cpp/prefill_trace.hpp results/gate-timeline-dec07 tools/gate_probe_board.py tools/gate_timeline.py
```

### 94. WIN

```powershell
git diff --cached --check
```

### 95. WIN

```powershell
git diff --cached --stat
```

### 96. WIN

```powershell
git commit -m "perf: measure gate/up CPU preparation against RKNPU job timelines"
```

### 97. WIN

```powershell
git push -u origin codex/rk3576-overlap-timeline
```

### 98. WIN

```powershell
git status --short --branch
```

### 99. WIN

```powershell
git rev-parse --short HEAD
```
