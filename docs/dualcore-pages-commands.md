# RK3576 双核及页搬运命令记录

见[结论、环境、执行开关](dualcore-pages-rk3576.md)。入口 Windows PowerShell；按实际调用顺序列出 SSH 的目的环境、跨设备传输、重试及 Git 校验。每次板上模型子进程由 dualcore_board.py 按 JSONL 中的模式、相同 ID、步数调用。性能测试不与页审计/正确性复核混跑。

### 1. WIN

```powershell
git status --short --branch
```

### 2. WIN

```powershell
git worktree list
```

### 3. WIN

```powershell
git log -4 --oneline
```

### 4. WIN

```powershell
rg -n -i 'core_mask|multicore|multi.core|双核|核掩码' third_party/rknn/include research/direct-matmul-dec06/cpp docs | Select-Object -First 80
```

### 5. WIN → BOARD

```powershell
ssh -o ConnectTimeout=5 rk3576 'uname -a; getconf PAGESIZE; ls -d /sys/devices/system/node/node*; cat /sys/kernel/debug/rknpu/load; cat /proc/meminfo | grep -E "MemAvailable|Cma|Huge"; cat /proc/interrupts | grep npu; ls /userdata/ai-infra/research'
```

### 6. WIN → VM

```powershell
ssh -o ConnectTimeout=5 vm-ai 'command -v aarch64-linux-gnu-g++'
```

### 7. WIN

```powershell
Get-Content -Encoding utf8 third_party/rknn/include/rknn_matmul_api.h | Select-Object -Skip 444 -First 20
```

### 8. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/gate_pipeline.hpp
```

### 9. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -First 223
```

### 10. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 252 -First 56
```

### 11. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 400 -First 117
```

### 12. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp -Tail 106
```

### 13. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.hpp
```

### 14. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 45 -First 57
```

### 15. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 240 -First 36
```

### 16. WIN

```powershell
Get-Content -Encoding utf8 tools/ttft_phase.hpp
```

### 17. WIN → BOARD

```powershell
ssh rk3576 'ls /sys/kernel/debug/rknpu; ls /sys/kernel/debug/dma_buf; cat /proc/self/smaps_rollup | head; ls /proc/self/numa_maps /proc/self/pagemap; ls /sys/kernel/mm/transparent_hugepage; ls /sys/devices/system/cpu/cpufreq'
```

### 18. WIN

```powershell
rg -n 'kernel_size|size_with_stride|typedef struct _rknn_tensor_mem' third_party/rknn/include/rknn_api.h
```

### 19. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 307 -First 34
```

### 20. WIN

```powershell
Get-Content -Encoding utf8 tools/ttft_phase.hpp
```

### 21. WIN → BOARD

```powershell
ssh rk3576 'ls /sys/kernel/debug/rknpu; ls /sys/kernel/debug/dma_buf; cat /proc/self/smaps_rollup | head; ls /proc/self/numa_maps /proc/self/pagemap; ls /sys/kernel/mm/transparent_hugepage'
```

### 22. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/main.cpp | Select-Object -Skip 108 -First 55
```

### 23. WIN

```powershell
git log -1 --oneline main
```

### 24. WIN

```powershell
git switch -c codex/rk3576-dualcore-pages
```

### 25. WIN → BOARD

```powershell
ssh rk3576 'mkdir /userdata/ai-infra/research/dualcore-pages-dec07'
```

### 26. WIN → VM

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra && mkdir -p research/dualcore-pages-dec07/tools research/dualcore-pages-dec07/research/direct-matmul-dec06/cpp'
```

### 27. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/probes/mm_sweep.cpp -TotalCount 84
```

### 28. WIN

```powershell
rg --files research/direct-matmul-dec06/cpp/probes
```

### 29. WIN

```powershell
rg -n 'typedef.*matmul_ctx|typedef enum _rknn_core_mask' third_party/rknn/include
```

### 30. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/probes/mm_bench.cpp -TotalCount 83
```

### 31. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/probes/core_mask.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/dualcore-pages-dec07/"
```

### 32. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/dualcore-pages-dec07 && aarch64-linux-gnu-g++ -O2 core_mask.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o core_mask && scp core_mask root@192.168.31.153:/userdata/ai-infra/research/dualcore-pages-dec07/'
```

### 33. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && grep npu /proc/interrupts && ./core_mask && grep npu /proc/interrupts'
```

### 34. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/*.cpp research/direct-matmul-dec06/cpp/*.hpp research/direct-matmul-dec06/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/dualcore-pages-dec07/research/direct-matmul-dec06/cpp/"
```

### 35. WIN → VM

```powershell
scp tools/ttft_phase.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/dualcore-pages-dec07/tools/"
```

### 36. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/dualcore-pages-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/dualcore-pages-dec07/qwen-dual'
```

### 37. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/decoder.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/dualcore-pages-dec07/research/direct-matmul-dec06/cpp/"
```

### 38. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/dualcore-pages-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/dualcore-pages-dec07/qwen-dual'
```

### 39. WIN → BOARD

```powershell
scp tools/dualcore_board.py tools/ttft_check_logits.py results/ttft-dec07-logits.jsonl rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/
```

### 40. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && python3 dualcore_board.py pages --out pages.jsonl && python3 dualcore_board.py trace --modes serial:1,dual:2 --out trace && python3 -u dualcore_board.py bench --rounds 6 --out short.jsonl && python3 -u dualcore_board.py bench --long --modes off:1,serial:1,dual:1,dual:2,dual:4 --rounds 3 --steps 2 --out long.jsonl && python3 dualcore_board.py verify --modes dual:1,dual:2,dual:4 --out checks.jsonl'
```

### 41. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && ls -lh'
```

### 42. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && cat pages.jsonl'
```

### 43. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && zcat trace-dual_2.gz | grep -A22 'tracing_mark_write: pair' | head -23'
```

### 44. WIN

```powershell
New-Item -ItemType Directory -Force results/dualcore-pages-dec07 | Select-Object FullName
```

### 45. BOARD → WIN

```powershell
scp "rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/trace-*.gz" rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/pages.jsonl results/dualcore-pages-dec07/
```

### 46. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/qwen-dual research/direct-matmul-dec06/cpp/build-local/qwen-dual
```

### 47. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/core_mask research/direct-matmul-dec06/cpp/build-local/core-mask-probe
```

### 48. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && zcat trace-dual_2.gz | grep -A25 "tracing_mark_write: pair" | head -27'
```

### 49. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && zcat trace-dual_2.gz | grep -A28 "tracing_mark_write: vocab_head" | head -29'
```

### 50. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l short.jsonl'
```

### 51. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 339 -First 72
```

### 52. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 251 -First 51
```

### 53. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/main.cpp | Select-Object -Skip 144 -First 23
```

### 54. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && python3 -c "import json; print([(r[\"mode\"],round(r[\"ttft_ms\"]),round(r[\"head_ms\"],1),round(r[\"after_first_ms\"],1)) for r in map(json.loads,open(\"short.jsonl\"))])"'
```

### 55. WIN

```powershell
rg -n 'activation_scale|inline int8_t code|QWEN_PROFILE' research/direct-matmul-dec06/cpp/{model.hpp,decoder.cpp}
```

### 56. WIN

```powershell
rg -n 'size_t\(padded\)|prepare\(const|backend.pin\(b.id' research/direct-matmul-dec06/cpp/matmul.cpp
```

### 57. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/matmul.hpp research/direct-matmul-dec06/cpp/decoder.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/dualcore-pages-dec07/research/direct-matmul-dec06/cpp/"
```

### 58. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/dualcore-pages-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/dualcore-pages-dec07/qwen-tuned'
```

### 59. WIN → BOARD

```powershell
scp tools/dualcore_board.py rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/
```

### 60. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l short.jsonl'
```

### 61. WIN

```powershell
python tools/dualcore_analysis.py results/dualcore-pages-dec07
```

### 62. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l short.jsonl long.jsonl'
```

### 63. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/qwen-tuned research/direct-matmul-dec06/cpp/build-local/qwen-tuned
```

### 64. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/short.jsonl results/dualcore-pages-dec07/short-bench.jsonl
```

### 65. WIN

```powershell
python tools/dualcore_analysis.py results/dualcore-pages-dec07
```

### 66. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l long.jsonl'
```

### 67. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && timeout 300 sh -c "until test -f checks.jsonl && test \$(wc -l < checks.jsonl) -eq 12; do sleep 2; done" && python3 -u dualcore_board.py bench --exe ./qwen-tuned --modes off:1,hybrid:1,hybrid:1:1,dual:1:1 --steps 6 --rounds 4 --out tuned.jsonl && python3 dualcore_board.py verify --exe ./qwen-tuned --modes hybrid:1,hybrid:1:1,dual:1:1 --out tuned-checks.jsonl'
```

### 68. WIN

```powershell
rg -n 'w4|CPU|prefill|时空图' README.md | Select-Object -First 15
```

### 69. WIN

```powershell
git diff --check
```

### 70. WIN

```powershell
python -m py_compile tools/dualcore_board.py tools/dualcore_analysis.py
```

### 71. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l long.jsonl'
```

### 72. WIN

```powershell
Get-FileHash research/direct-matmul-dec06/cpp/build-local/qwen-tuned | Select-Object -ExpandProperty Hash
```

### 73. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/page_probe.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/dualcore-pages-dec07/research/direct-matmul-dec06/cpp/"
```

### 74. WIN → BOARD

```powershell
scp tools/dualcore_board.py rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/
```

### 75. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/dualcore-pages-dec07 && make CROSS="aarch64-linux-gnu-g++ -DQWEN_COPY_AUDIT" -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/dualcore-pages-dec07/qwen-page-audit'
```

### 76. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l long.jsonl'
```

### 77. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l long.jsonl checks.jsonl'
```

### 78. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/long.jsonl results/dualcore-pages-dec07/long-bench.jsonl
```

### 79. WIN

```powershell
python tools/dualcore_analysis.py results/dualcore-pages-dec07 | Select-String -Pattern 'long-bench' -Context 0,65
```

### 80. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && sha256sum qwen-dual qwen-tuned qwen-page-audit'
```

### 81. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l checks.jsonl'
```

### 82. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/qwen-page-audit research/direct-matmul-dec06/cpp/build-local/qwen-page-audit
```

### 83. WIN

```powershell
git diff --stat
```

### 84. WIN

```powershell
git status --short --branch
```

### 85. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && timeout 360 sh -c "until test -f tuned-checks.jsonl && test \$(wc -l < tuned-checks.jsonl) -eq 12; do sleep 2; done" && python3 dualcore_board.py pages --exe ./qwen-page-audit --modes dual:2,dual:4 --out worker-pages.jsonl && python3 -u dualcore_board.py bench --exe ./qwen-tuned --modes off:1,hybrid:1,hybrid:1:1 --long --steps 4 --rounds 3 --out tuned-long.jsonl'
```

### 86. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l checks.jsonl tuned.jsonl'
```

### 87. WIN

```powershell
git diff -- research/direct-matmul-dec06/cpp/decoder.cpp
```

### 88. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 416 -First 107
```

### 89. WIN

```powershell
rg -n 'activation_scale|int8_t code\(' research/direct-matmul-dec06/cpp/model.hpp
```

### 90. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/checks.jsonl results/dualcore-pages-dec07/
```

### 91. WIN

```powershell
Get-Content -Encoding utf8 tools/ttft_check_logits.py -TotalCount 27
```

### 92. WIN

```powershell
git status --short --branch
```

### 93. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned.jsonl'
```

### 94. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/tuned.jsonl results/dualcore-pages-dec07/tuned-bench.jsonl
```

### 95. WIN

```powershell
python tools/dualcore_analysis.py results/dualcore-pages-dec07 | Select-String -Pattern 'tuned-bench' -Context 0,56
```

### 96. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned-checks.jsonl'
```

### 97. WIN

```powershell
git diff --check
```

### 98. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned-checks.jsonl'
```

### 99. WIN

```powershell
Get-Content -Encoding utf8 results/dualcore-pages-dec07/checks.jsonl -TotalCount 1
```

### 100. WIN

```powershell
git branch --show-current
```

### 101. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned-checks.jsonl'
```

### 102. WIN

```powershell
Get-Content -Encoding utf8 results/dualcore-pages-dec07/tuned-bench.jsonl -TotalCount 1 | ConvertFrom-Json | Select-Object mode,generated,steps,calls
```

### 103. WIN

```powershell
git diff --numstat
```

### 104. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && ls -lt | head -8'
```

### 105. WIN

```powershell
git remote get-url origin
```

### 106. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned-checks.jsonl worker-pages.jsonl'
```

### 107. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l worker-pages.jsonl tuned-long.jsonl'
```

### 108. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/tuned-checks.jsonl results/dualcore-pages-dec07/
```

### 109. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/worker-pages.jsonl results/dualcore-pages-dec07/
```

### 110. WIN

```powershell
Get-Content -Encoding utf8 results/dualcore-pages-dec07/worker-pages.jsonl | ForEach-Object { $row = $_ | ConvertFrom-Json; $row.mode; $row.workers | ForEach-Object { $_ -join ',' } }
```

### 111. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l worker-pages.jsonl tuned-long.jsonl'
```

### 112. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/worker-pages.jsonl results/dualcore-pages-dec07/
```

### 113. WIN

```powershell
Get-Content -Encoding utf8 results/dualcore-pages-dec07/worker-pages.jsonl | ForEach-Object { $row = $_ | ConvertFrom-Json; $row.mode; $row.workers | ForEach-Object { $_ -join ',' } }
```

### 114. WIN

```powershell
Get-Content -Encoding utf8 results/dualcore-pages-dec07/tuned-checks.jsonl | Measure-Object -Line
```

### 115. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned-long.jsonl'
```

### 116. WIN

```powershell
Get-Content -Encoding utf8 results/dualcore-pages-dec07/pages.jsonl -TotalCount 1 | ConvertFrom-Json | Select-Object ttft_ms,generated,calls
```

### 117. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned-long.jsonl'
```

### 118. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/dualcore-pages-dec07 && wc -l tuned-long.jsonl'
```

### 119. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/dualcore-pages-dec07/tuned-long.jsonl results/dualcore-pages-dec07/tuned-long-bench.jsonl
```

### 120. WIN

```powershell
python tools/dualcore_analysis.py results/dualcore-pages-dec07 | Select-String -Pattern 'tuned-long-bench' -Context 0,44
```

### 121. WIN

```powershell
@'
import json,re
from pathlib import Path
doc=Path("docs/dualcore-pages-rk3576.md")
for target in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
    assert (doc.parent/target).exists(),target
root=Path("results/dualcore-pages-dec07")
for file,n in [("short-bench",36),("long-bench",15),("tuned-bench",16),("tuned-long-bench",9),("checks",12),("tuned-checks",12),("worker-pages",2),("pages",1)]:
    rows=list(map(json.loads,(root/(file+".jsonl")).read_text().splitlines())); assert len(rows)==n,file
    if "bench" in file:
        assert len(set((row["trial"],row["mode"]) for row in rows))==n
        assert len(set(tuple(row["generated"]) for row in rows))==1
    if file=="worker-pages":
        for row in rows:
            for stage,num in [("gather",286),("scatter",14)]:
                groups=[w for w in row["workers"] if w[0]==stage]
                assert sorted(j for w in groups for j in range(int(w[3]),int(w[4])+1))==list(range(num))
print("Verified report links, trial counts, token IDs and page ownership.")
'@ | python -
```

### 122. WIN

```powershell
git add -- README.md docs/dualcore-pages-rk3576.md docs/dualcore-pages-commands.md research/direct-matmul-dec06/cpp/Makefile research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/matmul.hpp research/direct-matmul-dec06/cpp/page_probe.hpp research/direct-matmul-dec06/cpp/probes/core_mask.cpp results/dualcore-pages-dec07 tools/dualcore_analysis.py tools/dualcore_board.py
```

### 123. WIN

```powershell
git diff --cached --check
```

### 124. WIN

```powershell
git diff --cached --stat
```

### 125. WIN

```powershell
git commit -m "perf: schedule Qwen GEMVs on both RK3576 cores and measure page transfers"
```

### 126. WIN

```powershell
git push -u origin codex/rk3576-dualcore-pages
```

### 127. WIN

```powershell
git status --short --branch
```

### 128. WIN

```powershell
git rev-parse --short HEAD
```
