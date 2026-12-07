# 分阶段对照：终端命令日志

按执行顺序记录。WIN 为 PowerShell 发起端；SSH 引号内在 VM 或 BOARD 执行；scp 标注两端。绘图和统计在 WIN 完成。采集器启动的每个测试进程，其 argv、环境覆盖项、PID 在对应 results JSONL 中；校验子进程见 verify 脚本。独立目录首次用 mkdir 创建，输出 x 模式防覆盖。复跑请换输出文件名。

### 1. WIN

```powershell
git status --short --branch
```

### 2. WIN

```powershell
git log -3 --oneline
```

### 3. WIN ↔ BOARD

```powershell
ssh -o ConnectTimeout=5 rk3576 'ls /userdata/ai-infra/research; ls /userdata/ai-infra/research/ttft-dec07; ls /userdata/ai-infra/research/qwen-compute-dec07; ls /userdata/ai-infra/models'
```

### 4. WIN ↔ VM

```powershell
ssh -o ConnectTimeout=5 vm-ai 'command -v aarch64-linux-gnu-g++'
```

### 5. WIN

```powershell
Get-Content tools/ttft_board.py
```

### 6. WIN

```powershell
Get-Content tools/ttft_phase.hpp
```

### 7. WIN

```powershell
rg -n 'ttft_phase|rkllm_run|callback|first_token|decode|--ids|warmup|sampler|token_id' src/cpp/llm_bench.cpp
```

### 8. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp -Encoding utf8 | Select-Object -Skip 318 -First 53
```

### 9. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/main.cpp -Encoding utf8 | Select-Object -Skip 99 -First 71
```

### 10. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp -Encoding utf8 | Select-Object -Skip 108 -First 57
```

### 11. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp -Encoding utf8 | Select-Object -Skip 355 -First 90
```

### 12. WIN

```powershell
Get-Content tools/dualcore_analysis.py -TotalCount 64
```

### 13. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp -Encoding utf8 | Select-Object -Skip 523 -First 53
```

### 14. WIN

```powershell
Get-Content tools/ttft_check_logits.py -TotalCount 35
```

### 15. WIN

```powershell
Get-Content tools/compute_split_board.py
```

### 16. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp
```

### 17. WIN

```powershell
Get-Content tools/ttft_board.py
```

### 18. WIN

```powershell
rg -n 'ttft_phase|generated|PROFILE|--steps' research/direct-matmul-dec06/cpp/main.cpp
```

### 19. WIN

```powershell
rg -n -C 6 'ttft_phase|on_result|sampler.start' src/cpp/llm_bench.cpp
```

### 20. WIN

```powershell
Get-Content tools/compute_split_trace.py
```

### 21. WIN

```powershell
Get-Content tools/dualcore_board.py
```

### 22. WIN

```powershell
rg -n 'aarch64-linux-gnu-g\+\+|cmake .*OPENMP|CMakeLists' docs -g '*compute*' -g '*ttft*'
```

### 23. WIN

```powershell
Get-Content tools/ttft_phase.hpp
```

### 24. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/main.cpp | Select-Object -Skip 84 -First 76
```

### 25. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp | Select-Object -Skip 321 -First 34
```

### 26. WIN

```powershell
git switch -c codex/rk3576-stage-compare
```

### 27. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/Makefile
```

### 28. WIN

```powershell
rg -n -C 2 'void start|void stop|set_phase\(' src/cpp/llm_bench.cpp
```

### 29. WIN

```powershell
rg -n 'WAITING|token_id|perf' third_party/rkllm/include/rkllm.h
```

### 30. WIN ↔ VM

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra && mkdir research/stage-compare-dec07 && mkdir -p research/stage-compare-dec07/research/direct-matmul-dec06 research/stage-compare-dec07/src/cpp research/stage-compare-dec07/tools'
```

### 31. WIN ↔ BOARD

```powershell
ssh rk3576 'mkdir /userdata/ai-infra/research/stage-compare-dec07'
```

### 32. WIN

```powershell
Get-ChildItem research/direct-matmul-dec06/cpp -Name
```

### 33. WIN

```powershell
tar -czf "$env:TEMP/stage-compare-src.tgz" tools/ttft_phase.hpp src/cpp/llm_bench.cpp -C research/direct-matmul-dec06/cpp Makefile
```

### 34. WIN

```powershell
$sources = git ls-files 'research/direct-matmul-dec06/cpp/*.hpp' 'research/direct-matmul-dec06/cpp/*.cpp' 'research/direct-matmul-dec06/cpp/Makefile'; tar -czf "$env:TEMP/stage-compare-src.tgz" tools/ttft_phase.hpp src/cpp/llm_bench.cpp $sources
```

### 35. WIN ↔ VM

```powershell
scp "$env:TEMP/stage-compare-src.tgz" vm-ai:stage-compare-src.tgz
```

### 36. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/stage-compare-dec07 && tar xzf ~/stage-compare-src.tgz && aarch64-linux-gnu-g++ -std=c++17 -O2 -pthread src/cpp/llm_bench.cpp -I../../third_party/rkllm/include -L../../third_party/rkllm/lib/aarch64 -lrkllmrt -o stage-rk && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && cp research/direct-matmul-dec06/cpp/qwen-run stage-custom && scp stage-rk stage-custom root@192.168.31.153:/userdata/ai-infra/research/stage-compare-dec07/'
```

### 37. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -First 220
```

### 38. WIN

```powershell
rg -n 'timer|window|窗口|1000 ms|100 ms|100ms' docs -g '*npu*' -g '*ttft*' -g '*dualcore*' | Select-Object -First 25
```

### 39. WIN ↔ BOARD

```powershell
ssh rk3576 'free -m && uname -a && cat /sys/kernel/debug/rknpu/load && df -h /userdata && ls /userdata/ai-infra/research/stage-compare-dec07'
```

### 40. WIN

```powershell
rg -n 'top_k|top_p|max_context|temperature|token_count|token_id' src/cpp/llm_bench.cpp
```

### 41. WIN ↔ BOARD

```powershell
scp tools/stage_compare_board.py tools/ttft_board.py tools/compute_split_board.py tools/ttft_check_logits.py rk3576:/userdata/ai-infra/research/stage-compare-dec07/
```

### 42. WIN ↔ BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/stage-compare-dec07 && python3 stage_compare_board.py --out bench.jsonl && python3 stage_compare_board.py --rounds 1 --lengths 229 --trace --out trace.jsonl'
```

### 43. WIN

```powershell
rg -n -C 3 'attend\(|prof.attn|prof.head|decode_pair|backend.lanes' research/direct-matmul-dec06/cpp/decoder.cpp
```

### 44. WIN

```powershell
Get-Content tools/ttft_check_logits.py
```

### 45. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/prefill_compute.hpp | Select-Object -First 94
```

### 46. WIN ↔ VM

```powershell
scp research/direct-matmul-dec06/cpp/decoder.cpp vm-ai:stage-compare-decoder.cpp
```

### 47. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/stage-compare-dec07 && cp ~/stage-compare-decoder.cpp research/direct-matmul-dec06/cpp/decoder.cpp && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && cp research/direct-matmul-dec06/cpp/qwen-run stage-opt && scp stage-opt root@192.168.31.153:/userdata/ai-infra/research/stage-compare-dec07/'
```

### 48. WIN

```powershell
Get-Command python | Select-Object -ExpandProperty Source
```

### 49. WIN

```powershell
python -c "import matplotlib; print(matplotlib.__version__)"
```

### 50. WIN ↔ BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/stage-compare-dec07 && python3 stage_compare_board.py --names rk,custom,opt --out final.jsonl && python3 stage_compare_board.py --names opt --lengths 229 --rounds 1 --trace --out opt-trace.jsonl && env QWEN_COMPUTE_THREADS=4 QWEN_LANES=hybrid QWEN_PAGE_THREADS=1 QWEN_PAIR_PIPE=0 OMP_PROC_BIND=close OMP_PLACES="{4},{5},{6},{7}" OMP_DYNAMIC=FALSE python3 ttft_check_logits.py --baseline ./stage-custom --candidate ./stage-opt > checks.jsonl'
```

### 51. WIN ↔ BOARD

```powershell
scp 'rk3576:/userdata/ai-infra/research/stage-compare-dec07/trace*' rk3576:/userdata/ai-infra/research/stage-compare-dec07/bench.jsonl results/stage-compare-dec07/
```

### 52. WIN

```powershell
python -c "import gzip,glob,itertools; f=gzip.open(glob.glob('results/stage-compare*/trace*-rk*gz')[0],'rt'); print(''.join(itertools.islice(f,38)))"
```

### 53. WIN

```powershell
python -c "import gzip,glob,itertools; f=gzip.open(glob.glob('results/stage-compare*/trace*-rk*gz')[0],'rt'); print(''.join(itertools.islice((x for x in f if 'rknpu_' in x),16)))"
```

### 54. WIN

```powershell
rg -n 'stage|compute-split' README.md
```

### 55. WIN ↔ BOARD

```powershell
scp rk3576:/userdata/ai-infra/research/stage-compare-dec07/final.jsonl 'rk3576:/userdata/ai-infra/research/stage-compare-dec07/opt-trace*' results/stage-compare-dec07/
```

### 56. WIN

```powershell
python tools/stage_compare_analysis.py results/stage-compare-dec07
```

### 57. WIN

```powershell
python -c "import json; j=json.load(open('results/stage-compare-dec07/summary.json')); print(*[(k, [round(x['median'],2) for x in (s[i] for i in ['launch_ms','hwm_mib','Load_ms','Prefill_ms','tpot_ms','Load_cpu','Prefill_cpu','Decode_cpu','Load_rss','Prefill_rss','Decode_rss','Load_npu0','Load_npu1','Prefill_npu0','Prefill_npu1','Decode_npu0','Decode_npu1','Prefill_sectors','Decode_sectors'])]) for k,s in j['bench'].items()],sep='\n'); print(*[(k,[(p,round(v['parallel_pct'],1),v['submits_irq0_irq1'],[round(f,2) for f in v['cpu_by_core']]) for p,v in s.items()]) for k,s in j['trace'].items()],sep='\n')"
```

### 58. WIN

```powershell
rg -n -C 5 'decode_pair|void Linear::paired|bool decode' research/direct-matmul-dec06/cpp/matmul.cpp
```

### 59. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 417 -First 70
```

### 60. WIN ↔ BOARD

```powershell
scp tools/stage_compare_board.py rk3576:/userdata/ai-infra/research/stage-compare-dec07/
```

### 61. WIN ↔ BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/stage-compare-dec07 && python3 stage_compare_board.py --names opt,optpair --out pair.jsonl && python3 stage_compare_board.py --names optpair --lengths 229 --rounds 1 --trace --out pair-trace.jsonl'
```

### 62. WIN

```powershell
Get-Content docs/compute-split-rk3576.md | Select-Object -Last 20
```

### 63. WIN

```powershell
Get-Content .gitignore
```

### 64. WIN ↔ BOARD

```powershell
scp 'rk3576:/userdata/ai-infra/research/stage-compare-dec07/stage-*' research/direct-matmul-dec06/cpp/build-local/
```

### 65. WIN ↔ BOARD

```powershell
scp rk3576:/userdata/ai-infra/research/stage-compare-dec07/checks.jsonl results/stage-compare-dec07/
```

### 66. WIN ↔ BOARD

```powershell
scp tools/stage_compare_verify.py rk3576:/userdata/ai-infra/research/stage-compare-dec07/
```

### 67. WIN ↔ BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/stage-compare-dec07 && python3 stage_compare_verify.py > extended-checks.jsonl'
```

### 68. WIN

```powershell
python -c "import sys,pathlib,statistics as s; sys.path.insert(0,'tools'); import stage_compare_analysis as a; p=pathlib.Path('results/stage-compare-dec07'); rows=a.read(p/'final.jsonl'); print(*[(r['name'],len(r['ids']),r['trial'],round((r['tokens'][0][1]-r['launch'])/1e9,2),[round((y[1]-x[1])/1e6,1) for x,y in zip(r['tokens'],r['tokens'][1:])]) for r in rows],sep='\n'); print([(r['name'],r['tokens'][0][0]) for r in a.read(p/'pair-trace.jsonl')]); print([(r['name'], [sum(a0<=t<a1 for t in z) for z in a.trace_rows(p/'pair-trace.jsonl-optpair-229-0.gz',r)[1]]) for r in a.read(p/'pair-trace.jsonl') for a0,a1 in [(r['tokens'][0][1]/1e3,r['tokens'][-1][1]/1e3)]])"
```

### 69. WIN

```powershell
git remote -v
```

### 70. WIN

```powershell
python -c "import json; j=json.load(open('results/stage-compare-dec07/summary.json')); print(*[(k,{i:tuple(round(v,2) for v in s[i].values()) for i in ['Prefill_ms','tpot_ms','launch_ms','Load_sectors','Load_major','Prefill_major','Decode_major']}) for k,s in j['bench'].items()],sep='\n')"
```

### 71. WIN

```powershell
Get-FileHash research/direct-matmul-dec06/cpp/build-local/stage-* | Format-List Hash,Path
```

### 72. WIN ↔ BOARD

```powershell
scp tools/stage_compare_board.py rk3576:/userdata/ai-infra/research/stage-compare-dec07/
```

### 73. WIN ↔ BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/stage-compare-dec07 && python3 stage_compare_board.py --names custom,opt1,opt --lengths 229 --out warm-ab.jsonl'
```

### 74. WIN

```powershell
python tools/stage_compare_analysis.py results/stage-compare-dec07
```

### 75. WIN

```powershell
Get-Content README.md -TotalCount 26
```

### 76. WIN ↔ BOARD

```powershell
scp rk3576:/userdata/ai-infra/research/stage-compare-dec07/warm-ab.jsonl results/stage-compare-dec07/
```

### 77. WIN

```powershell
python tools/stage_compare_analysis.py results/stage-compare-dec07
```

### 78. WIN

```powershell
python -c "import json,pathlib; p=pathlib.Path('results/stage-compare-dec07'); print([(f.name,len(f.read_text().splitlines())) for f in p.glob('*.jsonl')]); j=json.loads((p/'summary.json').read_text()); print([(k,v['Decode_sectors']['median'],v['Decode_major']['median']) for k,v in j['warm_ab'].items()]); print([(r['inputs'],r['kv'],len(r['generated'])) for l in (p/'extended-checks.jsonl').read_text().splitlines() if (r:=json.loads(l))['exe']=='./stage-custom'])"
```

### 79. WIN

```powershell
python -c "import gzip,re,collections,json,pathlib; p=pathlib.Path('results/stage-compare-dec07'); r=json.loads((p/'trace.jsonl').read_text().splitlines()[0]); a,z=r['marks']['ready'][0]/1e9,r['tokens'][0][1]/1e9; print(collections.Counter(m[1] for l in gzip.open(p/'trace.jsonl-rk-229-0.gz','rt') if (m:=re.search(r'\[(\d+)\]\s+\S+\s+(\d+\.\d+): rknpu_job_schedule',l)) and a<float(m[2])<z))"
```

### 80. WIN

```powershell
git status --short
```

### 81. WIN

```powershell
git add -- README.md docs/stage-compare-rk3576.md docs/stage-compare-commands.md research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/main.cpp src/cpp/llm_bench.cpp tools/ttft_phase.hpp tools/stage_compare_analysis.py tools/stage_compare_board.py tools/stage_compare_verify.py results/stage-compare-dec07
```

### 82. WIN

```powershell
git diff --cached --check
```

### 83. WIN

```powershell
git commit -m "Profile RKLLM against direct Qwen and parallelize decode attention"
```

### 84. WIN

```powershell
git push -u origin codex/rk3576-stage-compare
```

### 85. WIN

```powershell
git status --short --branch
```

VM 与 BOARD 共用产物 SHA-256（Windows 留存件）：

- stage-rk: 0e22733e1a3b934325b2afb228f356baf1cfa1ce23b6fbdda3b62976ed810d9b
- stage-custom: af7cfdc8093909f1d3d20aa259552a5b8a4ead95a7a2e02242f916d09a799df2
- stage-opt: 43fd79144d4ffb7bc536fe576ff34f5d74500ac603c320691dcf939f0ccfc758
