# RK3576 TTFT 实验命令记录（2026-12-07）

[实验目的、版本、结果及最短复现步骤](ttft-rk3576-dec07.md)。下面是开发和采集过程的调用记录，含只读检查、试验中间版、重试及最后的验证与 Git 操作；不应当作要整份顺序重跑的部署脚本。JSONL 的 `argv` 还逐次记录采样器实际启动的板端子进程。

终端入口均为工作树的 Windows PowerShell。`WIN → VM` 和 `WIN → BOARD` 表示由 Windows 发起、命令在 SSH 的目标执行；`scp` 标明传输方向（VM 内再次向开发板传输会另外标记）。Python here-string 的解释器在管道右边标明。

### 1. WIN

```powershell
git status --short --branch
```

### 2. WIN

```powershell
git -C "F:/ToolsForFuture/AI Infra" log -7 --oneline
```

### 3. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'ls -lh /userdata/ai-infra/bin /userdata/ai-infra/models; ls -lt /userdata/ai-infra/research/direct-matmul-dec06/cpp | head -65; for x in perf strace time pidstat vmstat iostat; do command -v $x; done; cat /sys/kernel/debug/rknpu/load; df -h /userdata; free -m'
```

### 4. WIN

```powershell
rg -n 'ttft|TTFT|P10|首 token|首字|预填' docs -g '*.md'
```

### 5. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -First 230
```

### 6. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp | Select-String 'callback|ttft|apply_qwen|token_id|prompt_tokens|max-new|init_ms|RKLLM_RUN_NORMAL' -Context 2,3
```

### 7. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 205 -First 114
```

### 8. WIN

```powershell
rg -n 'warmup|raw|idle|sleep|load_t0|run_t0|first_seen' src/cpp/llm_bench.cpp
```

### 9. WIN

```powershell
rg -n 'template|t_load|sampler.start|PH_PREFILL|PH_LOAD|first_seen|cpu_pct|npu_load' src/cpp/llm_bench.cpp
```

### 10. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/main.cpp | Select-Object -Skip 95 -First 75
```

### 11. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp | Select-Object -Skip 500 -First 77
```

### 12. WIN → BOARD

```powershell
ssh rk3576 'mkdir -p /userdata/ai-infra/research/ttft-dec07'
```

### 13. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && QWEN_PROFILE=1 ../direct-matmul-dec06/cpp/qwen-run generate ../direct-matmul-dec06/cpp/pkg9 --prompt 你好 --steps 1 --out installed.json'
```

### 14. WIN → VM

```powershell
ssh vm-ai 'ls ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp; ls ~/Desktop/AI\ Infra/third_party; ls ~/Desktop/AI\ Infra/third_party/rkllm; df -h /home'
```

### 15. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/pool.hpp
```

### 16. WIN

```powershell
git switch -c perf/rk3576-ttft-profile 4752d23
```

### 17. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/Makefile
```

### 18. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp | Select-Object -Skip 317 -First 35
```

### 19. WIN

```powershell
rg -n 'rkllm.h|#include|int main' src/cpp/llm_bench.cpp | Select-Object -First 30
```

### 20. WIN → VM

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra && mkdir -p research/ttft-dec07/src/cpp research/ttft-dec07/tools research/ttft-dec07/research/direct-matmul-dec06/cpp && ls third_party/rkllm/lib -R'
```

### 21. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/*.cpp research/direct-matmul-dec06/cpp/*.hpp research/direct-matmul-dec06/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/research/direct-matmul-dec06/cpp/"
```

### 22. WIN → VM

```powershell
scp src/cpp/llm_bench.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/src/cpp/"
```

### 23. WIN → VM

```powershell
scp tools/ttft_phase.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/tools/"
```

### 24. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/ttft-dec07 && aarch64-linux-gnu-g++ -std=c++17 -O2 -pthread src/cpp/llm_bench.cpp -I../../third_party/rkllm/include -L../../third_party/rkllm/lib/aarch64 -lrkllmrt -o rk && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp rk root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/ && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/base'
```

### 25. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/decoder.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/research/direct-matmul-dec06/cpp/"
```

### 26. WIN

```powershell
rg -n 'token_input|RKLLM_INPUT_TOKEN|RKLLMTokenInput' third_party/rkllm/include/rkllm.h
```

### 27. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && TTFT_PHASES=1 QWEN_PROFILE=1 ./base generate ../direct-matmul-dec06/cpp/pkg9 --prompt 你好 --steps 1'
```

### 28. WIN

```powershell
rg -n 'kBatch|drop_batches|floor|silu' research/direct-matmul-dec06/cpp/{matmul.cpp,matmul.hpp,decoder.cpp}
```

### 29. WIN → BOARD

```powershell
ssh rk3576 'cat /proc/self/io; cat /sys/block/mmcblk0/stat; ls /sys/class/devfreq; cat /proc/pressure/memory; ls /sys/devices/system/cpu/cpufreq'
```

### 30. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.hpp | Select-Object -First 56
```

### 31. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/matmul.hpp research/direct-matmul-dec06/cpp/decoder.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/research/direct-matmul-dec06/cpp/"
```

### 32. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/ttft-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/opt'
```

### 33. WIN → BOARD

```powershell
scp tools/ttft_board.py rk3576:/userdata/ai-infra/research/ttft-dec07/
```

### 34. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --rounds 5 --out short.jsonl'
```

### 35. WIN

```powershell
rg -n 'kBatch|Decoder\(' research/direct-matmul-dec06/cpp -g '*.cpp' -g '*.hpp' -g '!mm*'
```

### 36. WIN → BOARD

```powershell
ssh rk3576 'ls /usr/lib/libgomp*; cat /sys/devices/system/cpu/cpufreq/policy4/related_cpus; ls /sys/class/devfreq/27700000.npu'
```

### 37. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/matmul.cpp | Select-Object -Skip 284 -First 102
```

### 38. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -First 66
```

### 39. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && ls -lh short.jsonl && ls -l /sys/kernel/debug/rknpu/ && sha256sum base opt ../direct-matmul-dec06/cpp/qwen-run'
```

### 40. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/short.jsonl results/ttft-first-request.jsonl
```

### 41. WIN

```powershell
@'
import json,statistics as st
rows=[json.loads(x) for x in open("results/ttft-first-request.jsonl",encoding="utf8")]
for name in ["rk","base","opt"]:
 s=[a["summary"] for a in rows if a["name"]==name]
 print(name,{k:round(st.median(v[k] for v in s),2) for k in s[0] if k!="npu_percent"},[round(st.median(v["npu_percent"][i] for v in s),2) for i in (0,1)])
 print([v["profile"] for v in rows if v["name"]==name][:1])
'@ | python -
```

### 42. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/main.cpp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/matmul.hpp research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/decoder.hpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/research/direct-matmul-dec06/cpp/"
```

### 43. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/ttft-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/shortopt'
```

### 44. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --programs rk,base,shortopt --rounds 5 --out final.jsonl'
```

### 45. WIN

```powershell
Get-Content docs/roadmap-direct-npu.md | Select-Object -Skip 154 -First 43
```

### 46. WIN → BOARD

```powershell
scp tools/ttft_board.py rk3576:/userdata/ai-infra/research/ttft-dec07/
```

### 47. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --programs rk --rk-warmup --rounds 3 --out rk-warm.jsonl'
```

### 48. WIN

```powershell
Get-Content third_party/rkllm/include/rkllm.h | Select-Object -Skip 97 -First 14
```

### 49. WIN → BOARD

```powershell
@'
import hashlib,json,subprocess
from pathlib import Path
pkg="../direct-matmul-dec06/cpp/pkg9"
for tag,opts,steps in [("short",["--prompt","\u4f60\u597d"],4),("tail",["--ids",",".join(["108386"]*65)],2),("tiny",["--ids","108386"],2)]:
    first=None
    for exe in ["base","shortopt"]:
        prefix=tag+"-"+exe
        row=json.loads(subprocess.check_output(["./"+exe,"generate",pkg,*opts,"--steps",str(steps),"--dump",prefix]))
        digests=[hashlib.sha256(Path(prefix+".step%d.npy"%i).read_bytes()).hexdigest() for i in range(len(row["generated"]))]
        current=(row["generated"],digests,row["kv_payload_bytes"],row["cached_positions"])
        if first is not None: assert first==current,(tag,first,current)
        first=current
    print(tag,json.dumps(first),flush=True)
'@ | ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -'
```

### 50. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/final.jsonl results/ttft-dec07-final.jsonl
```

### 51. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && TTFT_PHASES=1 strace -f -tt -T -s 150 -e trace=ioctl,close,munmap,write -o baseline.strace ./base generate ../direct-matmul-dec06/cpp/pkg9 --prompt 你好 --steps 1 --out traced.json'
```

### 52. WIN

```powershell
Get-Content src/cpp/llm_bench.cpp | Select-Object -Skip 406 -First 82
```

### 53. WIN → VM

```powershell
scp src/cpp/llm_bench.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/src/cpp/"
```

### 54. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/ttft-dec07 && aarch64-linux-gnu-g++ -std=c++17 -O2 -pthread src/cpp/llm_bench.cpp -I../../third_party/rkllm/include -L../../third_party/rkllm/lib/aarch64 -lrkllmrt -o rk && scp rk root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/'
```

### 55. WIN → BOARD

```powershell
scp tools/ttft_board.py rk3576:/userdata/ai-infra/research/ttft-dec07/
```

### 56. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --ids 151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,108386,151645,198,151644,77091,198 --programs rk,base,shortopt --rounds 3 --out ids.jsonl'
```

### 57. WIN

```powershell
rg -n 'llm_bench.cpp|push_to_vm|tar -' scripts -g '*.sh'
```

### 58. WIN → BOARD

```powershell
@'
from pathlib import Path
from collections import Counter
import re
phase=''
buckets={}
for line in Path('baseline.strace').open():
    mark=re.search(r'"TTFT_PHASE (\w+)',line)
    if mark: phase=mark[1]
    m=re.search(r'\s(ioctl|close|munmap)\(',line)
    if m:
        buckets.setdefault(phase,Counter())[m[1]]+=1
print(buckets)
'@ | ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -'
```

### 59. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/ids.jsonl results/ttft-dec07-ids.jsonl
```

### 60. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/rk-warm.jsonl results/ttft-dec07-rk-warm.jsonl
```

### 61. WIN

```powershell
@'
import json,statistics as s,glob
for f in glob.glob('results/ttft*.jsonl'):
 rows=[json.loads(x) for x in open(f,encoding='utf8')]
 for name in dict.fromkeys(v['name'] for v in rows):
  R=[v for v in rows if v['name']==name]; S=[v['summary'] for v in R]
  med=lambda f:round(s.median(map(f,S)),2)
  print(f,name,{k:med(lambda v:v[k]) for k in S[0] if k!='npu_percent'},'CPU%',med(lambda v:(v['sys_ms']+v['user_ms'])/v['warm_ms']*100),'NPU',[med(lambda v:v['npu_percent'][i]) for i in (0,1)],'range', [round(fun(v['warm_ms'] for v in S),1) for fun in (min,max)])
'@ | python -
```

### 62. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --ids 151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,151645,198,151644,77091,198 --programs rk,base,shortopt --rounds 3 --out long-ids.jsonl'
```

### 63. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/research/direct-matmul-dec06/cpp/"
```

### 64. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/ttft-dec07 && make -B -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && sha256sum research/direct-matmul-dec06/cpp/qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/qwen-run-ttft'
```

### 65. WIN

```powershell
Get-Content research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 140 -First 72
```

### 66. WIN → VM

```powershell
scp research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/research/direct-matmul-dec06/cpp/"
```

### 67. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/ttft-dec07 && make -C research/direct-matmul-dec06/cpp RKNN=../../../../../third_party/rknn DEPS=../../../../direct-matmul-dec06/cpp/deps qwen-run && scp research/direct-matmul-dec06/cpp/qwen-run root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/service'
```

### 68. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --ids 151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,108386,3837,151645,198,151644,77091,198 --programs rk,base,service --rounds 3 --out long-final.jsonl'
```

### 69. WIN

```powershell
git status --short --branch
```

### 70. WIN

```powershell
Get-Content tools/ttft_board.py
```

### 71. WIN

```powershell
git diff --stat
```

### 72. WIN

```powershell
git diff -- research/direct-matmul-dec06/cpp/
```

### 73. WIN

```powershell
git diff -- src/cpp scripts
```

### 74. WIN

```powershell
Get-Content tools/ttft_phase.hpp
```

### 75. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/matmul.cpp -TotalCount 174
```

### 76. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/main.cpp | Select-Object -Skip 90 -First 93
```

### 77. WIN

```powershell
Get-Content -Encoding utf8 tools/ttft_phase.hpp
```

### 78. WIN

```powershell
rg -n 'llm_bench.cpp|bin/llm_bench' --glob '!*.jsonl' --glob '!*.ipynb' | Select-Object -First 55
```

### 79. WIN

```powershell
git diff -- src/cpp/llm_bench.cpp
```

### 80. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 142 -First 184
```

### 81. WIN

```powershell
Get-ChildItem results/ttft*.jsonl | Select-Object Name,Length
```

### 82. WIN

```powershell
Get-Content -Encoding utf8 docs/roadmap-direct-npu.md -Tail 30
```

### 83. WIN

```powershell
git remote -v
```

### 84. WIN

```powershell
Get-Content scripts/sync/sync_direct_npu.sh
```

### 85. WIN

```powershell
Get-Content -Encoding utf8 src/cpp/llm_bench.cpp | Select-Object -Skip 307 -First 54
```

### 86. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp | Select-Object -Skip 79 -First 51
```

### 87. WIN

```powershell
rg -n 'QWEN_PROFILE|\[prefill\]' research/direct-matmul-dec06/cpp
```

### 88. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --programs rk,base,service --rounds 5 --out short-final.jsonl'
```

### 89. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/README.md -Tail 37
```

### 90. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.cpp -TotalCount 46
```

### 91. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/long-final.jsonl results/ttft-dec07-long-final.jsonl
```

### 92. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/long-ids.jsonl results/ttft-dec07-long-ablation.jsonl
```

### 93. WIN

```powershell
@'
import json,statistics as st,sys,re
for fname in sys.argv[1:]:
 rows=[json.loads(x) for x in open(fname,encoding="utf8")]
 print(fname)
 for n in dict.fromkeys(r["name"] for r in rows):
  group=[r for r in rows if r["name"]==n]; sums=[r["summary"] for r in group]
  def med(s):return round(st.median(s),2)
  print(n,len(group),"TTFT range",min(x["warm_ms"] for x in sums),max(x["warm_ms"] for x in sums),{k:med(x[k] for x in sums) for k in sums[0] if k not in ("npu_percent",)}, "CPU%",med(100*(x["user_ms"]+x["sys_ms"])/x["warm_ms"] for x in sums),"NPU",[med(x["npu_percent"][i] for x in sums) for i in (0,1)])
  if group[0]["profile"]:
   print({k:med(float(re.search(k+r"=([\d.]+)",r["profile"][0])[1])*int(re.search("chunks=(\\d+)",r["profile"][0])[1]) for r in group) for k in ("norm","qkv","attn","o_proj","mlp")})
'@ | python - results/ttft-dec07-long-final.jsonl results/ttft-dec07-long-ablation.jsonl
```

### 94. WIN

```powershell
rg -n 'TTFT|首 token|首字|首个|prefill' docs/roadmap-direct-npu.md README.md | Select-Object -First 64
```

### 95. WIN

```powershell
Get-Content -Encoding utf8 scripts/board/run_qwen_bench.sh -TotalCount 110
```

### 96. WIN

```powershell
rg --files | rg 'prompt|benchmark|ttft' | Select-Object -First 65
```

### 97. WIN

```powershell
Get-Content -Encoding utf8 src/prompts/p1_short.txt
```

### 98. WIN

```powershell
Get-Content -Encoding utf8 src/cpp/llm_bench.cpp | Select-String 'apply_qwen_chat_template' -Context 2,9
```

### 99. WIN

```powershell
Get-Content -Encoding utf8 results/qwen05b_w4a16_p1_short.json -TotalCount 80
```

### 100. WIN

```powershell
Get-Content -Encoding utf8 src/cpp/llm_bench.cpp | Select-Object -Skip 573 -First 15
```

### 101. WIN

```powershell
Get-Content -Encoding utf8 README.md -TotalCount 31
```

### 102. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/tokenizer.cpp | Select-String 'im_start|encode\(' -Context 3,5
```

### 103. WIN

```powershell
git check-ignore research/direct-matmul-dec06/cpp/build-local/qwen-run-ttft
```

### 104. WIN → BOARD

```powershell
scp tools/ttft_check_logits.py rk3576:/userdata/ai-infra/research/ttft-dec07/
```

### 105. WIN

```powershell
New-Item -ItemType Directory -Force research/direct-matmul-dec06/cpp/build-local | Select-Object FullName
```

### 106. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/service research/direct-matmul-dec06/cpp/build-local/qwen-run-ttft
```

### 107. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/rk research/direct-matmul-dec06/cpp/build-local/llm-bench-ttft
```

### 108. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --ids 151644,872,198,108386,151645,198,151644,77091,198 --programs rk,base,service --rounds 3 --out legacy-ids.jsonl && python3 ttft_check_logits.py > logits-validation.jsonl && cat logits-validation.jsonl'
```

### 109. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/short-final.jsonl results/ttft-dec07-short-final.jsonl
```

### 110. WIN

```powershell
@'
import json,statistics as st,sys,re
for fname in sys.argv[1:]:
 rows=[json.loads(x) for x in open(fname,encoding="utf8")]
 print(fname)
 for n in dict.fromkeys(r["name"] for r in rows):
  group=[r for r in rows if r["name"]==n]; sums=[r["summary"] for r in group]
  def med(s):return round(st.median(s),2)
  print(n,len(group),"TTFT range",min(x["warm_ms"] for x in sums),max(x["warm_ms"] for x in sums),{k:med(x[k] for x in sums) for k in sums[0] if k not in ("npu_percent",)}, "CPU%",med(100*(x["user_ms"]+x["sys_ms"])/x["warm_ms"] for x in sums),"NPU",[med(x["npu_percent"][i] for x in sums) for i in (0,1)])
  if group[0]["profile"]:
   print({k:med(float(re.search(k+r"=([\d.]+)",r["profile"][0])[1])*int(re.search("chunks=(\\d+)",r["profile"][0])[1]) for r in group) for k in ("norm","qkv","attn","o_proj","mlp")})
'@ | python - results/ttft-dec07-short-final.jsonl
```

### 111. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && uname -a'
```

### 112. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && sha256sum base service rk ../direct-matmul-dec06/cpp/qwen-run'
```

### 113. WIN

```powershell
Get-FileHash research/direct-matmul-dec06/cpp/build-local/*ttft | Format-List Hash,Path
```

### 114. WIN

```powershell
Get-Content -Encoding utf8 scripts/sync/push_to_vm.sh -TotalCount 70
```

### 115. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor /sys/class/devfreq/*npu*/governor'
```

### 116. WIN

```powershell
Get-Content -Encoding utf8 research/direct-matmul-dec06/cpp/decoder.hpp -TotalCount 60
```

### 117. WIN

```powershell
rg -n 'pool.hpp|QWEN_.*THREAD|ThreadPool' research/direct-matmul-dec06/cpp
```

### 118. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && ls -lh baseline.strace'
```

### 119. WIN

```powershell
Get-Content -Encoding utf8 docs/debugging-methodology.md | Select-Object -First 33
```

### 120. WIN

```powershell
rg -n 'do_warmup|top_k|npu_core|npu_freq|skip_special' src/cpp/llm_bench.cpp
```

### 121. WIN

```powershell
Get-Content -Encoding utf8 results/ttft-dec07-ids.jsonl -TotalCount 1 | ConvertFrom-Json | Select-Object -ExpandProperty result | Select-Object user_prompt,chat_template,ttft_ms,phases,max_context_len
```

### 122. WIN

```powershell
git log -1 --format=%h:%s
```

### 123. WIN

```powershell
git status --short
```

### 124. WIN

```powershell
Get-Content -Encoding utf8 src/cpp/llm_bench.cpp | Select-Object -Skip 676 -First 55
```

### 125. WIN

```powershell
Get-Content -Encoding utf8 tools/ttft_board.py | Select-Object -Skip 26 -First 18
```

### 126. WIN

```powershell
git ls-files '*AGENTS.md'
```

### 127. WIN

```powershell
rg -n 'VERSION|RKLLM.*VER' third_party/rkllm/include/rkllm.h | Select-Object -First 8
```

### 128. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/legacy-ids.jsonl results/ttft-dec07-legacy-ids.jsonl
```

### 129. WIN

```powershell
@'
import json,statistics as st,sys,re
for fname in sys.argv[1:]:
 rows=[json.loads(x) for x in open(fname,encoding="utf8")]
 print(fname)
 for n in dict.fromkeys(r["name"] for r in rows):
  group=[r for r in rows if r["name"]==n]; sums=[r["summary"] for r in group]
  def med(s):return round(st.median(s),2)
  print(n,len(group),"TTFT range",min(x["warm_ms"] for x in sums),max(x["warm_ms"] for x in sums),{k:med(x[k] for x in sums) for k in sums[0] if k not in ("npu_percent",)}, "CPU%",med(100*(x["user_ms"]+x["sys_ms"])/x["warm_ms"] for x in sums),"NPU",[med(x["npu_percent"][i] for x in sums) for i in (0,1)])
  if group[0]["profile"]:
   print({k:med(float(re.search(k+r"=([\d.]+)",r["profile"][0])[1])*int(re.search("chunks=(\\d+)",r["profile"][0])[1]) for r in group) for k in ("norm","qkv","attn","o_proj","mlp")})
'@ | python - results/ttft-dec07-legacy-ids.jsonl
```

### 130. WIN

```powershell
Get-Content -Encoding utf8 results/ttft-dec07-short-final.jsonl -TotalCount 1 | ConvertFrom-Json | Select-Object -ExpandProperty markers | Format-List
```

### 131. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && for i in 1 2 3; do /userdata/ai-infra/bin/llm_bench --model /userdata/ai-infra/models/qwen2.5-0.5b_w4a16.rkllm --prompt 你好 --prompt-tokens 30 --max-new-tokens 64 --tag legacy-replay --out legacy-text-$i.json > legacy-text-$i.log || exit 1; done'
```

### 132. WIN → VM

```powershell
scp src/cpp/llm_bench.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/ttft-dec07/src/cpp/"
```

### 133. WIN → VM → BOARD

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/ttft-dec07 && aarch64-linux-gnu-g++ -std=c++17 -O2 -pthread src/cpp/llm_bench.cpp -I../../third_party/rkllm/include -L../../third_party/rkllm/lib/aarch64 -lrkllmrt -o rk-ids && scp rk-ids root@192.168.31.153:/userdata/ai-infra/research/ttft-dec07/'
```

### 134. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -c "import json,pathlib; print(chr(10).join(json.dumps(json.loads(p.read_text())) for p in sorted(pathlib.Path().glob(\"legacy-text-*.json\"))))" > legacy-text.jsonl'
```

### 135. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/legacy-text.jsonl results/ttft-dec07-legacy-text.jsonl
```

### 136. WIN

```powershell
Get-Content results/ttft-dec07-legacy-text.jsonl -Encoding utf8 | ForEach-Object { ($_ | ConvertFrom-Json).ttft_ms }
```

### 137. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/logits-validation.jsonl results/ttft-dec07-logits.jsonl
```

### 138. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && ./rk-ids --selftest && ./rk-ids --model /userdata/ai-infra/models/qwen2.5-0.5b_w4a16.rkllm --ids 151644,872,198,108386,151645,198,151644,77091,198 --no-warmup --max-new-tokens 1 --out rk-ids-check.json > rk-ids-check.log'
```

### 139. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -c "import json; d=json.load(open(\"rk-ids-check.json\")); assert d[\"prompt_ids\"]==[151644,872,198,108386,151645,198,151644,77091,198] and not d[\"user_prompt\"]"'
```

### 140. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -u ttft_board.py --ids 151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,108386,151645,198,151644,77091,198 --programs rk,base,service --rounds 3 --out short-final-ids.jsonl'
```

### 141. WIN → BOARD

```powershell
@'
from pathlib import Path
from collections import Counter
import re,json
phase=''
buckets={}
for line in Path('baseline.strace').open():
    mark=re.search(r'"TTFT_PHASE (\w+)',line)
    if mark: phase=mark[1]
    m=re.search(r'\s(ioctl|close|munmap)\(',line)
    if m:
        buckets.setdefault(phase,Counter())[m[1]]+=1
print(json.dumps(buckets,indent=2))
'@ | ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 - > baseline-strace-counts.json'
```

### 142. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/baseline-strace-counts.json results/ttft-dec07-strace.json
```

### 143. WIN

```powershell
Get-Content results/ttft-dec07-strace.json
```

### 144. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/rk-ids research/direct-matmul-dec06/cpp/build-local/llm-bench-ids-ttft
```

### 145. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/base research/direct-matmul-dec06/cpp/build-local/qwen-run-ttft-baseline
```

### 146. WIN

```powershell
@'
import json,statistics as st,sys,re
for fname in sys.argv[1:]:
 rows=[json.loads(x) for x in open(fname,encoding="utf8")]
 print(fname)
 for n in dict.fromkeys(r["name"] for r in rows):
  group=[r for r in rows if r["name"]==n]; sums=[r["summary"] for r in group]
  def med(s):return round(st.median(s),2)
  print(n,len(group),"TTFT range",min(x["warm_ms"] for x in sums),max(x["warm_ms"] for x in sums),{k:med(x[k] for x in sums) for k in sums[0] if k not in ("npu_percent",)}, "CPU%",med(100*(x["user_ms"]+x["sys_ms"])/x["warm_ms"] for x in sums),"NPU",[med(x["npu_percent"][i] for x in sums) for i in (0,1)])
  if group[0]["profile"]:
   print({k:med(float(re.search(k+r"=([\d.]+)",r["profile"][0])[1])*int(re.search("chunks=(\\d+)",r["profile"][0])[1]) for r in group) for k in ("norm","qkv","attn","o_proj","mlp")})
'@ | python - results/ttft-dec07-ids.jsonl results/ttft-first-request.jsonl
```

### 147. WIN

```powershell
Get-Content -Encoding UTF8 results/ttft-dec07-long-final.jsonl -TotalCount 3 | ForEach-Object { ($_ | ConvertFrom-Json).profile }
```

### 148. WIN

```powershell
Get-Content -Encoding utf8 .gitattributes
```

### 149. WIN

```powershell
Get-Content -Encoding utf8 results/ttft-dec07-long-final.jsonl | ForEach-Object { $r=$_ | ConvertFrom-Json; if ($r.name -eq 'service') { $r.profile } }
```

### 150. WIN

```powershell
python -m py_compile tools/ttft_board.py tools/ttft_check_logits.py
```

### 151. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && ls -lh service base rk rk-ids'
```

### 152. BOARD → WIN

```powershell
scp rk3576:/userdata/ai-infra/research/ttft-dec07/short-final-ids.jsonl results/ttft-dec07-short-final-ids.jsonl
```

### 153. WIN

```powershell
@'
import json,statistics as st,sys,re
for fname in sys.argv[1:]:
 rows=[json.loads(x) for x in open(fname,encoding="utf8")]
 print(fname)
 for n in dict.fromkeys(r["name"] for r in rows):
  group=[r for r in rows if r["name"]==n]; sums=[r["summary"] for r in group]
  def med(s):return round(st.median(s),2)
  print(n,len(group),"TTFT range",min(x["warm_ms"] for x in sums),max(x["warm_ms"] for x in sums),{k:med(x[k] for x in sums) for k in sums[0] if k not in ("npu_percent",)}, "CPU%",med(100*(x["user_ms"]+x["sys_ms"])/x["warm_ms"] for x in sums),"NPU",[med(x["npu_percent"][i] for x in sums) for i in (0,1)])
  if group[0]["profile"]:
   print({k:med(float(re.search(k+r"=([\d.]+)",r["profile"][0])[1])*int(re.search("chunks=(\\d+)",r["profile"][0])[1]) for r in group) for k in ("norm","qkv","attn","o_proj","mlp")})
'@ | python - results/ttft-dec07-short-final-ids.jsonl
```

### 154. WIN

```powershell
git ls-remote --heads origin perf/rk3576-ttft-profile
```

### 155. WIN

```powershell
git status --short
```

### 156. WIN → BOARD

```powershell
@'
import subprocess,json
text="<|im_start|>user\n\u4f60\u597d<|im_end|>\n<|im_start|>assistant\n"
ids=json.loads(subprocess.check_output(["./service","tokenize","../direct-matmul-dec06/cpp/pkg9","--prompt",text,"--raw"]))["ids"]
assert ids==[151644,872,198,108386,151645,198,151644,77091,198]
print(ids)
'@ | ssh rk3576 'cd /userdata/ai-infra/research/ttft-dec07 && python3 -'
```

### 157. WIN

```powershell
git diff --check
```

### 158. WIN

```powershell
@'
from pathlib import Path
import json,re
d = Path("docs/ttft-rk3576-dec07.md")
for link in re.findall(r"\]\(([^)]+)\)", d.read_text(encoding="utf8")):
    assert (d.parent/link).exists(),link
for f in Path("results").glob("ttft*.jsonl"):
    rows=[json.loads(line) for line in f.read_text(encoding="utf8").splitlines()]
    assert rows,f
    if "summary" in rows[0]:
        assert all(r["summary"]["warm_ms"]>0 and r["summary"]["samples"]>0 for r in rows),f
        assert len(set((r["seq"],r["name"]) for r in rows))==len(rows),f
    print(f.name,len(rows))
'@ | python -
```

### 159. WIN

```powershell
git add -- README.md docs/ttft-rk3576-dec07.md docs/ttft-rk3576-dec07-commands.md research/direct-matmul-dec06/cpp/Makefile research/direct-matmul-dec06/cpp/README.md research/direct-matmul-dec06/cpp/decoder.cpp research/direct-matmul-dec06/cpp/decoder.hpp research/direct-matmul-dec06/cpp/main.cpp research/direct-matmul-dec06/cpp/matmul.cpp research/direct-matmul-dec06/cpp/matmul.hpp scripts/sync/push_to_vm.sh scripts/sync/sync_direct_npu.sh src/cpp/llm_bench.cpp tools/ttft_board.py tools/ttft_check_logits.py tools/ttft_phase.hpp results/ttft-dec07-* results/ttft-first-request.jsonl
```

### 160. WIN

```powershell
git diff --cached --check
```

### 161. WIN

```powershell
git diff --cached --stat
```

### 162. WIN

```powershell
git commit -m "perf: profile and reduce Qwen time to first token on RK3576"
```

### 163. WIN

```powershell
git push -u origin perf/rk3576-ttft-profile
```

### 164. WIN

```powershell
git status --short --branch
```

### 165. WIN

```powershell
git rev-parse --short HEAD
```
