# RK3576 端侧推理实验手册 · 终端记录

[阅读入口](rk3576-lab/README.md) · [离线 HTML](rk3576-lab.html) · [采集器](../tools/fieldbook/capture.py) · [复算器](../tools/fieldbook/analyze.py)

## 范围与环境

- Windows PowerShell 工作目录为仓库根目录，分支从 `16709aa` 创建。代码与文档由编辑器写入，下面保留终端指令，按工作分组。并行整理的批次各自按执行顺序排列。
- 每个 SSH 调用从 Windows 发起。命令引号内及通过管道交给远端 Python 的脚本在 RK3576 执行。SCP 的远端为板上 `/userdata/ai-infra/research/fieldbook/`。本轮未在 Linux 虚拟机重编译，正文中的其他历史实验及后续设计命令供查阅和复测。
- 实际采集见主记录第 06 组。脚本启动的完整板端子进程命令、cwd 与环境覆盖分别存于每个 JSON 的 command、root、overrides，另移除继承的 OMP_ 与 GOMP_ 环境变量。见 [pass1](../results/fieldbook/pass1.json)、[pass2](../results/fieldbook/pass2.json)、[plain](../results/fieldbook/plain.json)、[trace](../results/fieldbook/trace.json)、[rk8](../results/fieldbook/rk8.json)。[布局正负对照](../results/fieldbook/matmul-layout-check.md)另有当时的完整指令。
- 这是操作记录，含查询失败、未安装的工具、安装源重试、引号或编码错误、构建尚未完成时的检查、首次刷新定位检查失败等，不要把整个文件当脚本重跑。第 30、31 组检查示例语法、15 行数据和两个视口下的离线交互。日常使用请按[最短复现路径](rk3576-lab/README.md)操作，采新数据使用新的文件名。

## 主记录

### 01 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
git status --short --branch
git log -2 --oneline
Get-ChildItem -Name docs
Get-ChildItem -Name tools
Get-ChildItem -Name build/infra-handbook/node_modules
python -c "import importlib.util as u; print({m:bool(u.find_spec(m)) for m in ['markdown_it','markdown','mistune','bs4','pygments']})"
Test-Path build/resident-vs-rk8/matmul-layout-check.md
ssh -o ConnectTimeout=4 -o BatchMode=yes rk3576 'uname -a; for tool in perf taskset strace top htop vmstat pidstat iostat mpstat free ps pgrep awk grep time python3; do command -v "$tool"; done; ls /userdata/ai-infra/research/resident-vs-rk8; df -h /userdata; cat /sys/kernel/debug/rknpu/load'
`````

### 02 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
git switch -c codex/rk3576-fieldbook
New-Item -ItemType Directory docs/rk3576-lab,tools/fieldbook,build/fieldbook,results/fieldbook | Select-Object FullName
git status --short --branch
Get-ChildItem -Name tools/interview
Get-Content -Encoding UTF8 docs/long-context-memory.md -TotalCount 36
Get-Command pandoc -ErrorAction SilentlyContinue
`````

### 03 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 results/resident-vs-rk8/summary.csv
Get-Content -Encoding utf8 tools/int8_eval/resident_pair.py
Get-Content -Encoding utf8 docs/environment.md -TotalCount 47
Get-Content -Encoding utf8 results/resident-vs-rk8/hashes.txt
Get-Content -Encoding utf8 src/cpp/main.cpp | Select-String -Pattern 'mark\(|phase|ready|warmup|discard|\bpos\+\+|kv_mode'
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8; command -v bash; strace -V; find /sys/class/devfreq/ -maxdepth 1; ls /sys/kernel/debug/rknpu/; ls /proc/self/{smaps_rollup,io,schedstat}; cat /sys/devices/system/cpu/{online,cpufreq/policy*/related_cpus}; cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; cat /sys/class/devfreq/27700000.npu/{cur_freq,governor}; cat /proc/sys/kernel/perf_event_paranoid; getconf CLK_TCK; cat /proc/self/schedstat; ls /proc/pressure; cat /proc/self/io; free -m; wc -l pairs.jsonl; cat /sys/kernel/debug/rknpu/version; test ! -e ../fieldbook && mkdir ../fieldbook'
node -v
npm --version
Get-Content -Encoding utf8 build/resident-vs-rk8/matmul-layout-check.md -First 6
git ls-remote origin refs/heads/main refs/heads/codex/resident-vs-rk8
`````

### 04 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Copy-Item -LiteralPath build/resident-vs-rk8/matmul-layout-check.md -Destination results/fieldbook/matmul-layout-check.md
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8; sha256sum infer rk ../int8-mixed/cases.json; ls /sys/devices/system/cpu/cpufreq/; findmnt -T /userdata || grep userdata /proc/mounts; head -2 /proc/diskstats; awk "/mmcblk/ {print}" /proc/diskstats; ps -o pid,ppid,stat,comm | head -8; cat /proc/self/status | head -34; head -4 /proc/self/smaps_rollup; cat /proc/self/schedstat; cat /sys/kernel/debug/rknpu/freq; cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq; ls /sys/kernel/tracing/ | head'
python -m pip install --disable-pip-version-check --target build/fieldbook/lib markdown-it-py==4.0.0 mdurl==0.1.2
`````

### 05 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
python -m pip install --disable-pip-version-check --index-url https://pypi.org/simple --target build/fieldbook/lib markdown-it-py==4.0.0 mdurl==0.1.2
Get-Content tools/int8_eval/kv_bench.py -Encoding utf8 -First 22
ssh rk3576 'command -v readlink; command -v date; command -v getconf; cat /sys/block/mmcblk0/mmcblk0p8/stat; ls -ld /sys/kernel/tracing; test -e /proc/self/io && echo io_available; ls /sys/devices/system/cpu/cpu4/cache/index*/size; cat /sys/kernel/debug/rknpu/delayms'
`````

### 06 · Windows → RK3576 · 文件传输

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
scp tools/fieldbook/capture.py rk3576:/userdata/ai-infra/research/fieldbook/
ssh -o ServerAliveInterval=20 rk3576 'cd /userdata/ai-infra/research/fieldbook && python3 capture.py pass1.json && python3 capture.py pass2.json && python3 capture.py plain.json --mode plain && python3 capture.py trace.json --mode trace && python3 capture.py rk8.json --engine rk8'
`````

### 07 · Windows · 文件传输

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
scp 'rk3576:/userdata/ai-infra/research/fieldbook/*.json' 'rk3576:/userdata/ai-infra/research/fieldbook/*.strace' results/fieldbook/
Get-Content results/fieldbook/trace.strace -Encoding utf8
@'
import json,collections,pathlib,statistics
for f in sorted(pathlib.Path('results/fieldbook').glob('*.json')):
 d=json.loads(f.read_bytes());m=d['marks'];s=d['samples'];t=d['launch'];print(f.stem, len(s),'init/first/last',[round((v[1]-t)/1e6,2) for v in (m[1],m[2],m[-1])],d['sectors_after']-d['sectors_before'],d['children'])
 if not s:continue
 print(m[:3],m[-1],d['clk_tck'],d['meta'][:6])
 for x,y in [(t,m[1][1]),(m[1][1],m[2][1]),(m[2][1],m[-1][1])]:
  part=[v for v in s if x<=v['ns']<y]
  a,b=part[0],part[-1]
  print(len(part),'ms',round((b['ns']-a['ns'])/1e6,2),'deltas',[(k,b[k]-a[k]) for k in ['ticks','minflt','majflt','sectors']],'peak',max(v['rss_kib'] for v in part),'mean', [round(statistics.mean(v['npu'][i] for v in part),1) for i in [0,1]],'last',[(k,b[k]) for k in ['rss_kib','file_kib','anon_kib','shm_kib','locked_kib','allowed']])
 print('states',collections.Counter(q[4] for v in s for q in v['threads']).most_common(6))
 print('span median ms',statistics.median(v['span_ns'] for v in s)/1e6)
'@ | python -
Get-ChildItem docs/rk3576-lab | Select-Object Name,Length
`````

### 08 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-ChildItem docs/rk3576-lab | Select-Object Name,Length
rg '^# ' docs/rk3576-lab
rg '^## ' docs/rk3576-lab | Select-Object -First 25
Get-Content -Encoding utf8 docs/rk3576-lab/02-weights.md -TotalCount 16
Get-Content -Encoding utf8 tools/int8_eval/score.py | Select-String '你好|厂区|手册|system'
Get-Content -Encoding UTF8 src/cpp/main.cpp | Select-Object -Skip 73 -First 17
Get-Content -Encoding UTF8 results/fieldbook/trace.strace -First 4
`````

### 09 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
python tools/fieldbook/analyze.py results/fieldbook/pass1.json results/fieldbook/pass2.json results/fieldbook/plain.json results/fieldbook/trace.json results/fieldbook/rk8.json --out results/fieldbook/summary.csv
Get-Content -Encoding utf8 results/fieldbook/summary.csv
rg -n '2 GB|2GB|三句话|维修手册|厂区' tools/int8_eval/score.py
ssh rk3576 'ps -L -p $$ -o pid,tid,psr,stat,comm; cat /proc/$$/task/$$/wchan; head -n 3 /proc/$$/smaps_rollup; cat /proc/$$/stat; command -v pidof; cat /proc/sys/kernel/perf_event_paranoid; cat /proc/self/status | grep Cpus_allowed_list; date -Iseconds'
Get-Content -Encoding utf8 docs/environment.md | Select-String 'aarch64-linux-gnu-g\+\+|RKLLM-Toolkit' | Select-Object -First 5
`````

### 10 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 tools/int8_eval/score.py -First 47
Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -Skip 572 -First 24
Get-Content -Encoding utf8 src/cpp/main.cpp | Select-Object -Skip 204 -First 55
@'
import json
from pathlib import Path
for p in ('pass1','pass2','trace','plain','rk8'):
 d=json.loads(Path('results/fieldbook/'+p+'.json').read_bytes())
 print(p,d['marks'][3],d['meta'][-4:])
 if p=='pass1':
  m=d['marks'];print(m[2:4]);s=[q for q in d['samples'] if m[2][1]<=q['ns']<m[-1][1]];print(s[0],s[-1])
  print('peak',max(d['samples'],key=lambda a:a['rss_kib']))
'@ | python -
`````

### 11 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import numpy as np,json,struct
from pathlib import Path
d=Path('/userdata/ai-infra/models/Qwen2.5-0.5B-Instruct')
v=json.loads((d/'vocab.json').read_bytes())
print({i:t for t,i in v.items() if i in (16,13,198,77091)})
f=(d/'model.safetensors').open('rb')
n,=struct.unpack('<Q',f.read(8))
h=json.loads(f.read(n))
def row(key,i):
 f.seek(n+8+h[key]['data_offsets'][0]+i*896*2)
 return (np.frombuffer(f.read(896*2),'<u2').astype('uint32')<<16).view('float32')
x=row('model.embed_tokens.weight',16)
g=row('model.layers.0.input_layernorm.weight',0)
y=x*g/(x.dot(x)/896+1e-6)**0.5
print(x[:4],g[:4],(x.dot(x)/896+1e-6)**0.5,y[:4],abs(y).max()/127, np.rint(y[:4]/(abs(y).max()/127)))
print(row('model.embed_tokens.weight',198)[:4])
'@ | ssh -o BatchMode=yes rk3576 'python3 -'
Get-Content -Encoding utf8 docs/resident-kv-commands.md | Select-String 'main.cpp.*-o infer' | Select-Object -Last 1
Get-Content -Encoding utf8 src/cpp/main.cpp | Select-Object -Skip 195 -First 32
Get-ChildItem build/fieldbook -Name
`````

### 12 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-ChildItem -Name docs/rk3576-lab
Get-ChildItem -Name build/fieldbook
Get-ChildItem -Name tools/fieldbook
@'
import json,statistics
from pathlib import Path
for name in ['pass1','pass2','rk8']:
 d=json.loads(Path('results/fieldbook/'+name+'.json').read_bytes());m=d['marks']; s=d['samples']
 print(name, d['launch'],[round((b[1]-a[1])/1e6,2) for a,b in zip(m[2:],m[3:])])
 print([round((v[1]-d['launch'])/1e9,2) for v in [m[1],m[2],m[-1]]])
 print('freq',sorted(set(v['hz'] for v in s)),'largest duration',max(v['span_ns'] for v in s)/1e6)
 print('cross',[(x[0],(x[1]-v['ns'])/1e6) for v in s for x in [m[1],m[2],m[-1]] if v['ns']<x[1]<v['ns']+v['span_ns']])
'@ | python -
`````

### 13 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
git status --short --branch; Get-ChildItem build/fieldbook,results/fieldbook,docs/rk3576-lab; rg "^## " docs/rk3576-lab; Get-Content tools/fieldbook/capture.py,tools/fieldbook/analyze.py,results/fieldbook/summary.csv -Encoding UTF8
`````

### 14 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content README.md -TotalCount 45 -Encoding UTF8; Get-Content results/fieldbook/trace.strace; Get-Content docs/rk3576-lab/01-request.md -Encoding utf8 | Select-Object -Last 38; rg 'EVAL |RUSAGE_SELF|clock_gettime|mlock\(|madvise\(' research/direct-matmul-dec06/cpp; git rev-parse HEAD; git remote -v; Get-Content tools/fieldbook/kv-widget.html -Encoding utf8 -TotalCount 22
`````

### 15 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
rg -n 'EVAL |RUSAGE_SELF|clock_gettime|mlock\(|madvise\(|mmap\(' src/cpp tools/int8_eval -g '*.cpp' -g '*.hpp'; Get-Content results/resident-vs-rk8/hashes.txt -First 10; rg '^# ' docs/rk3576-lab; @'
import json,collections
for key in ['pass1','pass2','rk8']:
 r=json.load(open('results/fieldbook/'+key+'.json')); s=r['samples']; m=r['marks']
 print(key,r['meta'],m[:4],m[-1],r['children'])
 print('freq',set(i['hz'] for i in s),'allowed',set(x['allowed'] for x in s))
 for a,b in [(r['launch'],m[1][1]),(m[1][1],m[2][1]),(m[2][1],m[-1][1])]:
  t=[x for x in s if a<=x['ns']<b]; print(len(t),collections.Counter(q[4] for x in t for q in x['threads']).most_common(6))
 if key=='pass1':
  for x in [t[0],t[-1],max(s,key=lambda x:x['rss_kib'])]: print(x)
'@ | python -
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && sha256sum infer rk ../int8-mixed/cases.json; cat /sys/kernel/debug/rknpu/delayms; python3 -c "import os;print(os.sysconf(\x27SC_PAGESIZE\x27))"'
`````

### 16 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import json,collections
for key in ['pass1','pass2','rk8']:
 r=json.load(open('results/fieldbook/'+key+'.json','rb')); s=r['samples']; m=r['marks']
 print(key,r['meta'],m[:4],m[-1],r['children'])
 print('freq',set(i['hz'] for i in s),'allowed',set(x['allowed'] for x in s))
 for a,b in [(r['launch'],m[1][1]),(m[1][1],m[2][1]),(m[2][1],m[-1][1])]:
  t=[x for x in s if a<=x['ns']<b]; print(len(t),collections.Counter(q[4] for x in t for q in x['threads']).most_common(6))
 if key=='pass1':
  for x in [t[0],t[-1],max(s,key=lambda x:x['rss_kib'])]: print(x)
'@ | python -
"import os;print(os.sysconf('SC_PAGESIZE'))" | ssh rk3576 'python3 -'
Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 121 -First 28; Get-Content src/cpp/main.cpp -Encoding utf8 | Select-Object -Skip 75 -First 11
`````

### 17 · Windows → RK3576

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content src/cpp/npu/pack_format.hpp -Encoding UTF8 | Select-Object -Skip 212 -First 25; rg -n "drop_pack|prefetch_embed|warmup\(" src/cpp/main.cpp; rg -n "第[七八]章|\.md.+\#|\]\(\.\./\.\./.*\/$" docs/rk3576-lab -g "*.md" | Select-Object -First 10; Get-Content build/fieldbook/weights-log.md -Encoding utf8 -First 11; Get-ChildItem tools/fieldbook -Name; git ls-files --eol README.md; Get-Content docs/environment.md -Encoding UTF8 | Select-String -Pattern "g\+\+" | Select-Object -First 3; ssh rk3576 'command -v stat; grep mmcblk0p8 /proc/diskstats; cat /sys/block/mmcblk0/mmcblk0p8/stat; cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; cat /proc/self/schedstat; grep -E "^(MemTotal|MemAvailable|SwapTotal)" /proc/meminfo'
`````

### 18 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 src/cpp/main.cpp | Select-Object -Skip 273 -First 41; Get-Content tools/fieldbook/timeline.html -First 12; Get-ChildItem build/fieldbook -Name; Get-Content docs/rk3576-lab/05-attention.md -Encoding utf8 | Select-String '^#|^>'
`````

### 19 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-ChildItem build/fieldbook -Name; rg -n '__FIELD_DATA__|<script|id="tl-|window\.' tools/fieldbook/timeline.html; rg '^(#{1,2}|!\[)|\]\(\.\./[^./]' docs/rk3576-lab/10-evidence.md | Select-Object -First 18; rg "^(## )" docs/rk3576-lab -c; rg '^[|].*\x60[^|]*\|[^|]*\x60' docs/rk3576-lab/ | Select-Object -First 3; Get-Content .gitattributes; git status --short
`````

### 20 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
rg -n '\]\(\.\.?/[^)]*\)|^# ' docs/rk3576-lab/01-request.md | Select-Object -First 7; rg '^#+ ' docs/rk3576-lab/*.md --stats | Select-Object -Last 8; Get-Content -Encoding utf8 tools/fieldbook/timeline.html | Select-Object -Skip 44 -First 43; Get-ChildItem -Name build/infra-handbook/node_modules; git show -s --format="%h %s" HEAD; git status --short
`````

### 21 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
python tools/fieldbook/build.py; Get-Content -Encoding utf8 tools/fieldbook/kv-widget.html | Select-String 'button type|id="kvw-step"'
`````

### 22 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
python tools/fieldbook/build.py; git status --short; Get-Content tools/fieldbook/timeline.html -Encoding utf8 | Select-Object -Skip 83 -First 39; rg -n '(/build/|[[]\[|[|]{2}|[“]not)' docs/rk3576-lab/ | Select-Object -First 9
`````

### 23 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:NODE_PATH = (Resolve-Path build/infra-handbook/node_modules).Path
node tools/fieldbook/check.cjs
`````

### 24 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
python tools/fieldbook/build.py
$env:NODE_PATH = (Resolve-Path build/infra-handbook/node_modules).Path
node tools/fieldbook/check.cjs
`````

### 25 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 docs/rk3576-lab/01-request.md -First 80; Get-Content -Encoding utf8 docs/rk3576-lab/05-attention.md | Select-Object -Skip 57 -First 57; Get-Content -Encoding utf8 docs/rk3576-lab/10-evidence.md -First 55; Get-ChildItem build/fieldbook -Name; (Get-Content build/infra-handbook/node_modules/playwright-core/package.json | ConvertFrom-Json).version
`````

### 26 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import re,subprocess,collections,json
h=Path('docs/rk3576-lab.html').read_text(encoding='utf8')
print('bold',[(l[0:64]) for l in h.splitlines() if '**' in l and l.startswith(('<li','<p','<td'))][:20])
print('broken',len([x for x in h.splitlines() if '](..' in x]))
print('tables',sum(1 for l in h.splitlines() if l.startswith('<p>|')))
print('origfiles',len(set(re.findall(r'github.com/OGpig/AI-Infra/(?:tree|blob)/[0-9a-f]{40}/([^"#]*)',h))))
print('contains replacement char',h.count(chr(65533)))
for f in sorted(Path('docs/rk3576-lab').glob('*.md')):
 t=f.read_text('utf8')
 print(f.name,len(t),[(a,len(x)) for a,x in re.findall(r'```(.*)\n([\s\S]*?)```',t)])
'@ | python -
git ls-files results/resident-vs-rk8/pairs.jsonl results/int8-mixed/cases.json; Get-Content -Encoding utf8 results/fieldbook/matmul-layout-check.md | Select-Object -First 13; Get-Content -Encoding utf8 build/fieldbook/timeline-log.md -First 10
`````

### 27 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import re, pathlib,subprocess
from urllib.parse import unquote
h=pathlib.Path('docs/rk3576-lab.html').read_text(encoding='utf8')
files=set(unquote(x) for x in re.findall(r'github.com/OGpig/AI-Infra/(?:tree|blob)/[0-9a-f]{40}/([^"#]*)',h))
tree=set(subprocess.check_output(['git','ls-tree','-r','--name-only','16709aa']).decode().splitlines())
print('non-versioned:',files-tree)
for f in pathlib.Path('docs/rk3576-lab').glob('*.md'):
 for a,x in re.findall(r'```([^\n]*)\n([\s\S]*?)```',f.read_text('utf8')):
  if a=='python':compile(x,str(f),'exec')
  if a=='bash':
   print(f.name,x.splitlines()[0],len(x))
   for y in re.findall(r"<<'PY'\n([\s\S]*?)\nPY",x):
    compile(y,str(f),'exec')
'@ | python -
Get-Command bash -ErrorAction SilentlyContinue
Test-Path 'C:\Program Files\Git\bin\bash.exe'
rg -n '(^#|^###)|密码|password|token=|secret|private_key|admin@' build/fieldbook/*log.md -g '*.md' | Select-Object -First 8
git diff --stat
Get-Content -Encoding UTF8 docs/rk3576-lab/09-memory.md | Select-String 'perf_event_open|CACHE_MISS|ioctl\(|权限|PMU' | Select-Object -First 7
`````

### 28 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
rg 'password|secret|private_key|密码|token=' build/fieldbook -g '*log.md' | Select-Object -First 10; rg -n "^# " build/fieldbook -g '*log.md'; Get-Command git | Select-Object Source; git ls-remote origin refs/heads/codex/rk3576-fieldbook refs/heads/codex/resident-vs-rk8; Get-Content -Encoding UTF8 docs/rk3576-lab/04-scheduling.md | Select-Object -Last 42; Get-Content -Encoding UTF8 docs/rk3576-lab/03-quant.md | Select-String '混合|非对称' | Select-Object -First 5
`````

### 29 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Test-Path 'F:/ToolsForFuture/Git/bin/bash.exe'
Get-ChildItem -Path 'build/fieldbook' -Filter '*log.md' | ForEach-Object {Write-Output $_.Name; Get-Content -LiteralPath $_.FullName -First 4 -Encoding utf8}
Get-ChildItem -Path 'tools/fieldbook' -Name
git status --short --branch; Get-Content docs/rk3576-lab/02-weights.md -Encoding utf8 | Select-Object -Last 22
rg -n '4096|频率' docs/rk3576-lab/09-memory.md | Select-Object -First 3
`````

### 30 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import sys, re, pathlib, subprocess, json, shutil, collections
from pathlib import Path
bash=Path(shutil.which("git")).resolve().parents[1]/"bin/bash.exe"
assert bash.is_file()
n=collections.Counter()
for f in sorted(Path("docs/rk3576-lab").glob("[0-9]*.md")):
 for lang,x in re.findall(r'```([^\n]*)\n([\s\S]*?)```',f.read_text('utf8')):
  n[lang]+=1
  if lang=='python':compile(x,str(f),'exec')
  if lang=='bash':
   subprocess.run([str(bash),'-n'],input=x.encode(),check=True)
   for y in re.findall(r"<<'PY'\n([\s\S]*?)\nPY",x):compile(y,str(f),'exec')
print(n, "bash and python syntax OK")
data=Path('results/fieldbook')
raw=[data/(part+'.json') for part in ['pass1','pass2','plain','trace','rk8']]
s=subprocess.check_output([sys.executable,"tools/fieldbook/analyze.py",*raw])
assert s.decode().splitlines()==(data/'summary.csv').read_text('utf8').splitlines()
print('all 15 rows match')
for f in raw:
 d=json.loads(f.read_bytes())
 assert len(d['marks'])==26 and d['rc']==0
 print(f,d['marks'][2][0],d['marks'][3][0], len(d['samples']),d['kernel'],len(d['command']))
for f in list(Path('tools/fieldbook').glob('*.py')):
 compile(f.read_text('utf8'),str(f),'exec')
'@ | python -
$files = Get-ChildItem -File docs/rk3576-lab -Filter "*.md"
$checked = 0
foreach($file in $files){
  $sections = [regex]::Matches([IO.File]::ReadAllText($file.FullName), '(?s)```powershell\r?\n(.*?)```')
  foreach($section in $sections){
    $err = $null
    $toks = $null
    [void][System.Management.Automation.Language.Parser]::ParseInput($section.Groups[1].Value, [ref]$toks, [ref]$err)
    if ($err) {throw $err}
    $checked++
  }
}
Write-Output "$checked PowerShell snippets parsed"
`````

### 31 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
python tools/fieldbook/build.py
$env:NODE_PATH = (Resolve-Path build/infra-handbook/node_modules).Path
node tools/fieldbook/check.cjs
git add -- README.md docs/rk3576-lab.html docs/rk3576-lab tools/fieldbook results/fieldbook
git diff --cached --stat
git diff --cached --check; git status --short --branch; Get-ChildItem -File build/fieldbook -Filter '*log.md' | Select-Object Name,Length
`````

### 32 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-ChildItem -LiteralPath build/fieldbook -Filter '*log.md' | Sort-Object Name | ForEach-Object {Write-Output ('SPLIT_START_' + $_.Name); Get-Content -LiteralPath $_.FullName -Encoding utf8 -Raw}
`````

### 33 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
git add -- docs/rk3576-lab-commands.md
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'git diff check' }
$unexpected = git diff --cached --name-only | Where-Object {$_ -notmatch '^(README\.md$|docs/rk3576-lab(\.html$|-commands\.md$|/)|tools/fieldbook/|results/fieldbook/)'}
if ($unexpected) { throw $unexpected }
git diff --cached --shortstat
git diff --name-only
`````

### 34 · Windows

`````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
git commit -m "Document RK3576 inference with 41 worked questions and reproducible Linux traces" -- README.md docs/rk3576-lab.html docs/rk3576-lab docs/rk3576-lab-commands.md tools/fieldbook results/fieldbook
if ($LASTEXITCODE -ne 0) { throw 'commit' }
git push --set-upstream origin codex/rk3576-fieldbook
if ($LASTEXITCODE -ne 0) { throw 'push' }
$head = git rev-parse HEAD
$remote = git ls-remote origin refs/heads/codex/rk3576-fieldbook
if (($remote -split '\s+')[0] -ne $head) { throw 'remote mismatch' }
Write-Output $remote
git status --short --branch
`````

## 权重和量化章节校验指令

以下各组分别在 Windows 仓库根目录的 PowerShell 执行。开发板和虚拟机的示例取自已有记录，未在本组远程执行。

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 results/int8-mixed/weights.json | Select-Object -Last 32
Get-Content -Encoding utf8 build/resident-vs-rk8/matmul-layout-check.md -First 20
Get-ChildItem -Name docs/rk3576-lab
Get-Content -Encoding utf8 docs/int8-mixed.md | Select-Object -Last 35
Get-Content -Encoding utf8 tools/int8_eval/verify_affine.py | Select-Object -Last 91
Get-Content -Encoding utf8 src/cpp/npu/pack_format.hpp | Select-Object -First 74
Get-Content -Encoding utf8 results/resident-vs-rk8/hashes.txt
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 427 -First 44
Get-Content -Encoding UTF8 tools/int8_eval/verify_affine.py -First 74
Get-Content -Encoding UTF8 tools/int8_eval/resident_pair_quality.py -First 61
Get-Content -Encoding UTF8 results/resident-vs-rk8/quality.json -First 18
Get-Content -Encoding UTF8 src/cpp/base/quant.hpp | Select-Object -Skip 36 -First 50
Get-Content -Encoding UTF8 results/int8-mixed/summary.json -First 25
Get-Content -Encoding UTF8 docs/int8-mixed-commands.md | Select-String -Pattern 'verify_affine|mixed_calibrate' | Select-Object -First 5
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import json
d=Path('results/int8-mixed')
r=json.loads((d/'summary.json').read_bytes())
print(list(r.keys()))
print(json.dumps(r['w60'],indent=1)[:1800])
sc=json.loads((d/'calibration.json').read_bytes())['normalized_mse']
rank=sorted(sc,key=lambda k:sc[k]['sym']-sc[k]['wa'],reverse=True)
for key in [rank[0],rank[59],rank[60],rank[-1]]:
 print(key,sc[key],sc[key]["sym"]-sc[key]["wa"])
for k,v in json.loads(Path('results/resident-vs-rk8/quality.json').read_bytes()).items():print(k,v['groups'])
print((896*2+1152)*24+896,(896*4864*3*24)*2/1024**2)
print((151936*896*2)/1024**2)
'@ | python -
Get-Content -Encoding utf8 tools/int8_eval/mixed_calibrate.py | Select-String 'def quantized|def losses|def allocate|keep_w|model.model|forward_pre_hook|def main' | Select-Object LineNumber,Line
Get-Content -Encoding utf8 docs/int8-mixed-commands.md | Select-String -Pattern 'verify_affine' | Select-Object -Last 3
Get-Content -Encoding utf8 tools/int8_eval/kv_score.py | Select-String 'def score|for i in range|losses' | Select-Object LineNumber,Line
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Select-String -Encoding utf8 -Path docs/int8-mixed-commands.md -Pattern 'verify_affine' | ForEach-Object { $_.Line } | Select-Object -First 9
Get-ChildItem -Name docs/rk3576-lab
Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | Select-Object -Skip 654 -First 35
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import re, ast
for name in ['02-weights','03-quant']:
    path=Path('docs/rk3576-lab')/(name+'.md')
    md=path.read_text(encoding='utf8')
    print(name, len(md), len(md.split('\n## '))-1, [len(re.findall(r'[\u4e00-\u9fa5]',i)) for i in md.split('\n## ')[1:]])
    for link in re.findall(r'\]\(([^)]+)\)', md):
        if link.startswith('https:'): continue
        f=path.parent/link.split('#')[0]
        if not f.is_file(): print('Missing',f)
        elif '#L' in link: assert int(link.split('#L')[1])<=len(f.read_text(encoding='utf8').splitlines())
    for part in re.findall(r'python3 - <<.PY.\n(.*?)\nPY',md,re.S):
        ast.parse(part)
    for part in re.findall(r'\x60{3}python\n(.*?)\x60{3}',md,re.S):
        ast.parse(part)
        exec(part,{})
    print('unreplaced markers', md.count(chr(167)))
'@ | python -
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import re, ast
for name in ['02-weights','03-quant']:
    path=Path('docs/rk3576-lab')/(name+'.md')
    md=path.read_text(encoding='utf8')
    print(name, len(md), len(md.split('\n## '))-1, [len(re.findall(r'[\u4e00-\u9fa5]',i)) for i in md.split('\n## ')[1:]])
    for link in re.findall(r'\]\(([^)]+)\)', md):
        if link.startswith('https:'): continue
        f=path.parent/link.split('#')[0]
        if not f.is_file(): print('Missing',f)
        elif '#L' in link: assert int(link.split('#L')[1])<=len(f.read_text(encoding='utf8').splitlines())
    for part in re.findall(r'python3 - <<.PY.\n(.*?)\nPY',md,re.S):
        ast.parse(part)
    for part in re.findall(r'\x60{3}python\n(.*?)\x60{3}',md,re.S):
        ast.parse(part)
        exec(part,{})
    print('unreplaced markers', md.count(chr(167)))
'@ | python -
```

## 调度与长上下文的资料核对

以下均为本机 Windows PowerShell。命令内的重算基于归档数据。

### Windows 1

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 docs/long-context-memory.md
Get-Content -Encoding UTF8 tools/int8_eval/long_pmu.hpp
```

### Windows 2

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 tools/int8_eval/long_kernel.cpp | Select-Object -First 255
Get-Content -Encoding UTF8 tools/int8_eval/long_clock.sh
Get-Content -Encoding UTF8 results/long-context/reuse.jsonl -First 1
Get-Content -Encoding UTF8 results/long-context/model.csv -First 2
Get-Content -Encoding UTF8 results/long-context/reuse.csv -First 2
rg -n '重叠|流水|融合|初筛|精排' docs/hf-cpu-to-int8-retrospective.md
```

### Windows 3

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content docs/hf-cpu-to-int8-retrospective.md -Encoding UTF8 | Select-Object -Skip 117 -First 58
Get-Content -Encoding UTF8 results/exp-20261207-cpu-npu-overlap.json -First 64 | ForEach-Object { $_.Substring(0,[Math]::Min(250,$_.Length)) }
Get-Content -Encoding UTF8 tools/int8_eval/long_load.hpp | Select-Object -First 117
Get-Content -Encoding UTF8 tools/int8_eval/long_report.py | Select-Object -First 137
```

### Windows 4

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 results/exp-20261207-cpu-npu-overlap.json | Select-Object -First 98 | ForEach-Object { $_.Substring(0,[Math]::Min(320,$_.Length)) }
Get-Content -Encoding UTF8 docs/long-context-commands.md | Select-String 'long_kernel probe|long_kernel reuse|long_model.cpp' | Select-Object -First 8
Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 355 -First 70
Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | Select-Object -Skip 123 -First 29
Get-Content -Encoding UTF8 results/long-context/effects.csv | Select-Object -Last 9
```

### Windows 5

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import json
for p in ['int8-dec14/split','int8-dec14/affinity','int8-dec14/sweep','resident-vs-rk8/pairs']:
 f = Path('results')/(p+'.jsonl')
 rows=[json.loads(t) for t in f.read_bytes().splitlines()]
 print(p,rows[0].keys())
 for r in rows:
  if r.get('n',r.get('length'))==103 and r.get('mode','resident')=='resident':
   m=r["marks"]
   print(r.get('name'),r.get('trial'),len(m),round((m[2][1]-m[1][1])/1e6,2),round((m[-1][1]-m[2][1])/1e6/(len(m)-3),2))
   if p.endswith('pairs'): print([a for a in r['log'] if 'N=' in a])
'@ | python -
Get-Content -Encoding utf8 docs/int8-eval-dec14.md | Select-Object -Skip 91 -First 15
rg -n 'g\+\+.*long_kernel' docs/long-context-commands.md | Select-Object -First 2
Get-Content -Encoding utf8 results/exp-20261209-fuse-qkv.json | Select-Object -First 24 | ForEach-Object { $_.Substring(0,[Math]::Min(220,$_.Length)) }
```

### Windows 6

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 results/exp-20261209-fuse-qkv.json | Select-Object -Skip 24 -First 18
Get-Content -Encoding UTF8 results/exp-20261209-head-rerank-pagefault.json | Select-Object -First 65
Get-Content -Encoding UTF8 tools/int8_eval/long_load.hpp -First 55
rg -n 'long_reuse reuse|long_kernel reuse' docs/long-context-commands.md
rg -n 'allow|prefetch|kbatch|--no-par' src/cpp/main.cpp | Select-Object -First 24
```

### Windows 7

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 docs/long-context-memory.md,tools/int8_eval/long_pmu.hpp,tools/int8_eval/long_kernel.cpp,tools/int8_eval/long_load.hpp,tools/int8_eval/long_clock.sh
```

### Windows 8

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 tools/int8_eval/long_model.cpp,tools/int8_eval/long_report.py
Get-Content -Encoding UTF8 results/long-context/model.jsonl,results/long-context/reuse.jsonl -TotalCount 1
Get-Content -Encoding UTF8 results/long-context/model.csv | Select-Object -First 8
Get-Content -Encoding UTF8 docs/long-context-commands.md | Select-Object -Skip 214 -First 32
Get-Content -Encoding UTF8 tools/int8_eval/board.py | Select-String -Pattern 'def sample_process' -Context 0,40
```

### Windows 9

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import json
from pathlib import Path
for name in ("affinity", "split"):
    for line in (Path("results/int8-dec14") / (name + ".jsonl")).read_bytes().splitlines():
        r = json.loads(line)
        if r["n"] != 103 or r["name"] not in ("prefill", "batch32", "m32", "m64"):
            continue
        m = r["marks"]
        assert len(m) == 26 and m[1][0] == "ready" and len(r["ids"]) == 24
        first_ms = (m[2][1] - m[1][1]) / 1e6
        per_ms = (m[-1][1] - m[2][1]) / 1e6 / 23
        print(r["name"], r["trial"], round(first_ms, 2), round(per_ms, 2))
'@ | python -
Get-Content -Encoding UTF8 results/resident-vs-rk8/pairs.jsonl |
  ForEach-Object { $_ | ConvertFrom-Json } |
  Where-Object { $_.mode -eq 'resident' -and $_.length -eq 103 -and $_.rep -eq 0 } |
  ForEach-Object { $_.log | Select-String 'N=|NATIVE_KV|ATTN_NPU' }
@'
from pathlib import Path
from statistics import median
import json
data = list(map(json.loads, Path("results/long-context/model.jsonl").read_bytes().splitlines()))
for t in sorted({x["length"] for x in data}):
    group = [x for x in data if x["length"] == t]
    assert len(group) == 9 and len({tuple(x["tokens"]) for x in group}) == 1
    idle = [x for x in group if x["mode"] == 0]
    att, step = (median(x[k] for x in idle) for k in ("att_ms", "step_ms"))
    print(t, round(100*att/step, 1), round((t+3)*24576/att/1e6, 2),
          [(x["mode"], x["rep"], x["majflt"]) for x in group if x["majflt"]])
'@ | python -
@'
import json
from pathlib import Path
from statistics import median
data = list(map(json.loads, Path("results/long-context/reuse.jsonl").read_bytes().splitlines()))
assert len(data) == 300 and all(0 < p[6] <= p[5] for r in data for p in r["pmu"])
print("min duty", min(p[6]/p[5] for r in data for p in r["pmu"]))
d = [r for r in data if r["length"] == 32768 and r["mode"] == 0]
assert len({r["checksum"] for r in d}) == 1
for passes in (7, 1):
    for hot in (0, 1):
        rows = [r for r in d if r["passes"] == passes and r["hot"] == hot]
        assert sorted(r["rep"] for r in rows) == list(range(5))
        def count(j):
            return median(sum(p[j]*p[5]/p[6] for p in r["pmu"])/r["loops"] for r in rows)
        cycles, ins, l2 = map(count, (0, 1, 3))
        ms = median(r["ns"]/1e6/r["loops"] for r in rows)
        print(passes, hot, *(round(x, 3) for x in
              (ms, ins/1e6, l2/1e6, 1000*l2/ins, ins/cycles)))
'@ | python -
```

### Windows 10

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import re,json,ast
for p in (Path("docs/rk3576-lab/04-scheduling.md"),Path("docs/rk3576-lab/09-memory.md")):
 s=p.read_text(encoding="utf8")
 print(p,len(s),[len(g) for g in s.split("\n## ")])
 for href in re.findall(r"\]\(([^)]*)\)",s):
  if href.startswith('https:'): continue
  a,_,line=href.partition("#L")
  f=(p.parent/a).resolve()
  assert f.is_file(),f
  if line: print(a,line,f.read_text(encoding="utf8").splitlines()[int(line)-1][:100])
 for code in re.findall(r"python3 - <<'PY'\n(.*?)\nPY",s,flags=re.S):
  ast.parse(code)
for r in map(json.loads,Path("results/resident-vs-rk8/pairs.jsonl").read_bytes().splitlines()):
 if r["length"]==103 and r["mode"]=="resident":
  print(r["command"],r["tokens"])
  print([l for l in r['log'].splitlines() if "token_" in l][:3])
  break
'@ | python -
Get-Content -Encoding UTF8 src/cpp/main.cpp | Select-String -Pattern 'gate-up|token_|prefetch_embed|topk ->' -Context 1,2
```

### Windows 11

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import json
r = next(r for r in map(json.loads, Path("results/resident-vs-rk8/pairs.jsonl").read_bytes().splitlines()) if r["length"] == 103 and r["mode"] == "resident")
print([l for l in r["log"] if "token_" in l][:3],r["marks"][:3])
'@ | python -
rg -n "mark =|EVAL |ready|token_" src/cpp/main.cpp
rg -n "shared|reuse|require|initialized" src/cpp/npu/backend.hpp | Select-Object -First 16
Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | Select-Object -Skip 529 -First 45
Get-Content -Encoding UTF8 docs/rk3576-lab/04-scheduling.md | Select-String -Pattern '^## 把' -Context 2,0
Get-Content -Encoding UTF8 results/long-context/reuse.csv | Select-String -Pattern '^32768'
```

### Windows 12

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 154 -First 30
Get-Content -Encoding UTF8 src/cpp/main.cpp | Select-Object -Skip 66 -First 21
Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | Select-Object -Skip 548 -First 11
Get-Content -Encoding UTF8 docs/int8-eval-dec14.md | Select-Object -Skip 91 -First 13
Get-Content -Encoding UTF8 tools/int8_eval/board.py -First 28
```

### Windows 13

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
import re,json,ast
for p in (Path("docs/rk3576-lab/04-scheduling.md"),Path("docs/rk3576-lab/09-memory.md")):
 s=p.read_text(encoding="utf8")
 print(p,len(s),[len(g) for g in s.split("\n## ")])
 for href in re.findall(r"\]\(([^)]*)\)",s):
  if href.startswith('https:'): continue
  a,_,line=href.partition("#L")
  f=(p.parent/a).resolve()
  assert f.is_file(),f
  if line: assert len(f.read_text(encoding="utf8").splitlines()) >= int(line)
 for code in re.findall(r"python3 - <<'PY'\n(.*?)\nPY",s,flags=re.S):
  ast.parse(code)
  prefix = code[code.index('r = next('):code.index('env = ')].replace('Path("pairs.jsonl")', 'Path("results/resident-vs-rk8/pairs.jsonl")')
  import shlex
  exec(prefix)
  raw = "\n".join(["EVAL " + " ".join(map(str,row)) for row in r["marks"]])
  trailer = code[code.index("    marks = "):]
  import textwrap
  path = "using historic record"
  exec(textwrap.dedent(trailer))
print("links, board command, mark extraction validated")
'@ | python -
```

## Attention 与分页实验章节的资料核对

Windows PowerShell，工作目录为当前仓库根目录。以下 12 批命令按运行顺序记录。最后一批用仓库原始 JSONL 验证了两段 Python 统计示例并检查了引用文件和行号。两篇正文中的板端命令供复测，此处未重新执行板测。

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 docs/attention-npu.md,docs/resident-kv.md
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 docs/paged-lab.md,docs/serving-lab.md
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
rg -n 'apply_rope|RoPE|rope\(|/ 2|npu_attention|pos0' src/cpp/model/qwen.hpp
rg -n 'prepare|fork_prefix|share_prefix|block_size|read\(|write\(|Pool|observe|shared|use_count|slot|clear' src/cpp/model/kv_cache.hpp
rg -n 'decode|prefix|arrival|policy|fair|strict|sweep|reserve|limit|token|page|run_eviction|argc' tools/int8_eval/serving_lab.cpp | Select-Object -First 113
Get-Content -Encoding utf8 src/cpp/npu/attention.hpp | Select-Object -Skip 141 -First 207
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 src/cpp/model/kv_cache.hpp | Select-Object -Skip 55 -First 157
Get-Content -Encoding UTF8 src/cpp/npu/attention.hpp | Select-Object -Skip 31 -First 112
Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | Select-Object -Skip 272 -First 20
Get-Content -Encoding UTF8 tools/int8_eval/serving_lab.cpp | Select-Object -Skip 68 -First 130
Get-Content -Encoding UTF8 results/serving-lab/batch64.jsonl -First 1
Get-Content -Encoding UTF8 results/paged-lab/raw.jsonl -First 1
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 src/cpp/model/kv_cache.hpp | Select-Object -Skip 234 -First 85
Get-Content -Encoding utf8 results/resident-kv/summary.csv,results/attention-npu/test.txt,results/resident-kv/test.txt
Get-Content -Encoding utf8 results/serving-lab/rounds.csv -First 3
Get-Content -Encoding utf8 results/serving-lab/eviction.csv -First 7
rg -n 'serving_lab |./serving_lab|./paged_lab|resident_test|attention_bench.py' docs/serving-lab-commands.md docs/paged-lab-commands.md docs/resident-kv-commands.md | Select-Object -Last 12
rg -n 'int main|score|prefix|failure|COW|cancel|copy' tools/int8_eval/serving_cache_test.cpp
Get-Content tools/int8_eval/serving_eviction.hpp -First 90
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
rg -n -- './serving_lab |./serving_cache_test |./paged_lab ' docs/serving-lab-commands.md docs/paged-lab-commands.md | Select-Object -Last 8
Get-Content -Encoding utf8 tools/int8_eval/attention_npu_test.cpp -First 105
Get-Content -Encoding utf8 tools/int8_eval/serving_cache_test.cpp -First 107
Get-Content -Encoding utf8 results/resident-vs-rk8/extended-summary.csv -First 2
Get-Content -Encoding utf8 tools/int8_eval/attention_bench.py | Select-Object -Last 48
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 docs/resident-kv.md,docs/serving-lab.md
Get-Content -Encoding UTF8 src/cpp/npu/attention.hpp | Select-Object -Skip 192 -First 198
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 tools/int8_eval/attention_bench.py
Get-Content -Encoding UTF8 src/cpp/npu/attention.hpp | Select-Object -Skip 105 -First 87
Get-Content -Encoding UTF8 results/serving-lab/batch64.jsonl -First 1
Get-Content -Encoding UTF8 results/resident-kv/summary.csv
Get-Content -Encoding UTF8 results/attention-npu/test.txt
Get-Content -Encoding UTF8 results/serving-lab/summary.csv
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 tools/int8_eval/kv_bench.py -First 75
Get-Content -Encoding UTF8 results/paged-lab/summary.csv -First 14
Get-Content -Encoding UTF8 src/cpp/model/kv_cache.hpp | Select-Object -Skip 112 -First 100
Get-Content -Encoding UTF8 tools/int8_eval/serving_lab.cpp | Select-Object -Skip 86 -First 84
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding UTF8 src/cpp/model/kv_cache.hpp | Select-Object -Skip 246 -First 53
Get-Content -Encoding UTF8 docs/paged-lab.md -First 25
Get-Content -Encoding UTF8 tools/int8_eval/serving_cache_test.cpp -First 91
Get-Content -Encoding UTF8 tools/int8_eval/serving_lab.cpp | Select-Object -Last 79
Get-Content -Encoding UTF8 results/attention-npu/summary.csv -First 10
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-ChildItem results/resident-kv -File -Name
Get-Content -Encoding UTF8 docs/paged-lab.md | Select-Object -Skip 28 -First 21
Get-Content -Encoding UTF8 results/attention-npu/summary.csv | Select-Object -Skip 10 -First 2
Get-Content -Encoding UTF8 results/serving-lab/eviction.csv -First 7
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import re, pathlib, subprocess, sys
for ch,log in [('05-attention','resident-kv/boundary'),('06-paging','serving-lab/priority64')]:
    f=pathlib.Path('docs/rk3576-lab',ch+'.md')
    src=f.read_text(encoding='utf8')
    refs=re.findall(r'\]\(([^)]+)\)',src)
    for dest in refs:
        target,_,line=dest.partition('#L')
        p=f.parent / target
        assert p.is_file(), dest
        if line: assert len(p.read_text(encoding='utf8').splitlines())>=int(line)
    code=src.split("<<'PY'\n",1)[1].split("\nPY\n",1)[0]
    out=subprocess.check_output([sys.executable,'-c',code,'results/'+log+'.jsonl'],text=True)
    print(ch,len(src),len(refs),out.splitlines()[:2])
'@ | python -
```

## 提取原生 KV 演示的三轮时间戳

Windows PowerShell，当前仓库根目录。按顺序列出全部命令。最后一条命令从 ready 起逐项做差，结果纳秒数组嵌入 tools/fieldbook/kv-widget.html。

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import json
rows=[json.loads(x) for x in open('results/resident-vs-rk8/extended.jsonl',encoding='utf8')]
print(len(rows))
print(rows[0].keys())
for k,v in rows[0].items():print(k,str(v)[:110])
'@ | python -
Get-ChildItem tools/fieldbook -Name
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import json
rows=[json.loads(x) for x in open('results/resident-vs-rk8/extended.jsonl',encoding='utf8')]
for x in rows: print(x['mode'],x['rep'],x['length'],len(x['marks']),x['marks'][:3],x['log'][-2:])
'@ | python -
```

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import json
rows=[json.loads(x) for x in open('results/resident-vs-rk8/extended.jsonl',encoding='utf8')]
res = sorted([x for x in rows if x['mode']=='resident' and x['length']==103 and x['steps']==96], key=lambda x:x['rep'])
assert [x['rep'] for x in res]==[0,1,2]
data=[]
for row in res:
    marks=row['marks'][1:]
    assert row['rc']==0 and marks[0][0]=='ready' and len(marks)==97
    assert [m[0] for m in marks[1:]] == ['token_'+str(t) for t in row['tokens']]
    gaps=[b[1]-a[1] for a,b in zip(marks,marks[1:])]
    assert max(gaps[1:])==gaps[26]
    data.append(gaps)
print(json.dumps(data))
'@ | python -
```

## 资源时间线绘制与数据检查

以下均为本机 Windows PowerShell。Node 使用本机文件检查图表。

### Windows 1

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-ChildItem results/fieldbook, tools/fieldbook | Select-Object FullName, Length
@'
import json, pathlib
for name in ("pass1","pass2","rk8"):
 d=json.loads((pathlib.Path("results/fieldbook")/(name+".json")).read_bytes())
 print(name)
 for k,v in d.items():
  print(k, str(v)[:175], str(v)[-75:] if len(str(v))>175 else "")
'@ | python -
```

### Windows 2

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 tools/fieldbook/analyze.py,results/fieldbook/summary.csv
@'
import json,pathlib
for name in ("pass1","pass2","rk8"):
 d=json.loads((pathlib.Path("results/fieldbook")/(name+".json")).read_bytes())
 s=d["samples"]
 print(name,len(s))
 print(s[1]);print(s[-2])
 print("min, max cpu",*(f((b["ticks"]-a["ticks"])*1e9/d["clk_tck"]/(b["ns"]-a["ns"]) for a,b in zip(s,s[1:])) for f in (min,max)))
 print("npu",min(a['npu'] for a in s),max(a['npu'] for a in s))
 print("rss",min(a['rss_kib'] for a in s),max(a['rss_kib'] for a in s))
 print("n decode samples",sum(d["marks"][2][1]<=a['ns']<=d["marks"][-1][1] for a in s))
'@ | python -
Get-Content tools/fieldbook/kv-widget.html -Encoding UTF8 -TotalCount 12
```

### Windows 3

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
const fs=require("fs");
const html=fs.readFileSync("tools/fieldbook/timeline.html","utf8");
const captures={};
for(const name of ["pass1","pass2","rk8"])captures[name]=JSON.parse(fs.readFileSync("results/fieldbook/"+name+".json","utf8"));
const js=html.split("<script>")[1].split("</script>")[0].replace("__FIELD_DATA__",JSON.stringify(captures));
const el=(dataset={})=>({dataset,clientWidth:296,setAttribute(k,v){this[k]=v},addEventListener(k,v){this[k]=v},getBoundingClientRect(){return {left:0,width:this.clientWidth}}});
const tags={}, phases=[el(),el(),el()], buttons=[el({run:"pass1"}),el({run:"pass2"}),el({run:"rk8"}),el({view:"full"}),el({view:"decode"})];
const root={querySelector(k){return tags[k] ||= el()},querySelectorAll(k){return k=="button"?buttons:phases}};
const document={getElementById:()=>root},window=el();
eval(js);
const plot=tags["#tl-plot"];
for (const width of [296,913]){
 plot.clientWidth=width;
 window.resize();
 for(const r of buttons.slice(0,3))for(const v of buttons.slice(3)){
   r.click();v.click();
   console.log(width,r.dataset.run,v.dataset.view,plot["aria-valuemax"],tags["#tl-summary"].textContent);
   for (const clientX of [0,width/2,width]){
    plot.pointerdown({clientX});
    for(const key of ["ArrowLeft","ArrowRight","Home","End"])plot.keydown({key,preventDefault(){}});
    if([plot.innerHTML,plot["aria-valuetext"]].join("").match(/undefined|NaN/))throw Error("bad data");
   }
 }
}
'@ | node
```

## 基准与消融章节校验指令

均在 Windows 仓库根目录的 PowerShell 执行。首次直接读 JSONL 受 Windows 默认 GBK 编码影响失败，后续显式指定 UTF-8。Bash 检查只做语法校验，使用本机 Git 所在目录定位可执行程序，未在开发板执行计划中的 32 次消融。

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-ChildItem -Name docs/rk3576-lab
Get-Content -Encoding utf8 results/resident-vs-rk8/summary.csv
Get-Content -Encoding utf8 results/resident-vs-rk8/extended-summary.csv
Get-Content -Encoding utf8 results/resident-vs-rk8/cap4096-summary.csv
Get-Content -Encoding utf8 tools/int8_eval/resident_pair.py
Get-Content -Encoding utf8 tools/int8_eval/resident_pair_report.py
Get-Content -Encoding utf8 results/resident-kv/summary.csv
Get-Content -Encoding utf8 docs/resident-vs-rk8.md -First 65
````

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 tools/int8_eval/resident_pair_report.py -First 165
Get-Content -Encoding utf8 tools/int8_eval/attention_bench.py -Last 95
Get-Content -Encoding utf8 results/resident-vs-rk8/summary.csv -First 5
@'
import json
for f in ("pairs","extended","cap4096"):
    rows=[json.loads(x) for x in open("results/resident-vs-rk8/"+f+".jsonl")]
    print(rows[0].keys())
    print({k:str(v)[:130] for k,v in rows[0].items()})
'@ | python -
````

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import json
from statistics import median
for f in ("pairs","extended","cap4096"):
    rows=[json.loads(x) for x in open("results/resident-vs-rk8/"+f+".jsonl",encoding="utf8")]
    print(rows[0].keys())
    for r in rows:
        if r["length"]!=103: continue
        m=r['marks']
        gaps=[(b[1]-a[1])/1e6 for a,b in zip(m[2:],m[3:])]
        print(f,r["rep"],r["mode"],r["launch"],m[:3],m[-1],sum(gaps)/len(gaps),max(gaps),1+gaps.index(max(gaps)))
    print(all(a['marks'][-1][1] < b['launch'] for a,b in zip(rows,rows[1:])))
'@ | python -
Get-Content -Encoding utf8 tools/int8_eval/resident_pair.py
Get-Content -Encoding utf8 results/resident-kv/summary.csv
Get-Content -Encoding utf8 results/resident-vs-rk8/summary.csv -Tail 6
Get-Content -Encoding utf8 tools/int8_eval/kv_bench.py -First 40
Get-Content -Encoding utf8 docs/resident-kv.md -First 45
````

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 docs/resident-vs-rk8.md -First 68
Get-Content -Encoding utf8 tools/int8_eval/board.py -First 78
Get-Content -Encoding utf8 results/resident-vs-rk8/extended-summary.csv
Get-Content -Encoding utf8 results/resident-vs-rk8/cap4096-summary.csv
Get-ChildItem -Name tools/int8_eval
````

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Get-Content -Encoding utf8 docs/resident-kv-commands.md | Select-String -Pattern 'attention_bench|resident-kv|kv_bench' | Select-Object -First 20
Get-Content -Encoding utf8 tools/int8_eval/board.py | Select-Object -Skip 74 -First 19
Get-Content -Encoding utf8 tools/int8_eval/kv_bench.py | Select-Object -Skip 39 -First 40
Get-Content -Encoding utf8 docs/resident-vs-rk8-commands.md | Select-String -Pattern 'ondemand|performance|0.9.8|1.1.4'
Get-Content -Encoding utf8 docs/rk3576-lab/02-weights.md -First 10
````

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import csv, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, "tools/int8_eval")
from resident_pair_report import check

root = Path("results/resident-vs-rk8")
plans = [
    ("pairs", "", [37, 103, 999, 2023, 4071], ["rk8", "resident"], 24),
    ("extended", "extended-", [103], ["rk8", "resident", "rk8-bound"], 96),
    ("cap4096", "cap4096-", [103], ["rk8"], 24),
]
prompts = {}
count = 0
for name, prefix, lengths, modes, steps in plans:
    groups = defaultdict(dict)
    prev_last = -1
    for line in (root / (name + ".jsonl")).read_bytes().splitlines():
        r = json.loads(line)
        ids = check(r)
        L, mode, rep = r["length"], r["mode"], r["rep"]
        assert prompts.setdefault(L, ids) == ids and r["steps"] == steps
        assert L in lengths and mode in modes
        if mode != "resident":
            cap = 4096 if name == "cap4096" else max(512, 1 << (L + steps - 1).bit_length())
            assert r["context"] == cap
        m = r["marks"]
        ready, first, last = m[1][1], m[2][1], m[-1][1]
        assert prev_last < r["launch"] <= m[0][1]
        prev_last = last
        gaps = [(b[1]-a[1])/1e6 for a, b in zip(m[2:], m[3:])]
        rss = [s[1] for s in r["samples"] if first <= s[0] < last]
        d = (last-first)/1e6
        group = groups[L, mode]
        assert rep not in group
        group[rep] = dict(ttft_ms=(first-ready)/1e6,
                          start_first_ms=(first-r["launch"])/1e6,
                          tpot_ms=d/(steps-1), max_gap_ms=max(gaps),
                          dec_cpu=(m[-1][2]-m[2][2])/d,
                          dec_rss_mib=max(rss)/1024, peak_mib=m[-1][3]/1024)
        if name == "extended" and mode == "resident":
            print("gap", rep, gaps.index(max(gaps))+1, round(max(gaps), 2))
        count += 1

    with (root / (prefix + "summary.csv")).open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    expected = {(L, mode) for L in lengths for mode in modes}
    assert len(summary) == len(expected)
    for line in summary:
        key = int(line["length"]), line["mode"]
        expected.remove(key)
        g = groups[key]
        assert sorted(g) == [0, 1, 2]
        for col in g[0]:
            mid = median(r[col] for r in g.values())
            assert abs(mid-float(line[col])) <= 0.000051, (name, key, col)
    if name == "pairs":
        a, b = groups[103, "rk8"], groups[103, "resident"]
        print("paired ms", [round(a[i]["tpot_ms"]-b[i]["tpot_ms"], 2)
                            for i in range(3)])
assert count == 42
print(count, "runs verified")
'@ | python -B -
Select-String -Path docs/resident-kv-commands.md -Pattern 'attention_bench.py' | Select-Object -First 6
````

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@'
import re
from pathlib import Path
f=Path('docs/rk3576-lab/10-evidence.md')
s=f.read_text(encoding='utf8')
for link in re.findall(r'\]\(([^)]+)\)',s):
    assert (f.parent / link.split('#')[0]).is_file(), link
assert len(re.findall('^## ',s,flags=re.M))==4
print("links / questions OK")
exec(s.split(chr(96)*3+'python')[1].split(chr(96)*3)[0])
'@ | python -B -
$bashPath = 'C:\Program Files\Git\bin\bash.exe'
if (Test-Path -LiteralPath $bashPath) {
    $content = Get-Content -Raw -Encoding utf8 docs/rk3576-lab/10-evidence.md
    $code = [regex]::Match($content,'(?s)```bash\n(.*?)```').Groups[1].Value
    $code | & $bashPath -n
    Write-Output "bash syntax status $LASTEXITCODE"
}
````

````powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$gitPath = (Get-Command git.exe).Source
$bashPath = Join-Path (Split-Path (Split-Path $gitPath)) 'bin\bash.exe'
Write-Output $bashPath
if (Test-Path -LiteralPath $bashPath) {
    $content = Get-Content -Raw -Encoding utf8 docs/rk3576-lab/10-evidence.md
    $code = [regex]::Match($content,'(?s)```bash\r?\n(.*?)```').Groups[1].Value
    if ($code.Length -lt 100) { throw "missing bash" }
    $code | & $bashPath -n
    Write-Output "bash syntax status $LASTEXITCODE"
}
````
