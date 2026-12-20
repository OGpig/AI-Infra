# Qwen C++ 调度详解与面试手册增补记录

[打开讲义](qwen-cpp-scheduling.html) · [打开面试手册](ai-infra-interview.html) · [讲义源文件](../tools/interview/guide)

## 复现范围

基于提交 31655cf 的 src/cpp 和 [混合量化板测](int8-mixed.md)。两份 HTML 分别内嵌自己的内容，放在同一目录即可互相跳转。读讲义无需编译器、模型或网络。C++ 全文覆盖从 main.cpp、quantize.cpp 进入的项目实现及本地头文件。厂商库内部和其他独立程序不在这条调用链里。

本次所有命令均在 Windows 工作树运行。未连接虚拟机和开发板，未改动 C++ 和板端测量文件。图中 3 轮 w60 数据取自 [bench.jsonl](../results/int8-mixed/bench.jsonl)。示意图说明代码依赖，设备实际负载取自整机滑窗。5712 次为按控制流推算的正式请求 API 调用数。

## 构建与检查

从仓库根目录运行下列命令。讲义构建只需 Node.js。面试手册的图标和两组检查使用 [初版安装记录](ai-infra-interview-commands.md) 中的 lucide 和 playwright-core 依赖，界面测试使用本机 Edge。

~~~powershell
node tools/interview/guide/build.cjs
node tools/interview/build.cjs
node tools/interview/guide/check.cjs
node tools/interview/check_page.cjs
~~~

检查覆盖 41 讲、178 处代码、30 个跨页链接的目标、源码定位、矩阵手算、各轮采样与输出、五种页面宽度及原题库功能。初次跨页测试发现首页矩阵题落在参数说明，链接已改到可手算的矩阵例子。源码采用构建时快照，未来更新 C++ 后应核对行号和讲义描述，再生成页面。

## 本次 Windows PowerShell 终端记录

按工作内容分组，保留检查、首次失败和重试。编辑使用补丁工具。

### 主流程

~~~powershell
git status --short --branch; git log -4 --oneline; git branch -avv --sort=-committerdate | Select-Object -First 14; Get-ChildItem -Recurse -File src/cpp | Select-Object FullName,Length; Get-ChildItem tools/interview; Get-ChildItem -Name -Path AGENTS.md,tools/AGENTS.md,docs/AGENTS.md -ErrorAction SilentlyContinue
$i=0; Get-Content src/cpp/main.cpp -Encoding UTF8 | ForEach-Object { '{0,4} {1}' -f (++$i), $_ }; Get-ChildItem results/int8-mixed -Name; Get-Content results/int8-mixed/bench.jsonl -First 1 -Encoding UTF8 | ForEach-Object {$_.Substring(0,[Math]::Min($_.Length,2100))}; git ls-files src/cpp
$files='src/cpp/quantize.cpp','src/cpp/npu/pack_format.hpp','src/cpp/io/tokenizer.hpp','src/cpp/io/safetensors.hpp','src/cpp/base/profiling.hpp','src/cpp/model/qwen.hpp','src/cpp/npu/backend.hpp'; foreach($f in $files){$f; Select-String -Path $f -Pattern '(^\s*(static |inline |void |int |bool |auto |float |const |class |struct |std::)|#pragma|for \(int |\w+\(const )' | Where-Object {$_.Line -match '\(|#pragma|struct |class ' } | ForEach-Object {"$($_.LineNumber) $($_.Line.Trim())"}}; Get-Content results/int8-mixed/w60.tsv -First 11; Get-Content results/int8-mixed/mixed-examples.json -Encoding utf8 -First 12; git ls-remote --heads origin main codex/int8-mixed-policy
$i=0; Get-Content src/cpp/quantize.cpp -Encoding utf8 | ForEach-Object { '{0,4} {1}' -f (++$i), $_ } | Select-Object -Skip 36; Get-Content -Encoding utf8 src/cpp/io/tokenizer.hpp | Select-Object -Skip 275; Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 134 -First 60; Get-Content src/cpp/model/qwen.hpp -Encoding utf8 | Select-Object -Skip 402 -First 57; node -e "let x=require('fs').readFileSync('results/int8-mixed/bench.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(x=>x.name==='w60'); console.log(Object.keys(x[0]),x[0].marks,x[0].argv,require('./results/int8-mixed/mixed-examples.json').find(x=>x.name==='w60'));console.log(require('./results/int8-mixed/cases.json').long?.text?.slice(0,300));"
Get-Content -Encoding utf8 tools/interview/build.cjs; Get-Content src/cpp/base/quant.hpp -Encoding UTF8; Get-Content results/int8-mixed/cases.json -First 9 -Encoding utf8 | ForEach-Object { $_.Substring(0,[Math]::Min($_.Length,330)) }; node -e "let x=require('fs').readFileSync('results/int8-mixed/bench.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(x=>x.name==='w60'); console.log(x[0].launch,x[0].samples[0],x[0].log?.slice?.(-1100))"; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 102 -First 73; Get-Content src/cpp/npu/backend.hpp -Encoding UTF8 | Select-Object -Skip 283 -First 44; git status --short; Test-Path build/infra-handbook/node_modules/playwright-core
$i=0; Get-Content src/cpp/npu/backend.hpp -Encoding UTF8 | ForEach-Object { '{0,4} {1}' -f (++$i), $_ } | Select-Object -Skip 227 -First 47; Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 328 -First 76; Get-Content src/cpp/base/profiling.hpp -Encoding utf8 | Select-Object -Skip 60 -First 47; Select-String -Path results/int8-mixed/w60.tsv -Pattern '\swa' | Select-Object -First 4; Get-Content -Encoding utf8 tools/interview/study.js | Select-Object -Skip 145 -First 62; rg -n 'fopenmp|taskset|w60' docs/int8-mixed-commands.md | Select-Object -First 7
Select-String -Path results/int8-mixed/w60.tsv -Pattern '\swa' | Select-Object -First 4; Get-Content -Encoding UTF8 src/cpp/base/profiling.hpp | Select-Object -Skip 65 -First 37; Select-String -Path tools/int8_eval/board.py -Pattern 'samples|monotonic|rknpu|VmRSS|avail|loads'; Get-Content src/cpp/npu/pack_format.hpp -Encoding UTF8 | Select-Object -Skip 43 -First 25; Get-Content src/cpp/io/safetensors.hpp -Encoding UTF8 | Select-Object -Skip 36 -First 33
node -e "for(const f of ['backend','model']){const data=require('./tools/interview/guide/'+f+'.json'); console.log(data.map(q=>q.title)); console.log(data[0]);}"; Get-ChildItem tools/interview/guide -Name
Get-ChildItem tools/interview/guide | Select-Object Name,Length; Get-Content build/infra-handbook/practice.log -Encoding utf8; node -e "for(const f of ['workers','practice','primers']){const d=require('./tools/interview/guide/'+f+'.json');console.log(Array.isArray(d)?d.map(t=>t.title):Object.values(d)[0])}"
node --check tools/interview/guide/guide.js; node tools/interview/guide/build.cjs
node -e "const data=require('./tools/interview/guide/practice.json'); for(const [id,p] of Object.entries(data))console.log(id,p[1]); console.log(Object.keys(require('./tools/interview/guide/primers.json')));"; git status --short; Get-Content tools/interview/check_page.cjs -Encoding utf8 -First 48
node tools/interview/build.cjs; node tools/interview/check_page.cjs
node tools/interview/guide/check.cjs
node -e "for(const f of ['backend','model','workers']){let list=require('./tools/interview/guide/'+f+'.json');for(const p of list) console.log(p.title,' ',p.blocks.map(b=>b[0]).join(' / ')); if(f==='workers')console.log(list[9]);}"; git diff --stat; git diff 31655cf --stat -- src/cpp; git status --short --untracked-files=all
node tools/interview/build.cjs; node tools/interview/guide/build.cjs; node tools/interview/guide/check.cjs
node -e "let arr=require('fs').readFileSync('results/int8-mixed/bench.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(t=>t.name==='w60'); for(const t of arr){console.log(t.trial,t.samples.length,t.samples.filter(x=>x[0]>t.marks[1][1]&&x[0]<=t.marks.at(-1)[1]).length,t.samples.at(-1),Math.max(...t.samples.map(r=>r[3])))};console.log(require('./tools/interview/guide/workers.json')[2],require('./tools/interview/guide/backend.json')[9])"; Get-Content tools/interview/guide/entry.json -Encoding utf8 -TotalCount 12; Get-Content src/cpp/npu/backend.hpp -Encoding UTF8 | Select-Object -Skip 46 -First 69; Get-Content tools/interview/guide/start.json -Encoding UTF8 -TotalCount 15
node tools/interview/guide/build.cjs; node tools/interview/guide/check.cjs; node tools/interview/check_page.cjs
Get-Content build/infra-handbook/practice.log -Encoding UTF8 -Raw
~~~

### 主干与前向

~~~powershell
$i=0; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ }; Get-Content -Encoding utf8 docs/int8-mixed.md
$i=0; Get-Content -Encoding utf8 src/cpp/main.cpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ }; $i=0; Get-Content -Encoding utf8 src/cpp/model/qwen.hpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ } | Select-Object -Skip 350 -First 38; Get-Content results/int8-mixed/w60.tsv -TotalCount 15; Get-Content results/int8-mixed/bench.jsonl -TotalCount 1 -Encoding utf8 | ForEach-Object { $_.Substring(0,800) }
python -B -c "import json; b=next(r for r in map(json.loads,open('results/int8-mixed/bench.jsonl',encoding='utf8')) if r['name']=='w60'); print(b['argv'],b['ids']); x=list(map(int,b['argv'][b['argv'].index('--ids')+1].split(','))); print([(i,x[i],x[i]*896) for i in [0,1,63,64,65,102]])"; $i=0; Get-Content -Encoding utf8 src/cpp/npu/backend.hpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ } | Select-String 'mcap|decode_m1|void gemm|run\(|m_eff|mctx|qkv|memset|m_req|m <|row0'; Get-Content results/int8-mixed/w60.tsv | Select-String 'wa' | Select-Object -First 8
$i=0; Get-Content -Encoding utf8 src/cpp/npu/backend.hpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ } | Select-Object -Skip 133 -First 124; $i=0; Get-Content -Encoding utf8 src/cpp/npu/backend.hpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ } | Select-Object -Skip 404 -First 70
python -B -c "import json,pathlib; x=json.load(open('tools/interview/guide/model.json',encoding='utf8')); blocks=[b for t in x for b in t['blocks']]; assert all(len(t['quiz'])==2 and 3<=len(t['blocks'])<=6 for t in x); assert all(len(b)==3 and b[1].count(chr(96))%2==0 for b in blocks); refs=[b[2].split(':') for b in blocks]; assert all(1<=int(r.split('-')[0])<=int(r.split('-')[1])<=len(pathlib.Path('src/cpp',f).read_text(encoding='utf8').splitlines()) for f,r in refs); print(len(x),len(blocks),24*126*1024,3*64*4864*4)"
~~~

### NPU 后端

~~~powershell
foreach ($f in 'npu/backend.hpp','base/quant.hpp') { $n=0; Get-Content -Encoding UTF8 "src/cpp/$f" | ForEach-Object { '{0,4} {1}' -f (++$n),$_ } }
foreach ($f in 'main.cpp','model/qwen.hpp','base/profiling.hpp','npu/pack_format.hpp') { $f; $n=0; Get-Content -Encoding UTF8 "src/cpp/$f" | ForEach-Object { '{0,4} {1}' -f (++$n),$_ } | Select-String 'pack|npu|proj|qkv|prewarm|warm|split|gate|Mcap|mcap|mixed|affine|nseg|kseg|by_n|call|decode|head' }; Get-Content -Encoding UTF8 results/int8-mixed/w60.tsv -TotalCount 25; Get-Content -Encoding UTF8 docs/int8-mixed.md | Select-Object -Last 15
foreach ($f in 'model/qwen.hpp','npu/pack_format.hpp','quantize.cpp') { $f; $n=0; Get-Content -Encoding UTF8 "src/cpp/$f" | ForEach-Object { '{0,4} {1}' -f (++$n),$_ } | Select-String -Context 3,6 'begin == 1|down",|npu_.gemm|\.nseg|\.kseg|L[0-9]|qkv|pack->|policy\(|.correction\(' }
$n=0; Get-Content -Encoding UTF8 src/cpp/main.cpp | ForEach-Object { '{0,4} {1}' -f (++$n),$_ } | Select-Object -Skip 235 -First 105; $n=0; Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | ForEach-Object { '{0,4} {1}' -f (++$n),$_ } | Select-Object -Skip 132 -First 34; Get-Content -Encoding UTF8 results/int8-mixed/bench.jsonl -TotalCount 1 | ForEach-Object { $_.Substring(0,640) }
python -B -c "import json,pathlib; root=pathlib.Path('src/cpp'); q=json.loads(pathlib.Path('tools/interview/guide/backend.json').read_text('utf8')); b=[x for t in q for x in t['blocks']]; refs=[(s[0],*map(int,s[1].split('-'))) for s in (item[2].split(':') for item in b)]; assert all(1<=a<=z<=len((root/f).read_text('utf8').splitlines()) for f,a,z in refs); print(len(q),len(b)); d=next(j for j in map(json.loads,open('results/int8-mixed/bench.jsonl',encoding='utf8')) if j['name']=='w60'); print(d.keys());print(d['n'],len(d['ids']),d['argv'][-18:])"
python -B -c "import json; rows=[j for j in map(json.loads,open('results/int8-mixed/bench.jsonl',encoding='utf8')) if j['name']=='w60']; print(rows[0]['log'][-2000:]);print([str(x['log']).count('23088') for x in rows])"
~~~

### 并行调度与选词

~~~powershell
$i=0; Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ }
foreach ($f in @('src/cpp/npu/backend.hpp','src/cpp/main.cpp')) { $i=0; Get-Content -Encoding UTF8 $f | ForEach-Object { '{0,4} {1}' -f (++$i),$_ } }; Select-String -Path docs/int8-mixed.md,docs/int8-mixed-commands.md -Pattern 'w60|fopenmp|infer |head-threads|--steps|103' -Encoding UTF8
$i=0; Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ } | Select-Object -Skip 360; $i=0; Get-Content -Encoding UTF8 src/cpp/main.cpp | ForEach-Object { '{0,4} {1}' -f (++$i),$_ } | Select-Object -First 140; Get-Content -Encoding UTF8 results/int8-mixed/w60.tsv | Select-Object -First 20; Select-String -Path tools/int8_eval/board.py -Pattern 'threads|topk|m1|w60|cores' -Context 2,3
python -B -c "import json; d=[x for x in map(json.loads,open('results/int8-mixed/bench.jsonl',encoding='utf-8')) if x['name']=='w60']; print(d[0].keys()); print(d[0]['marks']); print([(r['trial'],[k for k in r if k not in ('samples','marks')]) for r in d]); print(151936*896, 151936*896*2/1048576, 256*896, 24*25*8+24*38)"
python -B -c "import json; r=next(d for d in map(json.loads,open('results/int8-mixed/bench.jsonl',encoding='utf-8')) if d['name']=='w60');print(r['argv']);print(r['log']);print((3583482444757-3583410958071)/1e6,(3584991679711-3583410958071)/23e6)"
~~~

### 面试题详解与导读

~~~powershell
Get-Content -Encoding utf8 tools/interview/build.cjs -TotalCount 18; Get-Content -Encoding utf8 tools/interview/*.txt | Group-Object { ($_ -split '§')[0] } | ForEach-Object { $_.Name; $_.Group | Select-Object -First 3 | ForEach-Object { ($_ -split '§')[3] } }
Get-Content -Encoding UTF8 tools/interview/study.js -TotalCount 22; Get-Content -Encoding UTF8 tools/interview/build.cjs -TotalCount 45; python -B -c "import re,json,pathlib; rows=json.loads(re.search('<script type=.application/json. id=.content.>(.*?)</script>',pathlib.Path('docs/ai-infra-interview.html').read_text('utf8'),re.S)[1])['qs']; objs={r['id']:r for r in rows}; ids=re.findall(r'[a-z]+-\d+',pathlib.Path('tools/interview/study.js').read_text('utf8').split('const stages=')[1].split('];')[0]); print(len(ids)); [print(k,objs[k]) for k in ids]"
python -X utf8 -B -c "import re,json,pathlib; rows=json.loads(re.search('<script type=.application/json. id=.content.>(.*?)</script>',pathlib.Path('docs/ai-infra-interview.html').read_text('utf8'),re.S)[1])['qs']; objs={r['id']:r for r in rows}; ids=re.findall(r'[a-z]+-\d+',pathlib.Path('tools/interview/study.js').read_text('utf8').split('const stages=')[1].split('];')[0]); print(len(ids)); [print(k,objs[k]) for k in ids]"
python -X utf8 -B -c "import json,pathlib,re; p=pathlib.Path('tools/interview'); data=json.loads((p/'guide/practice.json').read_text('utf8')); ids=re.findall(r'[a-z]+-\d+',(p/'study.js').read_text('utf8').split('const stages=')[1].split('];')[0]); assert list(data)==ids and len(ids)==30; sizes=[len(''.join(x)) for x in data.values()]; print(len(ids),min(sizes),max(sizes),sum(sizes))"
~~~

### 版本记录

~~~powershell
git add -- README.md docs/ai-infra-interview.html docs/qwen-cpp-scheduling.html docs/qwen-cpp-scheduling-commands.md tools/interview/build.cjs tools/interview/layout.html tools/interview/study.js tools/interview/style.css tools/interview/guide
git diff --cached --stat; git diff --cached --check
git commit -m "Trace Qwen INT8 scheduling through C++ source and expand interview explanations"
git push origin codex/infra-interview-handbook
git status --short --branch; git rev-parse HEAD; git ls-remote origin refs/heads/codex/infra-interview-handbook
~~~
