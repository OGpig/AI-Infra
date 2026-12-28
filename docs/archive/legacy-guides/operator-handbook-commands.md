# 端侧大模型推理手册的制作与验证

[交互版](operator-handbook.html) · [打印版](../output/pdf/operator-handbook.pdf) · [PDF 导出脚本](../tools/operator_handbook.cjs)

本次使用 Windows 本地仓库，未连接虚拟机或开发板重测。手册中的板端数据均来自已有实验，复现实验请查各章链接。正文单文件维护，不依赖外部资源加载内容。导出使用本机 Edge 和项目早前安装的 playwright-core。版面与交互的临时验证文件位于 build/operator-handbook。新环境可安装 playwright-core 后直接执行 node tools/operator_handbook.cjs。

## Windows · 专题资料检查

```powershell
Get-Content -Raw -Encoding UTF8 docs/hf-cpu-to-int8-retrospective.md
Get-Content -Raw -Encoding UTF8 docs/int8-eval-dec14.md; Select-String -Path src/cpp/base/quant.hpp,src/cpp/npu/backend.hpp,src/cpp/model/qwen.hpp,src/cpp/main.cpp,src/cpp/quantize.cpp,src/cpp/npu/pack_format.hpp -Pattern 'to_quant_native|set_core_mask|set_io_mem|gemm_once|void gemm\(|Mbuf|mcap|void init|topk_head|greedy\(|int rerank|ru_majflt|prefetch_embed\(|if \(fused_qkv_|par_gate_up_|kseg|nseg|discard_uploads|prefill.*kbatch'
Get-Content -Encoding UTF8 src/cpp/base/quant.hpp | Select-Object -First 124; Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 142 -First 152; Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | Select-Object -Skip 664 -First 43; (Get-ChildItem results/exp*).name; Get-Content results/int8-mixed/w60.tsv -First 8
Select-String -Encoding UTF8 -Path docs/worklog-20261209.md,docs/exp-20261208-cpu-to-npu-journey.md -Pattern '1.123|0.806|0.117|0.208|153.7|14.5 s|138.3|16.05|25%' | Select-Object -First 35; Select-String -Path third_party/rknn/include/rknn_matmul_api.h -Pattern 'RK3576' | Select-Object -First 15; Get-Content -Encoding UTF8 results/exp-20261209-head-rerank-pagefault.json | Select-Object -First 42; Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 430 -First 44
Get-Content third_party/rknn/include/rknn_matmul_api.h | Select-Object -Skip 368 -First 23; Get-Content results/exp-20261209-fuse-qkv.json -Encoding UTF8 | Select-Object -First 48; Get-Content src/cpp/npu/backend.hpp -Encoding UTF8 | Select-Object -Skip 304 -First 42; Get-Content -Encoding UTF8 docs/int8-mixed.md | Select-Object -First 26; Get-Content src/cpp/model/qwen.hpp -Encoding UTF8 | Select-Object -Skip 213 -First 42
Get-Content third_party/rknn/include/rknn_matmul_api.h | Select-Object -Skip 390 -First 32; Get-Content -Encoding UTF8 docs/worklog-20261209.md | Select-Object -Skip 583 -First 20; Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 70 -First 59
@'
from pathlib import Path
import re
s=Path('build/operator-handbook/kernel.html').read_text(encoding='utf8')
for target in re.findall(r'href="([^"]+)"',s):
    filename,_,line=target.partition('#L')
    file=Path('docs')/filename
    assert file.is_file(),target
    if line: assert int(line)<=len(file.read_text(encoding='utf8').splitlines()), target
assert s.count('<h3>')==s.count('<details>')==s.count('<ul class="tasks">')==5
print('kernel links/checklists OK')
'@ | python -B -
Get-Content -Encoding UTF8 docs/int8-affine.md,docs/int8-mixed.md

Select-String -Path docs/quant-report-20261209.md,docs/int8-eval-dec14.md,docs/hf-cpu-to-int8-retrospective.md -Pattern 'W4|INT4|SmoothQuant|AWQ|错误|溢出' -Encoding utf8 | Format-Table Path,LineNumber,Line -Wrap -AutoSize; Select-String -Path src/cpp/quantize.cpp,src/cpp/npu/backend.hpp,src/cpp/base/quant.hpp -Pattern 'affine|z_w|scale_a|zero|center|z_w|row_sum|4096|mix-policy' -Encoding utf8 | ForEach-Object { "$($_.Filename) $($_.LineNumber) $($_.Line)" }

Get-Content -Encoding UTF8 docs/quant-report-20261209.md -First 62; Get-Content -Encoding UTF8 src/cpp/base/quant.hpp -First 95; Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 213 -First 73; Get-Content -Encoding UTF8 results/int8-mixed/summary.json -First 108; Get-Content -Encoding UTF8 results/int8-affine/summary.json -First 60

python -B -c "import json;a=json.load(open('results/int8-mixed/summary.json'));print(a['w60'].keys());print(a['w60'].get('performance')); print(a['w60']['calibration']);print([(i,k['quality']['all_zh']['ppl'],k['quality']['all']['ppl']) for i,k in a.items() if 'quality' in k]); print((127*191)*(8/255)/127)"; Get-Content -Encoding UTF8 results/int8-mixed/w60.tsv -First 15; Select-String -Path tools/int8_eval/mixed_calibrate.py -Pattern 'def |affine' -Encoding UTF8 | ForEach-Object { "$($_.LineNumber) $($_.Line)" }; Get-Content -Encoding UTF8 docs/int8-eval-dec14.md | Select-String -Pattern 'W4' | Select-Object -First 5

python -B -c "import json;a=json.load(open('results/int8-mixed/summary.json'));print(a['w60']['timing'])"; Select-String -Path results/int8-mixed/w60.tsv -Pattern 'wa' | Select-Object -First 4; Get-Content -Encoding UTF8 docs/hf-cpu-to-int8-retrospective.md | Select-String -Pattern 'W4|GPTQ|SmoothQuant' | Select-Object -First 12

python -B -c "import json;a=json.load(open('results/int8-mixed/summary.json'));print([(k,v['timing']['ttft'],v['timing']['tpot'],v['timing']['dec_rss']) for k,v in a.items()])"; Get-Content -Encoding UTF8 results/exp-20261208-w4a8-vs-w8a8.json -First 38; Get-Content -Encoding UTF8 results/exp-20261209-awq-gptq-perrow.json -First 38

Get-Content -Encoding UTF8 docs/hf-cpu-to-int8-retrospective.md | Select-String 'Smooth|平滑|迁移|Hessian|回退|scale' | Select-Object -Last 10; Get-Content -Encoding UTF8 docs/p5-smoothquant-implementation.md -First 14; Get-Content -Encoding UTF8 results/int8-mixed/w60.tsv | Group-Object { ($_ -split '\s+')[1] } | Select-Object Name,Count

Get-Content -Encoding UTF8 results/exp-20261209-per-token-scale-and-warmup.json -First 48; Get-Content -Encoding UTF8 results/exp-20261207-p5-smoothquant.json -First 49
Get-Content -Encoding utf8 docs/paged-lab.md,docs/serving-lab.md

Get-Content -Encoding utf8 results/paged-lab/summary.csv,results/serving-lab/summary.csv,results/serving-lab/eviction.csv; Select-String -Path tools/int8_eval/serving_lab.cpp,src/cpp/model/kv_cache.hpp,src/cpp/model/qwen.hpp,src/cpp/npu/backend.hpp -Pattern 'void prepare|void fork_prefix|share_prefix|void decode|run_decode|void prefill|NPU.*M4|serve_small|admit\(|release\(|strict|sweep|DecodeRow|row.position|step_batch\(' | ForEach-Object { $_.Filename + ' ' + $_.LineNumber + ' ' + $_.Line.Trim() }

Get-Content -Encoding UTF8 tools/int8_eval/serving_lab.cpp | Select-Object -Skip 80 -First 128; Get-Content -Encoding UTF8 src/cpp/model/kv_cache.hpp | Select-Object -Skip 110 -First 76; Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 229 -First 36
```

## Windows · 浏览器测试脚本

以下内容保存为 build/operator-handbook/test.cjs 供本次验证。检查搜索、手机目录、勾选进度和两个交互示例。

```javascript
const {chromium}=require('../infra-handbook/node_modules/playwright-core');
const {pathToFileURL}=require('url'),path=require('path'),fs=require('fs'),assert=require('assert');
(async()=>{const b=await chromium.launch({channel:'msedge',headless:true});try{
const p=await b.newPage({viewport:{width:1360,height:840}}),e=[];p.setDefaultTimeout(4000);
p.on('pageerror',x=>e.push(String(x)));
await p.goto(pathToFileURL(path.resolve('docs/operator-handbook.html')).href);
const missing=await p.evaluate(()=>Array.from(document.links,x=>x.getAttribute('href')).filter(x=>x.startsWith('#')&&!document.getElementById(x.slice(1))));
assert.deepEqual(missing,[]);assert.equal(await p.locator('article').count(),22);assert.equal(await p.locator('details').count(),22);
await p.screenshot({path:'build/operator-handbook/desk.png'});
await p.locator('#task-1').check();await p.reload();assert(await p.locator('#task-1').isChecked());p.on('dialog',d=>d.accept());await p.click('#reset');assert(!await p.locator('#task-1').isChecked());
await p.selectOption('#promptN','999');await p.selectOption('#outN','12');assert((await p.innerText('#shapeResult')).includes('1010'));
await p.selectOption('#benchN','4071');assert((await p.innerText('#benchBars')).includes('28.8%'));
await p.fill('#search','零点补偿');await p.press('#search','Enter');await p.waitForTimeout(100);assert(p.url().includes('#'));await p.fill('#search','');
await p.click('article#intro-1 summary');assert(await p.isVisible('#intro-1 details p'));
await p.setViewportSize({width:390,height:844});await p.evaluate(()=>scrollTo(0,0));await p.screenshot({path:'build/operator-handbook/phone.png'});
await p.click('#menu');await p.click('nav a[href="#res"]');assert(!await p.isVisible('nav'));assert(await p.evaluate(()=>document.body.scrollWidth<=innerWidth));
await p.locator('#benchLab').scrollIntoViewIfNeeded();await p.screenshot({path:'build/operator-handbook/phonechart.png'});assert.deepEqual(e,[]);console.log('validated 22 sections, links, progress persistence, reset, search, self-tests, shape/benchmark controls, 390px layout');
}finally{await b.close()}})().catch(e=>{console.error(e);process.exit(1)})
```

## Windows · 终端记录

按操作顺序保留制作过程中的初始检查、依赖路径更正、打印版修订及最后提交。首次检查链接时本页尚未生成，最后随手册一起检查。源码和文档用补丁编辑。

### 1

```powershell
git status --short --branch; git log -4 --oneline; Get-ChildItem docs -File | Select-Object Name,Length; Get-ChildItem results -Directory | Select-Object Name; Get-Location; Get-Command python,node,msedge -ErrorAction SilentlyContinue | Select-Object Source
```

### 2

```powershell
Get-Content -Encoding utf8 -Raw 'C:/Users/ADMIN/.codex/plugins/cache/openai-primary-runtime/visualize/1.1.0/skills/visualize/SKILL.md'; git switch -c codex/operator-handbook; New-Item -ItemType Directory -Force build/operator-handbook | Select-Object FullName; python -c "import importlib.util as u;print({n:bool(u.find_spec(n)) for n in ['playwright','bs4','fitz','PIL','markdown','mistune','markdown_it']})"; Get-ChildItem -Path 'C:/Program Files/Google/Chrome/Application/chrome.exe','C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe' -ErrorAction SilentlyContinue | Select-Object FullName; Get-ChildItem -File -Recurse src/cpp | Select-Object -ExpandProperty FullName
```

### 3

```powershell
Get-Content -Encoding utf8 -Raw 'C:/Users/ADMIN/.codex/plugins/cache/openai-bundled/visualize/1.1.0/skills/visualize/SKILL.md'; Get-Content -Encoding utf8 docs/qwen-cpp-scheduling-commands.md | Select-String 'playwright|chrome|msedge' | Select-Object -First 6; Get-ChildItem -Path results -Directory | ForEach-Object { $_.Name; (Get-ChildItem $_ -File).Name -join ' ' }
```

### 4

```powershell
Test-Path build/infra-handbook/node_modules/playwright-core; Get-Content docs/int8-eval-dec14.md -Encoding utf8 -First 85; Get-Content docs/long-context-memory.md -Encoding utf8 -First 100; Get-Content results/kv-ablate/summary.csv -First 17; Get-Content results/resident-kv/summary.csv; Get-Content -Encoding utf8 docs/kv-contention.md -First 42
```

### 5

```powershell
Get-Content -Encoding utf8 docs/long-context-memory.md -First 37; Import-Csv results/kv-ablate/summary.csv | Where-Object suite -eq 'short' | Format-Table mode,runs,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms; Get-Content results/attention-npu/summary.csv; Get-Content -Encoding utf8 docs/int8-mixed.md | Select-Object -First 20; Get-Content -Encoding utf8 src/cpp/io/tokenizer.hpp | Select-String 'encode\(|chat|IM_START|special|system|你好'; git ls-files '*ipynb' | Select-Object -First 10
```

### 6

```powershell
Get-Content -Encoding utf8 docs/long-context-memory.md | Select-Object -Skip 37 -First 9; Import-Csv results/kv-ablate/summary.csv | Where-Object suite -eq 'short' | Select-Object mode,runs,ttft_ms,tpot_ms,pre_attn_ms,dec_attn_ms | ConvertTo-Csv; Get-Content -Encoding utf8 docs/kv-ablation.md | Select-String -Pattern '单线程|三轮|PPL|103 输入|103 个' | Select-Object -First 9; Get-Content -Encoding utf8 docs/exp-direct-matmul-review.md | Select-Object -First 25; Get-Content -Encoding utf8 docs/hf-cpu-to-int8-retrospective.md | Select-String '^#|纯 CPU|DeepInfer' | Select-Object -First 32; node -e "const x=require('./results/int8-dec14/cases.json'); console.log(Object.keys(x),x.short,x.long.slice(0,35));"
```

### 7

```powershell
Get-Content -Raw -Encoding utf8 build/operator-handbook/quant.html
```

### 8

```powershell
Get-Content -Raw -Encoding utf8 build/operator-handbook/serving.html
```

### 9

```powershell
Get-Content -Raw -Encoding utf8 build/operator-handbook/kernel.html
```

### 10

```powershell
Get-Content -Encoding utf8 docs/long-context-memory.md | Select-Object -Skip 46 -First 8; Get-Content -Encoding utf8 docs/hf-cpu-to-int8-retrospective.md | Select-Object -Skip 20 -First 15; Get-ChildItem build/operator-handbook | Select-Object Name,Length
```

### 11

```powershell
Get-Content -Encoding utf8 docs/long-context-memory.md | Select-Object -Skip 53 -First 3; Get-Content src/cpp/model/qwen.hpp -Encoding utf8 | Select-String 'void rope' -Context 0,16; Get-Content docs/int8-eval-dec14.md -Encoding utf8 | Select-Object -Skip 84 -First 14
```

### 12

```powershell
Get-Content -Raw -Encoding utf8 results/resident-kv/summary.csv
```

### 13

```powershell
Get-Content -Encoding utf8 results/resident-kv/boundary.jsonl -Last 1
```

### 14

```powershell
@'
import pathlib,re,subprocess
p=pathlib.Path('docs/operator-handbook.html')
s=p.read_text(encoding='utf-8')
files=set(subprocess.check_output(['git','ls-files'],encoding='utf-8').splitlines())
for link in set(re.findall(r'href="([^"]+)"',s)):
 if link.startswith(('http','#')):continue
 f=(p.parent/link.split('#')[0]).resolve()
 if not f.is_file() or f.relative_to(pathlib.Path.cwd()).as_posix() not in files: print('check:',link)
print(len(s),len(re.findall('[一-龥]',s)),s.count('<details>'),s.count('type="checkbox"'),s.count('<table>'))
'@ | python -
node build/operator-handbook/test.cjs
```

### 15

```powershell
Get-Content -Encoding utf8 build/operator-handbook/*commands.txt | Select-Object -First 9; Get-Content .gitignore | Select-String -Pattern 'pdf|docs'; Get-Content -Encoding utf8 docs/hf-cpu-to-int8-retrospective.md | Select-String 'DeepInfer|重叠|双缓冲|多线程' | Select-Object -Last 5
```

### 16

```powershell
Get-Content -Raw -Encoding utf8 'C:/Users/ADMIN/.codex/plugins/cache/openai-primary-runtime/pdf/26.1123.11515/skills/pdf/SKILL.md'
```

### 17

```powershell
Get-Command pdftoppm -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source; New-Item -ItemType Directory -Force output/pdf,build/operator-handbook/preview | Select-Object FullName; git check-ignore -v output/pdf/operator-handbook.pdf; Get-ChildItem -Path 'C:/Users/ADMIN/.codex/plugins/cache/openai-primary-runtime/pdf' -Recurse -Filter pdftoppm.exe | Select-Object FullName
```

### 18

```powershell
$env:NODE_PATH=(Resolve-Path build/infra-handbook/node_modules).Path
node tools/operator_handbook.cjs
if ($LASTEXITCODE -ne 0) {throw 'print failed'}
pdftoppm -scale-to 340 -png output/pdf/operator-handbook.pdf build/operator-handbook/preview/page
@'
import fitz,math
from PIL import Image,ImageDraw
from pathlib import Path
doc=fitz.open('output/pdf/operator-handbook.pdf')
grid=Image.new('RGB',(5*184,math.ceil(len(doc)/5)*263),'#b7c7c6')
draw=ImageDraw.Draw(grid)
print('pages',len(doc),'outline',len(doc.get_toc()),'local links',sum('file:' in l.get('uri','') for p in doc for l in p.get_links()))
for i,p in enumerate(doc):
 img=Image.open(f'build/operator-handbook/preview/page-{i+1:02}.png')
 img.thumbnail((178,241))
 x=i%5*184;y=i//5*263
 grid.paste(img,(x,y))
 draw.text((x+8,y+241),str(i+1)+' '+str(len(p.get_text())),fill='black')
grid.save('build/operator-handbook/grid.png')
'@ | python -
```

### 19

```powershell
$env:NODE_PATH=(Resolve-Path build/infra-handbook/node_modules).Path
node tools/operator_handbook.cjs
if ($LASTEXITCODE -ne 0) {throw 'print failed'}
pdftoppm -scale-to 340 -png output/pdf/operator-handbook.pdf build/operator-handbook/preview/page
@'
import pymupdf as fitz,math
from PIL import Image,ImageDraw
from pathlib import Path
doc=fitz.open('output/pdf/operator-handbook.pdf')
grid=Image.new('RGB',(5*184,math.ceil(len(doc)/5)*263),'#b7c7c6')
draw=ImageDraw.Draw(grid)
print('pages',len(doc),'outline',len(doc.get_toc()),'local links',sum('file:' in l.get('uri','') for p in doc for l in p.get_links()))
for i,p in enumerate(doc):
 img=Image.open(f'build/operator-handbook/preview/page-{i+1:02}.png')
 img.thumbnail((178,241))
 x=i%5*184;y=i//5*263
 grid.paste(img,(x,y))
 draw.text((x+8,y+241),str(i+1)+' '+str(len(p.get_text())),fill='black')
print([len(p.get_text()) for p in doc]);grid.save('build/operator-handbook/grid.png')
'@ | python -
```

### 20

```powershell
python -c "import pymupdf as f;d=f.open('output/pdf/operator-handbook.pdf');print([(p.number+1,p.get_text()[:55]) for p in d]);print('pdf MB',len(open('output/pdf/operator-handbook.pdf','rb').read())/1e6)"
```

### 21

```powershell
$env:NODE_PATH=(Resolve-Path build/infra-handbook/node_modules).Path
node tools/operator_handbook.cjs
if ($LASTEXITCODE -ne 0) {throw 'print failed'}
pdftoppm -scale-to 340 -png output/pdf/operator-handbook.pdf build/operator-handbook/preview/page
@'
import pymupdf as fitz,math
from PIL import Image,ImageDraw
from pathlib import Path
doc=fitz.open('output/pdf/operator-handbook.pdf')
grid=Image.new('RGB',(5*184,math.ceil(len(doc)/5)*263),'#b7c7c6')
draw=ImageDraw.Draw(grid)
print('pages',len(doc),'outline',len(doc.get_toc()),'local links',sum('file:' in l.get('uri','') for p in doc for l in p.get_links()))
for i,p in enumerate(doc):
 img=Image.open(f'build/operator-handbook/preview/page-{i+1:02}.png')
 img.thumbnail((178,241))
 x=i%5*184;y=i//5*263
 grid.paste(img,(x,y))
 draw.text((x+8,y+241),str(i+1)+' '+str(len(p.get_text())),fill='black')
print([len(p.get_text()) for p in doc]);grid.save('build/operator-handbook/grid.png')
'@ | python -
```

### 22

```powershell
$env:NODE_PATH=(Resolve-Path build/infra-handbook/node_modules).Path
node tools/operator_handbook.cjs
if ($LASTEXITCODE -ne 0) {throw 'print failed'}
pdftoppm -scale-to 340 -png output/pdf/operator-handbook.pdf build/operator-handbook/preview/page
@'
import pymupdf as fitz,math
from PIL import Image,ImageDraw
from pathlib import Path
doc=fitz.open('output/pdf/operator-handbook.pdf')
grid=Image.new('RGB',(5*184,math.ceil(len(doc)/5)*263),'#b7c7c6')
draw=ImageDraw.Draw(grid)
print('pages',len(doc),'outline',len(doc.get_toc()),'local links',sum('file:' in l.get('uri','') for p in doc for l in p.get_links()))
for i,p in enumerate(doc):
 img=Image.open(f'build/operator-handbook/preview/page-{i+1:02}.png')
 img.thumbnail((178,241))
 x=i%5*184;y=i//5*263
 grid.paste(img,(x,y))
 draw.text((x+8,y+241),str(i+1)+' '+str(len(p.get_text())),fill='black')
print([len(p.get_text()) for p in doc]);grid.save('build/operator-handbook/grid.png')
'@ | python -
pdftoppm -f 19 -l 19 -scale-to 890 -png output/pdf/operator-handbook.pdf build/operator-handbook/sample
node build/operator-handbook/test.cjs
git status --short --branch
```

### 23

```powershell
Get-Content -Encoding utf8 build/operator-handbook/kernel-commands.txt,build/operator-handbook/quant-commands.txt,build/operator-handbook/serving-commands.txt
```

### 24

```powershell
git add -- README.md docs/operator-handbook.html docs/operator-handbook-commands.md output/pdf/operator-handbook.pdf tools/operator_handbook.cjs
@'
import pathlib,re,subprocess
p=pathlib.Path('docs/operator-handbook.html')
s=p.read_text(encoding='utf-8')
files=set(subprocess.check_output(['git','ls-files'],encoding='utf-8').splitlines())
for link in set(re.findall(r'href="([^"]+)"',s)):
 if link.startswith(('http','#')):continue
 f=(p.parent/link.split('#')[0]).resolve()
 if not f.is_file() or f.relative_to(pathlib.Path.cwd()).as_posix() not in files: raise AssertionError(link)
print(len(s),len(re.findall('[一-龥]',s)),s.count('<details>'),s.count('type="checkbox"'),s.count('<table>'))
'@ | python -
if ($LASTEXITCODE -ne 0) {throw 'link check failed'}
git diff --cached --stat
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'diff check failed'}
```

### 25

```powershell
git commit -m "Publish interactive RK3576 operator study checklist and printable handbook"
if ($LASTEXITCODE -ne 0) {throw 'commit failed'}
git push -u origin codex/operator-handbook
if ($LASTEXITCODE -ne 0) {throw 'push failed'}
$remote = git ls-remote origin refs/heads/codex/operator-handbook
if (($remote -split '\s+')[0] -ne (git rev-parse HEAD)) {throw 'remote mismatch'}
$remote
git status --short --branch
```
