# AI Infra 面经 v2 · 命令记录

本轮在 Windows PowerShell、仓库根目录执行。未修改开发板、Linux 虚拟机或已有的 docs/hf-cpu-to-int8-retrospective.md。嵌入式和 Linux 章节由并行任务写入，分别保留在 build/fieldbook/iv-embedded-log.md 和 build/fieldbook/iv-linux-log.md，build 目录默认不纳入 Git。

## 检查已有资料

```powershell
git status --short --branch
git log -2 --oneline
Get-ChildItem docs -Filter '*interview*'
Get-Content tools/interview/layout.html
Get-Content tools/interview/build.cjs
```

## 新增章节

```text
docs/ai-infra-interview-v2-cpp.md
docs/ai-infra-interview-v2-embedded.md
docs/ai-infra-interview-v2-linux.md
docs/ai-infra-interview-v2-inference.md
docs/ai-infra-interview-v2-README.md
```

每章都检查主问题与四个固定小节数量。

```powershell
@'
from pathlib import Path
import re
for f in [Path('docs/ai-infra-interview-v2-cpp.md'),
          Path('docs/ai-infra-interview-v2-embedded.md'),
          Path('docs/ai-infra-interview-v2-linux.md'),
          Path('docs/ai-infra-interview-v2-inference.md')]:
    t=f.read_text('utf8')
    q=len(re.findall(r'^## ',t,re.M))
    print(f.name,q,*(t.count(x) for x in
        ['### 问题','### 清晰回答','### 项目联系','### 追问']))
    assert all(t.count(x)==q for x in
        ['### 问题','### 清晰回答','### 项目联系','### 追问'])
'@ | python
```

## 生成离线 HTML

```powershell
python tools/interview/build_v2.py
```

脚本从四份 Markdown 读取内容，生成 docs/ai-infra-interview-v2.html。生成文件不依赖外部 CDN，搜索、目录、锚点、字号和打印逻辑全部内嵌。

## 浏览器验收

```powershell
$env:NODE_PATH = (Resolve-Path build/infra-handbook/node_modules).Path
@'
const {chromium}=require('playwright-core')
const {pathToFileURL}=require('node:url')
const path=require('node:path')
const assert=require('node:assert/strict')
;(async()=>{
  const browser=await chromium.launch({channel:'msedge',headless:true})
  for(const width of [1366,375]){
    const page=await browser.newPage({viewport:{width,height:900}})
    await page.goto(pathToFileURL(path.resolve(
      'docs/ai-infra-interview-v2.html')).href)
    assert.equal(await page.locator('section').count(),68)
    await page.fill('#search','kv cache')
    assert.ok(await page.locator('section:not([hidden])').count()>0)
    await page.close()
    const linked=await browser.newPage({viewport:{width,height:900}})
    await linked.goto(pathToFileURL(path.resolve(
      'docs/ai-infra-interview-v2.html')).href+'#inference-5')
    await linked.waitForFunction(()=>{
      const e=document.querySelector('#inference-5')
      return e && Math.abs(e.getBoundingClientRect().top-68)<5
    })
    await linked.screenshot({path:'build/fieldbook/interview-v2-'+width+'.png'})
  }
  await browser.close()
})()
'@ | node
```

结果是 1366 和 375 两种宽度均通过，页面包含 68 个问题和 4 个章节。

## 相对链接检查

```powershell
@'
from pathlib import Path
import re
for f in Path('docs').glob('ai-infra-interview-v2*.md'):
    for u in re.findall(r'\]\(([^)]+)\)',f.read_text('utf8')):
        if u.startswith(('http','#')): continue
        assert (f.parent/u.split('#')[0]).resolve().exists(), (f,u)
'@ | python
```

## 提交前检查

```powershell
git add -- README.md docs/ai-infra-interview-v2-README.md
git add -- docs/ai-infra-interview-v2-cpp.md docs/ai-infra-interview-v2-embedded.md
git add -- docs/ai-infra-interview-v2-linux.md docs/ai-infra-interview-v2-inference.md
git add -- docs/ai-infra-interview-v2.html tools/interview/build_v2.py
git add -- docs/ai-infra-interview-v2-commands.md
git diff --cached --check
git diff --cached --stat
```

本轮没有在板端重新测量。推理章节中的性能数字引用已归档的 RK3576 记录，Gate、Up 的 4096+768、2432+2432 和 4864 微基准来自此前独立板测，并在正文中标明它是算子级结果。
