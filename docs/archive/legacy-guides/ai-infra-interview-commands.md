# AI Infra 算子面试手册构建与验证记录

2026-12-14 · [手册](ai-infra-interview.html) · [题库与脚本](../tools/interview)

下载 HTML 后用浏览器打开即可。题库、图片、图标、样式和交互脚本均内嵌，外部参考资料需要联网。学习记录使用当前浏览器的本地存储，移动文件或切换浏览器后可能无法读取原进度。

## 阅读与复现

- 14 个专题收录 74 道基础题、133 道进阶题、63 道深入题。每道题附独立追问和参考答案。题目根据工程实践和常见知识点编写，未标注具体公司的面试出处。
- 「端侧面试串讲」选取 30 道题组成五个阶段。「项目重点」标出 105 道实测或可迁移到项目的题目。示例包括假设的跨设备训练和部署设计，实测数据以对应报告的口径为准。
- 从仓库根目录运行下文的 npm 安装命令，再执行 `node tools/interview/build.cjs`。Windows 上用 `node tools/interview/check_page.cjs` 运行离线 Edge 测试，截图写入 `build/infra-handbook`。题库采用 UTF-8，每行按 § 分隔章节、难度、项目标记、题干、短答、讲解、追问和回答。手写题附第九列函数代码。
- 项目案例沿用 [W8A8 调度](int8-eval-dec14.md)、[非对称](int8-affine.md)、[混合量化](int8-mixed.md) 及[历史实验复盘](hf-cpu-to-int8-retrospective.md)的记录。本轮没有连接开发板或重新测量性能。
- 界面初测遇到两个目录按钮使用同一动作名，测试脚本已改用移动端列表按钮选择器。最终检查覆盖所有题目在 320 和 1440 像素下的渲染，另抽查 390、842 和 1110 像素。打印检查覆盖完整题集的条目数与前两页 PDF 输出。

## Windows · 题库构建和浏览器验证

从本次工作树根目录执行。以下按工作内容分组，组内按调用顺序记录，保留环境探测和重试。文件编辑使用补丁工具。

~~~powershell
git status --short --branch
git switch -c codex/infra-interview-handbook
Get-Command node,npm,python,msedge,chrome -ErrorAction SilentlyContinue | Select-Object Name,Source
python -c "from importlib.util import find_spec; print({n:bool(find_spec(n)) for n in ['playwright','PIL','websocket','selenium']})"
Get-ChildItem tools/interview | Select-Object Name, Length
Get-Content -Encoding utf8 tools/interview/*.txt | ForEach-Object { ($_ -split '§')[3] } | Join-String -Separator ' / '
Get-Item -Path 'C:\Program Files\Google\Chrome\Application\chrome.exe','C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',"$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe" -ErrorAction SilentlyContinue | Select-Object FullName
npm install --prefix build/infra-handbook --no-audit --no-fund --ignore-scripts playwright-core@1.56.1 lucide@0.468.0
node -e "const L=require('./build/infra-handbook/node_modules/lucide');console.log(L.Layers, Object.keys(L).length)"
git status --short --branch; Get-Content -Encoding UTF8 tools/interview/layout.html,tools/interview/build.cjs,tools/interview/style.css
Get-Content -Encoding UTF8 tools/interview/first.txt,tools/interview/project.txt; Get-Content README.md -Encoding UTF8 -TotalCount 52; git remote -v; git branch -avv | Select-Object -First 14
git rev-parse HEAD; Get-Content -Encoding utf8 tools/interview/*.txt | ForEach-Object { ($_ -split '§')[0,1,3] -join ' ' }
node --check tools/interview/study.js; node tools/interview/build.cjs; Get-ChildItem tools/interview | Select-Object Name,Length; Get-Content tools/interview/check_code.py -Encoding UTF8 -TotalCount 40
node tools/interview/check_page.cjs
node tools/interview/check_page.cjs
Get-Content -Encoding utf8 tools/interview/extra.txt,docs/int8-mixed.md; Get-Content -Encoding UTF8 docs/int8-eval-dec14.md -TotalCount 64; git status --short
Get-Content -Encoding UTF8 tools/interview/learning.txt | Select-String '§量化|手算|PTQ|对称|GQA'; Get-Content -Encoding UTF8 tools/interview/kernels.txt | Select-String 'NATIVE|切矩阵|对拍|Roofline'; Get-Content -Encoding UTF8 tools/interview/coding.txt -TotalCount 2; Get-Content -Encoding utf8 tools/interview/infra.txt -TotalCount 10
Get-Content -Encoding UTF8 -Raw tools/interview/project.txt
node tools/interview/build.cjs; node tools/interview/check_page.cjs
node tools/interview/check_page.cjs
git diff --stat; git status --short --untracked-files=all; git ls-files results/int8-dec14/timeline.png results/int8-mixed/policies.png docs/int8-eval-dec14.md docs/int8-mixed.md; Get-Content -Encoding UTF8 tools/interview/check_code.py -Tail 46; Get-Content -Encoding UTF8 tools/interview/*.txt | Group-Object { ($_ -split '§')[1] } | Select-Object Name,Count
~~~

## Windows · 算子题与项目数据复核

~~~powershell
Get-ChildItem -Name src/cpp; Get-Content -Encoding utf8 docs/int8-eval-dec14.md
Get-ChildItem -Recurse -File -Name src/cpp; Get-Content -Encoding utf8 src/cpp/npu/backend.hpp | Select-Object -First 420
Get-Content -Encoding utf8 src/cpp/base/quant.hpp; Get-Content -Encoding utf8 src/cpp/npu/backend.hpp | Select-Object -Skip 417 -First 75; Select-String -Path src/cpp/model/qwen.hpp -Pattern 'omp |gate|attn'
python -c "from pathlib import Path; from collections import Counter; r=[s.split('§') for s in Path('tools/interview/kernels.txt').read_text('utf8').splitlines()]; assert all(len(x)==8 and all(x) and x[0]=='ops' and x[2] in ('0','1') and all(t.count(chr(96))%2==0 for t in x) for x in r); assert len(set(x[3] for x in r))==28 and [x[1] for x in r]==list('1'*8+'2'*12+'3'*8);print(Counter(x[2] for x in r),64*896*1152,4096*127**2)"
Get-Content -Encoding utf8 tools/interview/project.txt; Get-ChildItem -Name docs/*int8*; Get-ChildItem -Name results/*int8*
Get-Content -Encoding utf8 docs/int8-mixed.md,docs/int8-affine.md; Select-String -Path docs/hf-cpu-to-int8-retrospective.md -Pattern '39.25|18.75|16.05|153.7|8160|0.117|1.123|451|361.3|4.92|342.5|475.4|472.9|4.63'
python -B -c "import json; r=[json.loads(l) for l in open('results/int8-dec14/comparison.jsonl',encoding='utf8') if l.strip()]; print(r[0].keys());print([(x.get('trial'),x['marks'][0],x['marks'][-1]) for x in r if x['name']=='m64' and x['case']=='long']); c=json.load(open('results/int8-affine/affine-score.json'))['cases']['zh']; s,b=c['sym'],c['rk8'];print(s['correct'],b['correct'],s['nll']-b['nll'],sum(s['token_nll'][i]-b['token_nll'][i] for i in [0,44,74]))"; Get-Content -Encoding utf8 docs/hf-cpu-to-int8-retrospective.md | Select-Object -Skip 140 -First 11; Get-ChildItem -Name results/exp-2026120*
python -B -c "import json; d=next(q for q in map(json.loads,open('results/int8-dec14/comparison.jsonl',encoding='utf8')) if q['trial']==2 and q['name']=='m64' and q['case']=='long');t=[m for m in d['marks'] if m[0].startswith('token_')];print(len(t),(t[-1][1]-t[0][1])/1e6,t[-1][2]-t[0][2])"; Get-Content -Encoding utf8 docs/hf-cpu-to-int8-retrospective.md | Select-Object -Skip 69 -First 12; Select-String -Path src/cpp/main.cpp -Pattern 'topk|mlock|locked'
python -B -c "import json; x=json.load(open('results/int8-mixed/mixed-score.json')); print(x['groups']['all_zh']['w60']); print(x['groups']['all_zh']['best'])"; Select-String -Path docs/exp-20261208-cpu-to-npu-journey.md -Pattern '8160|153.7|14.5|39.25|18.75'
~~~

## Windows · Linux、网络、服务与补充题

~~~powershell
Get-ChildItem tools/interview -Name
Get-ChildItem tools/interview -Name; Get-Content -Encoding UTF8 tools/interview/gpu.txt -TotalCount 1; Get-Content -Encoding UTF8 tools/interview/learning.txt -TotalCount 1
Get-Content -Encoding UTF8 tools/interview/systems.txt | ForEach-Object { ($_ -split '§')[0,3] -join ' ' }; rg -n -m 2 "WAITING|24 KiB" research/direct-matmul-dec06 -g "*.md" | Select-Object -First 12
rg -n -m 2 "WAITING|24 KiB|24KiB" -g "*.md" -g "*.cpp" | Select-Object -First 15; Get-ChildItem tools -Filter "*interview*" -Name
Get-Content -Encoding UTF8 tools/int8_eval/rk.cpp -TotalCount 66
$rows = Get-Content -Encoding UTF8 tools/interview/infra.txt; $rows | Group-Object { ($_ -split '§')[0] } | Select-Object Name,Count; ($rows | Where-Object { ($_ -split '§')[2] -eq '1' }).Count; ($rows | Where-Object { ($_ -split '§').Count -ne 8 -or ($_ -split '`').Count % 2 -ne 1 }).Count; Get-Content -Encoding UTF8 tools/interview/*.txt | Group-Object { ($_ -split '§')[3] } | Where-Object Count -gt 1
Get-ChildItem tools/interview -Name; Get-Content -Encoding UTF8 tools/interview/*.txt | ForEach-Object { ($_ -split '§')[0,3] -join ' ' }
Get-Content -Encoding UTF8 tools/interview/build.cjs -TotalCount 70
$rows = Get-Content -Encoding UTF8 tools/interview/extra.txt; $rows | Group-Object { ($_ -split '§')[0] } | Select-Object Name,Count; ($rows | Where-Object { ($_ -split '§')[2] -eq '1' }).Count; ($rows | Where-Object { ($_ -split '§').Count -ne 8 -or ($_ -split '`').Count % 2 -ne 1 }).Count; Get-Content -Encoding UTF8 tools/interview/*.txt | Group-Object { ($_ -split '§')[3] } | Where-Object Count -gt 1
~~~

## Windows · C++、体系结构、GPU 与示例测试

~~~powershell
Test-Path -LiteralPath tools/interview/systems.txt
$rows = Get-Content -Encoding UTF8 -LiteralPath tools/interview/systems.txt; $rows | Group-Object { ($_ -split '§')[0] } | Select-Object Name,Count; ($rows | Where-Object { ($_ -split '§').Count -ne 8 }).Count
Test-Path -LiteralPath tools/interview/gpu.txt
$rows = Get-Content -Encoding UTF8 -LiteralPath tools/interview/gpu.txt; $rows | Group-Object { ($_ -split '§')[0] } | Select-Object Name,Count; ($rows | Where-Object { ($_ -split '§').Count -ne 8 }).Count
Test-Path -LiteralPath tools/interview/coding.txt
$rows = Get-Content -Encoding UTF8 -LiteralPath tools/interview/coding.txt; $rows.Count; ($rows | Where-Object { ($_ -split '§').Count -ne 9 -or -not $_.Contains('\n') }).Count
Test-Path -LiteralPath tools/interview/check_code.py; ssh -o BatchMode=yes vm-ai "cd '/home/tronlong/Desktop/AI Infra/research' && mkdir interview-check && cd interview-check && pwd && python3 --version && g++ --version"
Get-Content -LiteralPath tools/interview/coding.txt -Encoding UTF8 | ForEach-Object { ($_ -split '§')[8].Split('\')[0] }
scp -o BatchMode=yes tools/interview/coding.txt tools/interview/check_code.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/interview-check/"
ssh -o BatchMode=yes vm-ai "cd '/home/tronlong/Desktop/AI Infra/research/interview-check' && python3 check_code.py && python3 check_code.py --sanitize"
~~~

## Linux 虚拟机 · 远端执行部分

Windows 上的 SSH 命令在虚拟机中执行了以下两行。重复验证可以从第二行开始。Python 3.10.12，g++ 11.4.0。

~~~bash
cd '/home/tronlong/Desktop/AI Infra/research' && mkdir interview-check && cd interview-check && pwd && python3 --version && g++ --version
cd '/home/tronlong/Desktop/AI Infra/research/interview-check' && python3 check_code.py && python3 check_code.py --sanitize
~~~

两轮脚本各自在独立临时目录生成 examples.cpp 和测试数据，随后编译运行并自动清理。13 段 C++17 实现均通过断言，包含两个消费者处理 1000 个任务的测试。ASan 和 UBSan 只检查本次触发的路径，未做并发竞争检测。

~~~bash
g++ -std=c++17 -pthread -Wall -Wextra -pedantic -O2 examples.cpp -o examples
./examples
g++ -std=c++17 -pthread -Wall -Wextra -pedantic -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer examples.cpp -o examples
./examples
~~~

## Windows · 版本记录

~~~powershell
git add -- README.md docs/ai-infra-interview.html docs/ai-infra-interview-commands.md tools/interview
git diff --cached --stat; git diff --cached --check
git commit -m "Build offline Chinese AI Infra interview handbook with RK3576 case studies"
git push -u origin codex/infra-interview-handbook
git status --short --branch; git rev-parse HEAD; git ls-remote origin refs/heads/codex/infra-interview-handbook
~~~
