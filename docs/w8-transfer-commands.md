# W8A8 迁移实验命令记录

[结果与方法](w8-transfer.md) · [逐段质量](../results/w8-transfer/quality.json) · [性能汇总](../results/w8-transfer/timing.json)

## 环境与复现顺序

Windows 从仓库根目录用 PowerShell 运行下列命令。WIN 负责离线量化、回读和评分，Python 3.14.6、NumPy 2.5.2、PyTorch 2.11.0+cu128、RTX 5060。VM 的 SSH 探测超时。BOARD 使用 RK3576 上已有的 `research/int8-mixed/infer`，SHA-256 为 `0da6cfff38332a6dd6ababee6540f3a85bce0bdfd8acda6fa0a259f86486fa2d`。输入模型和基线哈希见 [构建脚本](../tools/int8_eval/w8_transfer.py)。原始模型、Pack 与浮点隐藏状态保存在本机 `build/w8-transfer`，Git 记录脚本、日志、哈希和计算结果。

复验使用新的板端实验目录，将下列 `w8-transfer-exp01` 统一换成新的目录名。保留与 `int8-mixed` 同级的位置，脚本用相对路径查找模型。质量与速度日志使用排他创建，每轮用空目录。先确认 [w60 的资产](int8-mixed-commands.md) 已就绪。按下方命令序号运行以下步骤即可复现。

1. 第 3、4、6 组取回 HF 和 w60，创建板端目录。第 7、9 组运行并取回 w60 基准。在第 9 组的 Python 检查中比较历史隐藏状态哈希。
2. 第 12 组构建新包。首轮第 10 组曾因 CUDA 标量除法产生的尺度末位差异触发重建检查，第 11 组定位差异。最终实现采用张量逐元素除法，RTN 重建哈希与 w60 一致。
3. 第 14 组传输并运行三种新模型。第 16 组独立回读。第 17、21、27 组依次取回对应文件，最后一组计算四种方案的 PPL。第 25 组在质量测试结束后运行测速，第 29 组取回并汇总。最新脚本已包含测速功能。所有实际模型子进程参数都在 [原始记录](../results/w8-transfer/) 的各份 JSONL 的 `argv` 字段中，AWQ 的临时目录由脚本负责生成和清理。
4. 第 23 组用 CPU 和 GPU 比较 128 列分块与逐列补偿。下方还保留了环境、排错、进度检查和 Git 操作。第 6 组的 PowerShell 初次读取含中文的 JSONL 时遇到系统默认编码问题，第 8 组起用 UTF-8。

## 主流程与检查

每组开头标记发起端。SSH 引号内的内容在指定远端执行，SCP 标明传输两端。并发采集时按启动顺序列出，复现时等待对应板端命令完成再拉取数据。

~~~powershell
# 1 WIN
git status --short --branch; git log -1 --oneline; Get-Location; Get-ChildItem -Name; Get-ChildItem -Path . -Filter AGENTS.md -File; Get-ChildItem -Path 'F:\ToolsForFuture\AI Infra\models',models,build -ErrorAction SilentlyContinue | Select-Object FullName; rg -il "gptq|awq|smoothquant" docs results -g "*.md" -g "*.csv" | Select-Object -First 65; Get-Command python,ssh,git; python -c "import importlib.util as u;print([(p,bool(u.find_spec(p))) for p in ['numpy','torch','scipy','transformers','safetensors','tokenizers']])"

# 2 WIN / VM / BOARD
Get-Content docs/int8-mixed.md -TotalCount 85; Get-Content docs/int8-affine.md -TotalCount 60; rg --files | rg 'int8.mixed|int8.affine|ppl.*py|calib.*py' | Select-Object -First 75; Get-ChildItem -Recurse -Filter '*.safetensors' -Path build,'F:\ToolsForFuture\AI Infra',"$HOME\.cache\huggingface" -ErrorAction SilentlyContinue | Select-Object FullName,Length; ssh -o BatchMode=yes -o ConnectTimeout=4 vm-ai 'hostname; ls -lah "/home/tronlong/Desktop/AI Infra/models"; nproc; free -h'; ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'hostname; ls -lah /userdata/ai-infra/models/'

# 3 WIN / BOARD
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'cd /userdata/ai-infra; ls -l models/Qwen2.5-0.5B-Instruct; ls research/int8-mixed; ls research/resident-kv; df -h /userdata'; Get-PSDrive C; Get-Content tools/int8_eval/mixed_calibrate.py; Get-Content results/int8-mixed/cases.json -TotalCount 15; Get-ChildItem -Path build -File -Recurse | Where-Object { $_.Length -gt 50000000 } | Select-Object FullName,Length; python -c "import torch;print(torch.__version__,torch.cuda.is_available(),torch.get_num_threads()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else '')"; Get-CimInstance Win32_Processor | Select-Object Name; Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize

# 4 WIN / BOARD
New-Item -ItemType Directory -Path build/w8-transfer -Force | Out-Null; scp -O -o BatchMode=yes rk3576:/userdata/ai-infra/models/Qwen2.5-0.5B-Instruct/model.safetensors build/w8-transfer/; if ($LASTEXITCODE -eq 0) { Get-FileHash build/w8-transfer/model.safetensors }

# 5 WIN / BOARD
Get-Content tools/int8_eval/score.py -TotalCount 135; Get-Content src/cpp/base/quant.hpp -TotalCount 145; rg -n "hidden|mode|--ids|--pack" tools/int8_eval/board.py; Get-Content results/exp-20261209-awq-gptq-perrow.json -TotalCount 65; Get-Content results/int8-mixed/w60.tsv -TotalCount 12; Get-Content docs/int8-mixed-commands.md -TotalCount 53; ssh -o BatchMode=yes rk3576 'cat /userdata/ai-infra/models/Qwen2.5-0.5B-Instruct/config.json; ls -l /userdata/ai-infra/research/int8-mixed/infer; command -v python3; uptime'

# 6 WIN / BOARD
Get-Content tools/int8_eval/board.py | Select-Object -First 220; Get-Content src/cpp/base/quant.hpp | Select-Object -Skip 42 -First 58; python -c "import json; p=json.load(open('results/int8-mixed/cases.json')); print({k:len(v) for k,v in p.items()});print(json.load(open('results/int8-mixed/calibration.json')).keys());print(open('results/int8-mixed/mixed-hidden.jsonl').readline()[:900])"; ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research && sha256sum int8-mixed/infer; ls -ld w8-transfer*; mkdir w8-transfer-exp01; ls -ld w8-transfer-exp01; free -m'; scp -O -o BatchMode=yes rk3576:/userdata/ai-infra/research/int8-mixed/w60.pack build/w8-transfer/; Get-FileHash build/w8-transfer/w60.pack | Format-List

# 7 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && ln -s ../int8-mixed/infer infer && ln -s ../int8-mixed/w60.pack w60.pack && ln -s ../int8-mixed/cases.json cases.json && sha256sum ../../models/Qwen2.5-0.5B-Instruct/model.safetensors cases.json && python3 ../int8-mixed/board.py baseline.jsonl --hidden --native --names w60 --cases zh wiki zh2 wiki2 zh3 wiki3 zh4 wiki4 zh5 wiki5'

# 8 WIN / BOARD
python -X utf8 -c "from pathlib import Path; import json, struct; base=Path('build/w8-transfer'); f=(base/'model.safetensors').open('rb'); h=json.loads(f.read(int.from_bytes(f.read(8),'little')));print(list(h.items())[:7]); f=(base/'w60.pack').open('rb'); print(struct.unpack('<4sIII4Q',f.read(48)));print(struct.unpack('<48siiii3Q',f.read(88)));print(json.load(open('results/int8-mixed/calibration.json'))['normalized_mse']['L0.qkv']);print(open('results/int8-mixed/mixed-hidden.jsonl').readline()[:500])"; Get-Content src/cpp/quantize.cpp | Select-Object -Skip 196 -First 64; rg -n 'norm|embed|model.safetensors|tokenizer' src/cpp/model/qwen.hpp src/cpp/main.cpp | Select-Object -First 40; ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l baseline.jsonl && sha256sum ../int8-mixed/board.py'; Get-FileHash tools/int8_eval/board.py,results/int8-mixed/cases.json | Format-List

# 9 WIN / BOARD
scp -O rk3576:/userdata/ai-infra/research/w8-transfer-exp01/baseline.jsonl 'rk3576:/userdata/ai-infra/research/w8-transfer-exp01/w60-*.f32' build/w8-transfer/; python -X utf8 -c "import json; from pathlib import Path; data=[json.loads(l) for l in Path('build/w8-transfer/baseline.jsonl').read_text(encoding='utf8').splitlines()]; orig={r['case']:r['sha256'] for r in map(json.loads,open('results/int8-mixed/mixed-hidden.jsonl')) if r['name']=='w60'};print(len(data),[r['sha256']==orig[r['case']] for r in data]);print(data[0]['log'][:6])"; git status --short; Get-Content src/cpp/model/qwen.hpp | Select-Object -Skip 269 -First 30

# 10 WIN
python -X utf8 tools/int8_eval/w8_transfer.py build/w8-transfer rtn awq awq_w gptq

# 11 WIN
@'
import sys, numpy as np
sys.path.insert(0,'tools/int8_eval')
from w8_transfer import *
root=Path('build/w8-transfer')
pack=Pack(root/'w60.pack'); weights=Weights(root/'model.safetensors')
for key, kk in [('L0.o','self_attn.o_proj'),('L0.gate.nseg0','mlp.gate_proj'),('L4.up.nseg0','mlp.up_proj')]:
    n,k,off,so,p=pack.parts[key]; w=weights('model.layers.'+key[1]+'.'+kk+'.weight')[:n]
    code,scale,z=quant(w,p==1)[1]
    orig=np.frombuffer(pack.blob,'i1',count=n*k, offset=off).reshape(n//32,k//32,32,32).transpose(0,2,1,3).reshape(n,k)
    step=np.frombuffer(pack.blob,'<f4',count=n,offset=so)
    print(key,p, np.sum(code.cpu().numpy()!=orig),np.sum(scale.cpu().numpy().ravel()!=step),scale[0],step[0],np.sum(quant(w.cpu(),p==1)[1][1].numpy().ravel()!=step))
'@ | python -X utf8 -

# 12 WIN
python -X utf8 tools/int8_eval/w8_transfer.py build/w8-transfer rtn awq awq_w gptq

# 13 WIN
Get-ChildItem build/w8-transfer -Filter '*.pack'; Get-Content build/w8-transfer/awq.cal.json -TotalCount 36; Get-Content tools/int8_eval/w8_transfer_score.py -TotalCount 135 -ErrorAction SilentlyContinue

# 14 WIN / BOARD
scp -O tools/int8_eval/board.py tools/int8_eval/w8_transfer_board.py build/w8-transfer/gptq.pack build/w8-transfer/awq.pack build/w8-transfer/awq_w.pack build/w8-transfer/awq.norm.json build/w8-transfer/awq_w.norm.json rk3576:/userdata/ai-infra/research/w8-transfer-exp01/
if ($LASTEXITCODE -ne 0) {throw "transfer"}
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && sha256sum *.pack *.norm.json && python3 w8_transfer_board.py gptq && python3 w8_transfer_board.py awq && python3 w8_transfer_board.py awq_w'

# 15 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'; Get-Content tools/int8_eval/verify_affine.py | Select-Object -Skip 97 -First 83; Get-Content build/w8-transfer/rtn.cal.json -TotalCount 12; git diff --stat; Get-Content .gitattributes -TotalCount 45

# 16 WIN / BOARD
New-Item -ItemType Directory -Path results/w8-transfer -Force | Out-Null
foreach ($name in @('w60','awq_w','awq','gptq')) { Copy-Item -LiteralPath results/int8-mixed/w60.tsv -Destination "build/w8-transfer/$name.tsv" }
python -B tools/int8_eval/w8_transfer_check.py build/w8-transfer w60 awq_w awq gptq > results/w8-transfer/holdout.json
if ($LASTEXITCODE -eq 0) {python -c "import json;print({k:v['mean_nmse'] for k,v in json.load(open('results/w8-transfer/holdout.json')).items()})"}
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'

# 17 WIN / BOARD
scp -O 'rk3576:/userdata/ai-infra/research/w8-transfer-exp01/gptq-*.f32' rk3576:/userdata/ai-infra/research/w8-transfer-exp01/gptq.jsonl build/w8-transfer/
python -B tools/int8_eval/w8_transfer_score.py build/w8-transfer w60 gptq > build/w8-transfer/partial.json
python -X utf8 -c "import json; print({k:[v[x] for x in ('zh','wiki','combined')] for k,v in json.load(open('build/w8-transfer/partial.json')).items()})"; ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl && df -h /userdata'

# 18 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl && ls -lah | tail -n 12'; Get-Content tools/int8_eval/mixed_summary.py -TotalCount 110; Get-ChildItem -Name tools/int8_eval; git status --short

# 19 WIN / BOARD
Get-Content tools/int8_eval/summary.py -TotalCount 125; ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'

# 20 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'

# 21 WIN / BOARD
scp -O 'rk3576:/userdata/ai-infra/research/w8-transfer-exp01/awq-*.f32' rk3576:/userdata/ai-infra/research/w8-transfer-exp01/awq.jsonl build/w8-transfer/
python -B tools/int8_eval/w8_transfer_score.py build/w8-transfer w60 awq gptq > build/w8-transfer/partial.json
python -X utf8 -c "import json; print({k:[v[x] for x in ('zh','wiki','combined')] for k,v in json.load(open('build/w8-transfer/partial.json')).items()})"
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'

# 22 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'
python -X utf8 -c "import json,sys, numpy,torch;print(sys.version, numpy.__version__,torch.__version__); print({k:[(m,round(t['ppl'],3)) for m,t in v['cases'].items()] for k,v in json.load(open('build/w8-transfer/partial.json')).items()})"; git status --short --branch

# 23 WIN / BOARD
@'
import sys, torch
sys.path.insert(0,'tools/int8_eval')
from w8_transfer import factor,grid,quant
torch.manual_seed(3576)
for dev in ['cpu','cuda']:
    x=torch.randn(160,260,device=dev)
    w=torch.randn(48,260,device=dev)
    u=factor(x,.01)
    for affine in (True,False):
        step,z,low=grid(w,affine)
        copy=w.clone()
        deq,(q,_,_)=quant(w,affine,u)
        expected=[]
        for j in range(w.size(1)):
            c=copy[:,j:j+1]
            v=((c/step).round()+z).clamp(low,127)
            expected.append(v.to(torch.int8))
            e=(c-(v-z)*step)/u[j,j]
            copy[:,j+1:]-=e*u[j,j+1:]
        truth=torch.cat(expected,1)
        print(dev,affine,(truth!=q).sum().item(),torch.isfinite(deq).all().item())
        assert (q==truth).all()
'@ | python -B -
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'; git status --short

# 24 WIN / BOARD
python -X utf8 -c "import json; a=json.load(open('build/w8-transfer/partial.json'));print({m:{k:round(row['nll']-a['w60']['cases'][k]['nll'],3) for k,row in r['cases'].items()} for m,r in a.items()})"
Get-FileHash build/w8-transfer/*.norm.json | Format-List; Get-ChildItem tools/int8_eval/w8_transfer*.py | Select-Object Name,Length
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'

# 25 WIN / BOARD
scp -O tools/int8_eval/w8_transfer_board.py rk3576:/userdata/ai-infra/research/w8-transfer-exp01/
if ($LASTEXITCODE -ne 0) {throw "transfer"}
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && python3 w8_transfer_board.py bench'

# 26 WIN / BOARD
python -B tools/int8_eval/w8_transfer.py build/w8-transfer rtn | Select-Object -Last 2; python -B -c "from pathlib import Path; import ast;print([f.name for f in Path('tools/int8_eval').glob('w8_transfer*.py') if ast.parse(f.read_text(encoding='utf8'))])"; ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'

# 27 WIN / BOARD
scp -O 'rk3576:/userdata/ai-infra/research/w8-transfer-exp01/awq_w-*.f32' rk3576:/userdata/ai-infra/research/w8-transfer-exp01/awq_w.jsonl build/w8-transfer/
python -B tools/int8_eval/w8_transfer_score.py build/w8-transfer w60 awq_w awq gptq > results/w8-transfer/quality.json
Copy-Item -Path build/w8-transfer/*.cal.json,build/w8-transfer/*.jsonl -Destination results/w8-transfer
@'
import json
from pathlib import Path
d=json.load(open('results/w8-transfer/quality.json'))
for k,v in d.items():
    print(k,[(round(v[z]['ppl'],5),v[z]['correct'],v[z]['wins_vs_w60']) for z in ['zh','wiki','combined']],round((v['combined']['ppl']/d['w60']['combined']['ppl']-1)*100,3))
    print([round(o['nll']-d['w60']['cases'][c]['nll'],3) for c,o in v['cases'].items()])
for k,v in json.load(open('results/w8-transfer/holdout.json')).items():
    print(k,{t:round(o*1e4,5) for t,o in v['mean_nmse'].items()})
'@ | python -B -
Get-ChildItem results/w8-transfer | Select-Object Name,Length; git status --short

# 28 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && wc -l *.jsonl'; Get-Content results/w8-transfer/awq.jsonl -TotalCount 1 | ForEach-Object { $_.Substring($_.Length-895) }; git branch --show-current; git remote -v

# 29 WIN / BOARD
scp -O rk3576:/userdata/ai-infra/research/w8-transfer-exp01/bench.jsonl results/w8-transfer/
@'
from pathlib import Path
import json,sys,hashlib
sys.path.insert(0, 'tools/int8_eval')
from summary import group,read
p=Path("results/w8-transfer")
b=read(p/'bench.jsonl')
assert len(b)==12
for n in ['w60','awq_w','awq','gptq']:
    runs=[r for r in b if r['name']==n]
    assert sorted(r['trial'] for r in runs)==[0,1,2]
    assert all(len(r['ids'])==24 and r['n']==103 for r in runs)
    hidden=read(p/('baseline.jsonl' if n=='w60' else n+'.jsonl'))
    for r in runs+hidden:
        assert n+'.pack' in r['argv'] and 'BACKBONE mixed v3' in r['log']
        if n.startswith('awq'):
            assert r['norm_sha256']==hashlib.sha256(Path('build/w8-transfer',n+'.norm.json').read_bytes()).hexdigest()
    print(n,len({tuple(r['ids']) for r in runs}),runs[0]['ids'])
d=group(b,json.loads(Path("results/int8-mixed/cases.json").read_bytes()))
(p/'timing.json').write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
for n,o in d.items():print(n, {k:o[k] for k in ['ttft','ttft_range','tpot','tpot_range','tps','hwm','dec_rss','dec_cpu']})
'@ | python -B -
git status --short; ssh rk3576 'cd /userdata/ai-infra/research/w8-transfer-exp01 && du -sh . && df -h /userdata'

# 30 WIN
@'
from pathlib import Path
import json, re
for name in ["docs/w8-transfer.md","docs/w8-transfer-commands.md"]:
    p=Path(name)
    body=p.read_text(encoding="utf8")
    # 初次全篇计数包含了校验代码自身的分隔符，复核只计算行首的围栏。
    assert sum(l.startswith(chr(126)*3) for l in body.splitlines())%2==0 and body.count(chr(96)*3)%2==0
    for dest in re.findall(r'\]\(([^)]+)\)',body):
        if not dest.startswith("https:"):
            assert (p.parent/dest).exists(),dest
p=Path("results/w8-transfer")
for f in p.glob("*.json"):json.loads(f.read_bytes())
d=json.loads((p/"quality.json").read_bytes())
for k,v in d.items():
    assert len(v['cases'])==10 and sum(t['n'] for t in v['cases'].values())==1868
    assert v['combined']['correct']==sum(t['correct'] for t in v['cases'].values())
    print(k,v['combined']['ppl'],v['combined']['correct'])
'@ | python -B -
git status --short --branch

# 31 WIN
git add -- README.md docs/w8-transfer.md docs/w8-transfer-commands.md tools/int8_eval/w8_transfer.py tools/int8_eval/w8_transfer_board.py tools/int8_eval/w8_transfer_check.py tools/int8_eval/w8_transfer_score.py results/w8-transfer
git diff --cached --check
git diff --cached --stat

# 32 WIN
git commit -m "Evaluate GPTQ and activation-aware channel scaling on RK3576 W8A8"
if ($LASTEXITCODE -eq 0) { git push origin codex/rk3576-fieldbook }
git status --short --branch
git log -1 --oneline
~~~

## WIN 历史结果与交叉熵复核

下列为并行核查期间的命令，包含开发中的评分器试验。正式评分采用当前脚本，FP32 词表投影后在 CPU 上算交叉熵，与既有 w60 结果的合并 PPL 相差约 0.000001。

~~~powershell
rg -in 'gptq|awq|smoothquant' docs/exp-quant-methods.md docs/p5-smoothquant-implementation.md docs/quant-report-20261209.md docs/int8-eval-dec14.md docs/int8-mixed.md docs/hf-cpu-to-int8-retrospective.md; Get-Content docs/int8-mixed.md -TotalCount 95
Get-Content research/eval/awq_gptq_perrow.py; Get-Content results/exp-20261209-awq-gptq-perrow.json -TotalCount 130; Get-Content docs/p5-smoothquant-implementation.md | Select-Object -Skip 190 -First 52
rg -n 'to_quant_native|w_zero|zero|scale|sum|qkv|gate|up|down' src/cpp/base/quant.hpp src/cpp/quantize.cpp | Select-Object -First 84; rg -n 'stats|dequant|quantize|down|qkv|amax' tools/int8_eval/mixed_calibrate.py
Get-ChildItem -Name build/w8-transfer; python -X utf8 -B -c "import json; from pathlib import Path; p=Path('results/int8-mixed'); m=[json.loads(r) for r in (p/'mixed-hidden.jsonl').read_text(encoding='utf8').splitlines() if json.loads(r)['name']=='w60'];print(len(m),m[0]);print(json.loads((p/'summary.json').read_bytes()).keys())"; Get-Content tools/int8_eval/affine_score.py -TotalCount 150
python -B -c "from pathlib import Path; import json; f=Path('build/w8-transfer/model.safetensors').open('rb'); print(json.loads(f.read(int.from_bytes(f.read(8),'little')))['model.embed_tokens.weight']);p=Path('results/int8-mixed/mixed-score.json'); d=json.loads(p.read_bytes()); print(d['groups']['all']['w60']); print(d['groups']['all_zh']['w60']); print(d['groups']['all_wiki']['w60'])"
Get-ChildItem -Name build/w8-transfer; python -B -c "from tools.int8_eval.w8_transfer_score import shared_head,Path,torch,score; head=shared_head(Path('build/w8-transfer/model.safetensors'),'cpu'); print(head.shape,head.dtype); print(score(head,torch.zeros(3,896),[0,0,1]))"
python -B tools/int8_eval/w8_transfer_score.py build/w8-transfer w60
@'
from tools.int8_eval.w8_transfer_score import *
root=Path('build/w8-transfer')
cases=json.loads((REF/'cases.json').read_bytes())
ref=json.loads((REF/'mixed-score.json').read_bytes())
base={r['case']:r for r in map(json.loads,(REF/'mixed-hidden.jsonl').read_text(encoding='utf-8').splitlines()) if r['name']=='w60'}
for r in map(json.loads,(root/'baseline.jsonl').read_text(encoding='utf-8').splitlines()):
    k=r['case']
    print(k,r['sha256']==base[k]['sha256'],r['argv']==base[k]['argv'])
states=load_states(root,'w60',cases)
for dev in ['cuda','cpu']:
    head=shared_head(root/'model.safetensors',dev)
    parts={k:score(head,h,cases[k]) for k,h in states.items()}
    for k,p in parts.items():
        r=ref['cases'][k]['w60']
        print(k,'PPL',p['ppl'],r['ppl'],'delta NLL',p['nll']-r['nll'])
    print(dev,metrics(1868,sum(p['nll'] for p in parts.values()),sum(p['correct'] for p in parts.values())))
'@ | python -B -
@'
from tools.int8_eval.w8_transfer_score import *
root=Path('build/w8-transfer')
cases=json.loads((REF/'cases.json').read_bytes())
states=load_states(root,'w60',cases)
head=shared_head(root/'model.safetensors','cuda')
original=F.cross_entropy
F.cross_entropy=lambda x,y,reduction:original(x.cpu(),y.cpu(),reduction=reduction)
parts={k:score(head,h,cases[k]) for k,h in states.items()}
print(metrics(1868,sum(p['nll'] for p in parts.values()),sum(p['correct'] for p in parts.values())))
'@ | python -B -
python -B tools/int8_eval/w8_transfer_score.py build/w8-transfer w60
~~~
