# 中文逐词评分复核命令

[逐词结果](../results/int8-dec14/zh-token-ppl.md)。所有顶层命令在 Windows 仓库根目录用 PowerShell 执行。SSH 目标 vm-ai 为 Linux VM，本轮连接超时。rk3576 为开发板，读取之前的隐藏状态、tokenizer 和共享词表矩阵，未在板上重新运行模型。Python 中 board 函数也经 SSH 在该板上执行。每组隐藏状态都用原始记录的哈希核对。

## 数据与环境

~~~powershell
git status --short --branch
Get-Content -Raw results/int8-dec14/score.json
ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-dec14 && ls -lh *-zh.f32 cases.json ../../models/Qwen2.5-0.5B-Instruct/model.safetensors && sha256sum custom-zh.f32 rk8-zh.f32 fp16-zh.f32'
ssh -o BatchMode=yes -o ConnectTimeout=5 rk3576 'cd /userdata/ai-infra/research/int8-dec14 && ls -lh *-zh.f32 cases.json ../../models/Qwen2.5-0.5B-Instruct/model.safetensors && sha256sum custom-zh.f32 rk8-zh.f32 fp16-zh.f32'
Get-ChildItem -Path 'F:\ToolsForFuture\AI Infra\models\Qwen2.5-0.5B-Instruct','models\Qwen2.5-0.5B-Instruct' -ErrorAction SilentlyContinue | Select-Object FullName,Length
rg --files -uu -g 'model.safetensors' -g '*embed*.bin' -g 'tokenizer.json' -g '!third_party' -g '!.git' 'F:\ToolsForFuture\AI Infra' . | Select-Object -First 20
python -c "import numpy as np,sys,importlib.util as u; print(np.__version__,sys.version, [x for x in ('torch','tokenizers','safetensors') if u.find_spec(x)])"
ssh -o BatchMode=yes -o ConnectTimeout=5 rk3576 'head -c 480 /userdata/ai-infra/models/Qwen2.5-0.5B-Instruct/model.safetensors | tail -c 472'
rg -n -i 'qwen2\.5-0\.5b_w8a8\.rkllm|rk8.*sha256|w8a8.*(校准|sha256)|(校准|sha256).*w8a8' -g '!*.jsonl' -g '!*.ipynb' -g '!*.html' -M 300 | Select-Object -First 85
rg -n -i '8a6bcf7ee2465a14|dataset=|calib|wikitext|w8a8|quantized_algorithm' research/rkllm-codec/README.md scripts/convert/hf2rkllm.py results/exp-20261206-qwen05b_conversion.json docs/int8-eval-dec14-commands.md docs/rkllm-internals.md -M 250 | Select-Object -First 65
~~~

## 最终复算

采用与原评分一致的 PyTorch FP32 投影和 cross_entropy。输出每行依次包含位置、目标、前文末尾以及三个模型的负对数似然、排名、最高分 ID。表内概率由 exp(−损失) 得到。三组复算总损失与原记录相差均小于 0.00001。

~~~powershell
python -c @'
import hashlib, json, subprocess, struct, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
root=Path('results/int8-dec14')
ids=json.loads((root/'cases.json').read_text())['zh']
score=json.loads((root/'score.json').read_text())['zh']
sha={r['name']:r['sha256'] for r in (json.loads(l) for f in ('hidden','split-check') for l in (root/(f+'.jsonl')).read_text(encoding='utf8').splitlines()) if r['case']=='zh'}
def board(cmd):
    return subprocess.check_output(['ssh','-o','ConnectTimeout=6','-o','BatchMode=yes','rk3576','cd /userdata/ai-infra/research/int8-dec14 && '+cmd])
assert sha['custom']==sha['m64']
assert json.loads(board('cat cases.json'))['zh']==ids
def hidden(name):
    blob=board('cat '+name+'-zh.f32')
    assert hashlib.sha256(blob).hexdigest()==sha[name]
    return np.frombuffer(blob,dtype='<f4').reshape(len(ids),896)[:-1]
names=['m64','rk8','fp16']
acts=[hidden(n) for n in names]
model='../../models/Qwen2.5-0.5B-Instruct/'
vocab=json.loads(board('cat '+model+'tokenizer.json'))['model']['vocab']
rev={v:k for k,v in vocab.items()}
bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
missing=[x for x in range(256) if x not in bs]
dec={chr(b):b for b in bs}
dec.update({chr(256+i):b for i,b in enumerate(missing)})
pieces=[bytes(dec[c] for c in rev[x]).decode('utf8',errors='replace') for x in ids]
path=model+'model.safetensors'
prefix=board('head -c 1024 '+path)
offset=struct.unpack('<Q',prefix[:8])[0]+8
blob=board('head -c '+str(offset+272269312)+' '+path)
t=json.loads(blob[8:offset])['model.embed_tokens.weight']
assert t['dtype']=='BF16' and t['shape']==[151936,896] and t['data_offsets']==[0,272269312]
data=np.frombuffer(blob,dtype='<u2',offset=offset).reshape(151936,896)
y=np.array(ids[1:])
idx=np.arange(len(y))
import torch
torch.set_num_threads(4)
head=torch.from_numpy(data.astype(np.uint32).__lshift__(16).view(np.float32))
def project(x):
    return torch.cat([v @ head.T for v in torch.from_numpy(x.copy()).split(32)]).numpy()
def measure(a):
    real=a[idx,y]
    rank=1+(a>real[:,None]).sum(axis=1)
    nll=torch.nn.functional.cross_entropy(torch.from_numpy(a),torch.LongTensor(y),reduction='none').double().numpy()
    return nll,rank,a.argmax(axis=1)
metrics=[measure(project(x)) for x in acts]
for name,(nll,rank,pred) in zip(names,metrics):
    ref=score['custom' if name=='m64' else name]
    print(name,'nll',nll.sum(),'ppl',np.exp(nll.mean()),'hit',sum(pred==y),flush=True)
    assert abs(np.exp(nll.mean())-ref['ppl'])<.005
    assert sum(pred==y)==round(ref['top1_accuracy']*len(y))
rows=[]
for i in idx:
    rows.append([int(i+1),pieces[i+1],''.join(pieces[max(0,i-7):i+1]),*[ [float(nll[i]),int(rank[i]),int(pred[i])] for nll,rank,pred in metrics]])
print(json.dumps(rows,ensure_ascii=True))
'@
~~~

## 初次排查记录

较早的 NumPy 实现将归一化部分改成双精度累加，自研总损失 491.06786 与既有记录偏差超过当时设的 0.002，触发断言。以下命令保留供查证，正式结果用上面的 PyTorch 计算。

~~~powershell
python -c @'
import hashlib, json, subprocess, struct, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
root=Path('results/int8-dec14')
ids=json.loads((root/'cases.json').read_text())['zh']
score=json.loads((root/'score.json').read_text())['zh']
sha={r['name']:r['sha256'] for r in (json.loads(l) for f in ('hidden','split-check') for l in (root/(f+'.jsonl')).read_text(encoding='utf8').splitlines()) if r['case']=='zh'}
def board(cmd):
    return subprocess.check_output(['ssh','-o','ConnectTimeout=6','-o','BatchMode=yes','rk3576','cd /userdata/ai-infra/research/int8-dec14 && '+cmd])
assert sha['custom']==sha['m64']
assert json.loads(board('cat cases.json'))['zh']==ids
def hidden(name):
    blob=board('cat '+name+'-zh.f32')
    assert hashlib.sha256(blob).hexdigest()==sha[name]
    return np.frombuffer(blob,dtype='<f4').reshape(len(ids),896)[:-1]
names=['m64','rk8','fp16']
acts=[hidden(n) for n in names]
model='../../models/Qwen2.5-0.5B-Instruct/'
vocab=json.loads(board('cat '+model+'tokenizer.json'))['model']['vocab']
rev={v:k for k,v in vocab.items()}
bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
missing=[x for x in range(256) if x not in bs]
dec={chr(b):b for b in bs}
dec.update({chr(256+i):b for i,b in enumerate(missing)})
pieces=[bytes(dec[c] for c in rev[x]).decode('utf8',errors='replace') for x in ids]
path=model+'model.safetensors'
prefix=board('head -c 1024 '+path)
offset=struct.unpack('<Q',prefix[:8])[0]+8
blob=board('head -c '+str(offset+272269312)+' '+path)
t=json.loads(blob[8:offset])['model.embed_tokens.weight']
assert t['dtype']=='BF16' and t['shape']==[151936,896] and t['data_offsets']==[0,272269312]
data=np.frombuffer(blob,dtype='<u2',offset=offset).reshape(151936,896)
y=np.array(ids[1:])
idx=np.arange(len(y))
def project(x):
    logits=np.empty((len(x),len(data)),np.float32)
    for start in range(0,len(data),8192):
        wt=data[start:start+8192].astype(np.uint32)
        wt<<=16
        logits[:,start:start+len(wt)]=x @ wt.view(np.float32).T
    return logits
def measure(a):
    real=a[idx,y]
    rank=1+(a>real[:,None]).sum(axis=1)
    nll=np.logaddexp.reduce(a.astype(np.float64),axis=1)-real
    return nll,rank,a.argmax(axis=1)
a=project(np.vstack(acts))
metrics=[measure(l) for l in np.split(a,len(names))]
for name,(nll,rank,pred) in zip(names,metrics):
    ref=score['custom' if name=='m64' else name]
    print(name,'nll',nll.sum(),'ppl',np.exp(nll.mean()),'hit',sum(pred==y),flush=True)
    assert abs(nll.sum()-ref['nll'])<.002
    assert sum(pred==y)==round(ref['top1_accuracy']*len(y))
rows=[]
for i in idx:
    rows.append([int(i+1),pieces[i+1],''.join(pieces[max(0,i-7):i+1]),*[ [float(nll[i]),int(rank[i]),int(pred[i])] for nll,rank,pred in metrics]])
print(json.dumps(rows,ensure_ascii=True))
'@
~~~

## Git 记录

~~~powershell
git add -- docs/int8-zh-ppl-commands.md results/int8-dec14/zh-token-ppl.md
git diff --cached --check
git commit -m "Explain the Chinese shared-head perplexity gap using per-token losses" -- docs/int8-zh-ppl-commands.md results/int8-dec14/zh-token-ppl.md
git push origin codex/int8-eval-dec14
git status --short --branch
~~~
