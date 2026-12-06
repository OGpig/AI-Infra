# RKLLM 格式研究：命令台账

2026-12-06，Windows PowerShell 发起。外层本地命令标为 WIN；含 SSH 的条目远端 Python / Shell 在 VM，scp 是 WIN 向 VM 传输。原本地仓库只读，代码在独立 checkout。开发板未参与。下列为按序执行的检索、探测和验证命令，不含纯编辑工具操作。探索时两次候选文件或路径未命中，尝试调用需参数的 OpList 也只返回错误，不作为依据；完整结果和有效验证见 README 与结果 JSON。

## 1. WIN；进程退出码 0

```powershell
Get-Location
```

## 2. WIN；进程退出码 0

```powershell
foreach ($q in 'rkllm gguf','rkllm parser','rkllm reverse engineering','rkllm format in:readme rkllm unpack','rockchip NPU matmul reverse') {
  $u='https://api.github.com/search/repositories?per_page=8&q='+[uri]::EscapeDataString($q)
  try {$r=Invoke-RestMethod $u -TimeoutSec 9; $q; $r.total_count; $r.items|Select-Object full_name,description|Format-List} catch { $_.Exception.Message }
}
```

## 3. WIN；进程退出码 0

```powershell
foreach ($q in 'rockchip npu reverse engineering','rk3588 npu bare metal','rkllm tensor in:name,description,readme rknpu gguf parser') {
 $q; try {(Invoke-RestMethod ('https://api.github.com/search/repositories?per_page=6&q='+[uri]::EscapeDataString($q)) -TimeoutSec 6).items | select full_name,description | Format-List} catch {$_.Exception.Message}
}
```

## 4. WIN；进程退出码 0

```powershell
git status --short --branch
```

## 5. WIN；进程退出码 1

```powershell
rg -n '^(class|def)|W4|W8|FlatBuffer|NPU|offset' tools/rkllm_*py
```

## 6. WIN；进程退出码 0

```powershell
rg -n '^(class|def)|FlatBuffer|112' tools -g 'rkllm*.py'
```

## 7. WIN；进程退出码 0

```powershell
Get-Content -Encoding utf8 tools/rkllm_fmt.py -TotalCount 150
```

## 8. WIN；进程退出码 0

```powershell
foreach ($n in 'mtx512/rk3588-npu','cuiwader51/rk-npu-llm','airockchip/rknn-toolkit2','netron/netron','datakurre/rkllm-toolkit-cli') {
 try {$r=Invoke-RestMethod "https://api.github.com/repos/$n/git/trees/HEAD?recursive=1" -TimeoutSec 8; $n; $r.sha; $r.tree.path | Where-Object { $_ -match 'matmul|int4|packing|quantiz|gguf\.js|rknn\.js|rkllm.*\.py' } | Select-Object -First 14 }catch {$_.Exception.Message}
}
```

## 9. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
class Directory:
    def __init__(self,d):
        self.d=d;self.pos=0
        self.magic,self.ver,self.nt,self.nk=self.take("<IIQQ")
        assert self.ver==3 and self.nt==291 and self.nk==28
        def string():
            n,=self.take("<Q"); start=self.pos; self.pos+=n
            assert self.pos<=len(d)
            return start,n
        def val(t):
            if t==8:return string()
            if t==9:
                it,n=self.take("<IQ")
                if it==8:
                    for _ in range(n):string()
                else:self.pos+=struct.calcsize("<"+formats[it])*n
                return (it,n)
            return self.take("<"+formats[t])[0]
        formats={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
        self.kv=[]
        for k in range(self.nk):
            st,n=string(); t,=self.take("<I");self.kv.append((st,n,t,val(t)))
        self.records=[]
        for j in range(self.nt):
            st,n=string(); nd,=self.take("<I");assert 0<nd<=4,(self.pos,j,nd)
            dims=self.take("<"+"Q"*nd); typ,off=self.take("<IQ")
            self.records.append((d[st:st+n],dims,typ,off))
        self.data=(self.pos+31)//32*32
    def take(self,fmt):
        r=struct.unpack_from(fmt,self.d,self.pos);self.pos+=struct.calcsize(fmt);return r
for p in files:
 with mm(p) as d:
    t=Directory(d); start=t.data+t.records[-1][3]
    print(p.name,start,d[start:start+192].hex(' '),repr(d[start:start+100]))
from rkllm.llmFbs import Model, Buffer,Tensor,Operator
for mod in [Model,Buffer,Tensor,Operator]:
 c=getattr(mod,mod.__name__.split('.')[-1]);print(c.__name__,[x for x in dir(c) if not x.startswith('_')])
'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 10. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
class Directory:
    def __init__(self,d):
        self.d=d;self.pos=0
        self.magic,self.ver,self.nt,self.nk=self.take("<IIQQ")
        assert self.ver==3 and self.nt==291 and self.nk==28
        def string():
            n,=self.take("<Q"); start=self.pos; self.pos+=n
            assert self.pos<=len(d)
            return start,n
        def val(t):
            if t==8:return string()
            if t==9:
                it,n=self.take("<IQ")
                if it==8:
                    for _ in range(n):string()
                else:self.pos+=struct.calcsize("<"+formats[it])*n
                return (it,n)
            return self.take("<"+formats[t])[0]
        formats={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
        self.kv=[]
        for k in range(self.nk):
            st,n=string(); t,=self.take("<I");self.kv.append((st,n,t,val(t)))
        self.records=[]
        for j in range(self.nt):
            st,n=string(); nd,=self.take("<I");assert 0<nd<=4,(self.pos,j,nd)
            dims=self.take("<"+"Q"*nd); typ,off=self.take("<IQ")
            self.records.append((d[st:st+n],dims,typ,off))
        self.data=(self.pos+31)//32*32
    def take(self,fmt):
        r=struct.unpack_from(fmt,self.d,self.pos);self.pos+=struct.calcsize(fmt);return r
for p in files:
 with mm(p) as d:
    t=Directory(d); a=t.data+t.records[-1][3]; x=d.find(b'RLLM\x00\x00\x00\x00',a,a+8*1024*1024)
    sizes=struct.unpack_from('<5Q',d,x); print(p.name,x,sizes,'remaining to q if fp',285847776-x-sum(sizes[2:]))
    for y in [128,256,512,1024,4096]: print(y,repr(d[x+y:x+y+40]))
    print('first nonzero >=40',next(j for j in range(40,8192) if d[x+j]))

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 11. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
from rkllm.llmFbs.Model import Model
from rkllm.llmFbs.MatMulParams import MatMulParams
print('Params',[s for s in dir(MatMulParams) if not s.startswith('_')])
for p in files:
 with mm(p) as d:
    off,fb,start=block(d);m=Model.GetRootAs(d,fb); print(p.name,start,m.Version(),m.TensorsLength(),m.OperatorsLength())
    for j in range(12):
        t=m.Tensors(j); print(j,t.Name(),t.Type(),t.Layout(),t.Category(),t.OrigShapeAsNumpy(),t.ShapeAsNumpy(),t.PlanOffset(),t.PlanSize())
    for j in [0,m.OperatorsLength()-1]:
        a=m.Operators(j);mp=a.MatmulParams(); print(a.Name(),a.InputsAsNumpy(),a.OutputsAsNumpy(),mp)

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 12. WIN；进程退出码 0

```powershell
$base='https://raw.githubusercontent.com/airockchip/rknn-toolkit2/2c723177a94fac65cbc036d722907ddbc91980cf/rknpu2'
$r=Invoke-RestMethod ($base+'/examples/rknn_matmul_api_demo/src/matmul_api_demo.cpp') -SkipHttpErrorCheck
($r -split "`n" | Select-String 'int4|native_layout|B_layout' | Select-Object -First 12).Line
$r=Invoke-RestMethod 'https://raw.githubusercontent.com/mtx512/rk3588-npu/472394787d3ff5ac62dc0f02095d672712301b9d/tests/matmul_int8.c'
($r -split "`n"|Select-String 'weight|feature|offset'|Select-Object -First 10).Line
```

## 13. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
from rkllm.llmFbs.Model import Model
with mm(files[1]) as d:
 _,fb,start=block(d);m=Model.GetRootAs(d,fb)
 for idx in [4,517,518,520,523,684]:
    t=m.Tensors(idx); print(idx,t.Name(),t.Type(),t.Layout(),t.Category(),t.OrigShapeAsNumpy(),t.ShapeAsNumpy(),t.PlanOffset(),t.PlanSize())
 for name,ob in [('model',m),('tensor',m.Tensors(4)),('op',m.Operators(0))]:
    t=ob._tab; pos=t.Pos;vt=pos-struct.unpack_from('<i',d,pos)[0];n=struct.unpack_from('<H',d,vt)[0]
    for j in range(4,n,2):
        o=t.Offset(j)
        if not o:continue
        loc=pos+o;v=struct.unpack_from('<I',d,loc)[0];tar=loc+v
        print(name,(j-4)//2,o,v,d[tar:tar+16].hex() if tar<len(d) else '')

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 14. WIN → VM；进程退出码 1

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
from rkllm.llmFbs.Model import Model
for p in files:
 with mm(p) as d:
    off,fb,start=block(d);m=Model.GetRootAs(d,fb);dm=m.DomainManage(0)
    print(p.name,{a:getattr(dm,a)() for a in dir(dm) if a[:1].isupper() and a not in ['Init','GetRootAs','GetRootAsDomainManage','DomainManageBufferHasIdentifier'] and not a.startswith("Get")})

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 15. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
from rkllm.llmFbs.Model import Model
for p in files:
 with mm(p) as d:
    off,fb,start=block(d);m=Model.GetRootAs(d,fb);dm=m.DomainManage(0)
    print(p.name,[ (s,getattr(dm,s)()) for s in dir(dm) if s.endswith('Size') or s.endswith('Offset') or s.endswith('Length')])
    print([s for s in dir(dm) if s[0].isupper()])
    for cat in (4,5):
      sel=[(t.PlanOffset()+t.PlanSize(), t.Name(),t.PlanSize()) for t in (m.Tensors(i) for i in range(m.TensorsLength())) if t.Category()==cat];print(cat,len(sel),max(sel,default=None),len(d)-start-28)

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 16. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
import numpy as np
h=mm(hf)
hn=struct.unpack_from('<Q',h)[0]
hd=json.loads(h[8:8+hn])
def weights(key):
    t=hd[key]; assert t['dtype']=='BF16'
    return np.ndarray((int(np.prod(t['shape'])),), '<u2',buffer=h,offset=8+hn+t['data_offsets'][0])
def f32(a):
    return (a.astype('<u4')<<16).view('<f4')
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
for p in files[1:]:
 with mm(p) as d:
    _,fb,st=block(d); n=k=896
    ref=f32(weights('model.layers.0.self_attn.q_proj.weight')).reshape(n,k)
    is4='w4' in p.name
    raw=np.frombuffer(d[st:st+(n*k//2 if is4 else n*k)],'u1')
    norm=np.frombuffer(d,'<f4',896,278221888 if is4 else 278323264).copy()
    normref=f32(weights('model.layers.0.input_layernorm.weight'))
    factor=normref/norm
    def score(x,y):return np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y))
    for reverse in ([False,True] if is4 else [False]):
        if is4:
            q=np.stack([raw&15,raw>>4][::-1 if reverse else 1],axis=1).ravel().astype('i1')
            q[q>=8]-=16
        else:q=raw.view('i1')
        rows=16 if is4 else 32
        codes=q.reshape(n//rows,k//32,rows,32).transpose(0,2,1,3).reshape(n,k)
        print(p.name, reverse,score(codes.astype('f4'),ref))
        if is4:
            src=np.frombuffer(d,'<f2',n*k//128,st+315047936).astype('f4')
            print('scales',src[:12])
            for step in [1,4,8,16,32,64,128,896]:
                scales=src.reshape(n//step,7,step).swapaxes(1,2).reshape(n,7)
                x=(codes.reshape(n,7,128)*scales[:,:,None]).reshape(n,k)
                print(step,round(float(score(x,ref*factor)),5),round(float(np.linalg.norm(x-ref*factor)/np.linalg.norm(ref*factor)),4))
        else:
            scale=np.frombuffer(d,'<f4',n,278217280).copy()
            x=codes*scale[:,None]
            print('alphas',scale[:4],score(x,ref*factor),np.linalg.norm(x-ref*factor)/np.linalg.norm(ref*factor))

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 17. WIN；进程退出码 0

```powershell
$r=Invoke-RestMethod 'https://api.github.com/repos/airockchip/rknn-toolkit2/git/trees/2c723177a94fac65cbc036d722907ddbc91980cf?recursive=1'
$r.tree.path | Where-Object {$_ -match 'rknn_matmul_api_demo/src/|rknn_matmul_api.h$'}
```

## 18. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
import numpy as np
h=mm(hf)
hn=struct.unpack_from('<Q',h)[0]
hd=json.loads(h[8:8+hn])
def weights(key):
    t=hd[key]; assert t['dtype']=='BF16'
    return np.ndarray((int(np.prod(t['shape'])),), '<u2',buffer=h,offset=8+hn+t['data_offsets'][0])
def f32(a):
    return (a.astype('<u4')<<16).view('<f4')
with mm(files[1]) as d:
 _,fb,st=block(d); raw=np.frombuffer(d[st:st+401408],np.uint8)
 x=f32(weights('model.layers.0.self_attn.q_proj.weight')).reshape(896,896); print(raw[:64],np.bincount(raw&15),np.bincount(raw>>4))
 fac=f32(weights('model.layers.0.input_layernorm.weight'))/np.frombuffer(d,'<f4',896,278221888).copy(); x*=fac
 scale=np.frombuffer(d,'<f2',896*7,st+315047936).astype('f4')
 gold=x.reshape(896,7,128); calc=np.max(np.abs(gold),axis=2)/7
 for step in [1,4,8,16,32,64,128,896]:
    sc=scale.reshape(896//step,7,step).transpose(0,2,1).reshape(896,7); print('scale',step,np.corrcoef(sc.ravel(),calc.ravel())[0,1])
 print('ref',x[0,:32]); print('scaleref',calc[:4,:])

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 19. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
import numpy as np
h=mm(hf)
hn=struct.unpack_from('<Q',h)[0]
hd=json.loads(h[8:8+hn])
def weights(key):
    t=hd[key]; assert t['dtype']=='BF16'
    return np.ndarray((int(np.prod(t['shape'])),), '<u2',buffer=h,offset=8+hn+t['data_offsets'][0])
def f32(a):
    return (a.astype('<u4')<<16).view('<f4')
with mm(files[1]) as d:
 _,fb,st=block(d); raw=np.frombuffer(d[st:st+401408],'u1');a=np.stack([raw&15,raw>>4],axis=1).ravel().astype('i1');a[a>=8]-=16
 w=f32(weights('model.layers.0.self_attn.q_proj.weight')).reshape(896,896)
 fac=f32(weights('model.layers.0.input_layernorm.weight'))/np.frombuffer(d,'<f4',896,278221888).copy(); w*=fac
 s=np.frombuffer(d,'<f2',896*7,st+315047936).astype('f4').reshape(7,896).T
 q=np.rint(w.reshape(896,7,128)/s[:,:,None]).clip(-7,7).reshape(w.shape).astype('i1')
 print('first',a[:64],q[0,:64]); results=[]
 for n1 in (1,4,8,16,32,64,128,896):
  for k1 in (8,16,32,64,128):
   for kg in (128,896):
    for order in ((0,2,1,3),(0,1,2,3),(2,0,1,3),(0,2,3,1)):
     cand=np.concatenate([q[:,i:i+kg].reshape(896//n1,n1,kg//k1,k1).transpose(order).ravel() for i in range(0,896,kg)])
     results.append((round((cand==a).mean(),6),n1,k1,kg,order))
 print(sorted(results,reverse=True)[:12])
'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 20. WIN；进程退出码 0

```powershell
git clone --single-branch --branch main git@github.com:OGpig/AI-Infra.git 'F:/ToolsForFuture/RKLLM-Format-Study'
```

## 21. WIN；进程退出码 0

```powershell
git switch -c research/rkllm-weight-codec
```

## 22. WIN；进程退出码 0

```powershell
git ls-files tools
```

## 23. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
from rkllm.llmFbs.Model import Model
with mm(files[1]) as d:
 _,fb,st=block(d);m=Model.GetRootAs(d,fb)
 for i in [7,517,518]:
    t=m.Tensors(i);tab=t._tab;print(i,t.PlanOffset(),t.PlanSize(),[(k,tab.Offset(4+2*k),struct.unpack_from('<II',d,tab.Pos+tab.Offset(4+2*k))) for k in (6,7) if tab.Offset(4+2*k)])
 print('base',st)

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 24. WIN → VM；进程退出码 0

```powershell
@'
import os, mmap, struct, json
from pathlib import Path
root = Path("/home/tronlong/Desktop/AI Infra")
base = root / "build/rkllm"
hf = root / "models/Qwen2.5-0.5B-Instruct/model.safetensors"
files = sorted(base.glob("qwen2.5-0.5b_*.rkllm"))
assert len(files) == 3
def mm(p):
    with p.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
import numpy as np
h=mm(hf)
hn=struct.unpack_from('<Q',h)[0]
hd=json.loads(h[8:8+hn])
def weights(key):
    t=hd[key]; assert t['dtype']=='BF16'
    return np.ndarray((int(np.prod(t['shape'])),), '<u2',buffer=h,offset=8+hn+t['data_offsets'][0])
def f32(a):
    return (a.astype('<u4')<<16).view('<f4')
with mm(files[1]) as d:
 _,fb,st=block(d); raw=np.frombuffer(d[st:st+401408],'u1')
 a=np.stack([raw&15,raw>>4],axis=1).ravel().astype('i1');a[a>=8]-=16
 actual=a.reshape(7,56,4,16,32).transpose(1,3,0,2,4).reshape(896,7,128)
 w=f32(weights('model.layers.0.self_attn.q_proj.weight')).reshape(896,896)
 fac=f32(weights('model.layers.0.input_layernorm.weight'))/np.frombuffer(d,'<f4',896,278221888).copy()
 for mode in ['float','bf16','fp16']:
    val=w*fac
    if mode=='fp16':val=val.astype('<f2').astype('f4')
    if mode=='bf16':val=(((val.view('<u4')+32767+((val.view('<u4')>>16)&1))>>16)<<16).view('<f4')
    v=val.reshape(896,7,128)
    ss=abs(v).max(-1)/7
    stored=np.frombuffer(d,'<f2',896*7,st+315047936).astype('f4').reshape(7,896).T
    for s in [ss,stored]:
        est=np.rint(v/s[:,:,None]).clip(-7,7)
        print(mode,np.sum(est!=actual),np.sum(ss.astype('<f2')!=stored))

'@ | ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 25. WIN → VM；进程退出码 0

```powershell
Get-Content -Raw -LiteralPath 'research/rkllm-codec/rkllm_codec.py' | ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B - build/rkllm/qwen2.5-0.5b_w4a16.rkllm --hf models/Qwen2.5-0.5B-Instruct/model.safetensors'
```

## 26. WIN；进程退出码 0

```powershell
foreach ($spec in @(@('lutzroeder/netron','source/rknn.js'),@('ggml-org/ggml','docs/gguf.md'),@('google/flatbuffers','python/flatbuffers/table.py'),@('airockchip/rknn-toolkit2','rknpu2/examples/rknn_matmul_api_demo/src/matmul_utils.cpp'),@('datakurre/rkllm-toolkit-cli','src/rkllm_toolkit_cli/__init__.py'))) {
 $name,$path=$spec
 try {$r=Invoke-RestMethod "https://api.github.com/repos/$name/contents/$path" -TimeoutSec 6; $r.html_url; $src=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($r.content))
 ($src -split "`n" | Select-String -Pattern 'RKNN|native_layout|int4|def Offset|def Vector|gguf_tensor_info|load_huggingface|rkllm.api' | Select-Object -First 3).Line } catch {$_.Exception.Message}
}
```

## 27. WIN → VM；进程退出码 0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && mktemp -d "$PWD/build/codec-study.XXXXXX"'
```

## 28. WIN → VM；进程退出码 0

```powershell
scp -o BatchMode=yes research/rkllm-codec/rkllm_codec.py research/rkllm-codec/check_sdk.py research/rkllm-codec/test_codec.py 'vm-ai:/home/tronlong/Desktop/AI Infra/build/codec-study.lNfNtV/'
```

## 29. WIN → VM；进程退出码 0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/codec-study.lNfNtV" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -m unittest -v test_codec'
```

## 30. WIN → VM；进程退出码 0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/codec-study.lNfNtV" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B check_sdk.py ../rkllm/qwen2.5-0.5b_*.rkllm'
```

## 31. WIN → VM；进程退出码 0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/codec-study.lNfNtV" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B rkllm_codec.py ../rkllm/qwen2.5-0.5b_w4a16.rkllm --hf ../../models/Qwen2.5-0.5B-Instruct/model.safetensors'
```
