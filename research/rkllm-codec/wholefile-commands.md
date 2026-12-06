# 完整文件验证：实验命令台账

日期 2026-12-06。命令由 Windows PowerShell 发起；SSH 内层实际在 VM。Windows 的研究 checkout 为 F:/ToolsForFuture/RKLLM-Format-Study。下列条目覆盖环境检查、官方转换、生成对照与候选文件、失败及差异检查、回传、校验和临时副本清理。独立比较器未使用 --require-identical 时退出 0 表示比较已完成，而非文件一致，判定以结果 JSON 的 identical / different_bytes 为准。三个后台任务的最终退出码均为 0；模型不同的消融比较保留在结果 JSON。

## 1. WIN；0

```powershell
git status --short --branch
```

## 2. WIN；0

```powershell
Get-Content -Raw scripts/convert/hf2rkllm.py
```

## 3. WIN → VM；0

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && df -h . && free -h && ls -lh build/rkllm && ls -d build/codec-study.*'
```

## 4. WIN → VM；1

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && ls -lh models && df -h /tmp && ls -ld build/wholefile*'
```

## 5. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && mktemp -d "$PWD/build/wholefile.XXXXXX"'
```

## 6. WIN → VM；see SDK repeat results

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && for mode in fp16 w4a16 w8a8; do /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B ../../scripts/convert/hf2rkllm.py --model "../../models/Qwen2.5-0.5B-Instruct" --out "oracle_$mode.rkllm" --dtype "$mode" --target rk3576 --npu-core 1 > "$mode.log" 2>&1 || { tail -c 1200 "$mode.log"; exit 1; }; sha256sum "oracle_$mode.rkllm"; cmp -s "oracle_$mode.rkllm" "../rkllm/qwen2.5-0.5b_$mode.rkllm"; echo "$mode SDK_repeat_cmp=$?"; done'
```

## 7. WIN → VM；0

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
def block(d):
    off=d.find(b'RLLM\0\0\0\0\1\0\0\0\0\0\0\0')
    assert off>0
    v=struct.unpack_from('<QQQ',d,off+16)
    return off,off+256,off+256+sum(v)
import numpy as np
for p in files:
 with mm(p) as d:
    t=Directory(d);inner,_,wp=block(d);print(p.name, inner, 'side',t.data, 'rllm',wp)
    for j in (1,3,290):
      dim,ty,ro=t.records[j][1:];st=t.data+ro;n=dim[1]
      if ty==102: print(j,n,[(np.frombuffer(d,'<f4',n,st+j*n*4).min(),np.frombuffer(d,'<f4',n,st+j*n*4).max(),d[st+j*n*4:st+j*n*4+12].hex()) for j in (0,1)])
    print('u8 reserved etc',len(d)-wp-28)

'@ | ssh -o BatchMode=yes vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 8. WIN → VM；0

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
w=f32(weights('model.embed_tokens.weight')[:896*64]).reshape(64,896)
with mm(files[2]) as d:
 t=Directory(d); s=t.data+t.records[-1][3];n=151936
 a=np.frombuffer(d,'<f4',64,s).copy()
 b=np.frombuffer(d,'<f4',64,s+n*4).copy()
 q=np.rint(w/a[:,None]).clip(-127,127).astype('i1')
 print('scales',np.array_equal(np.max(abs(w),axis=1)/127,a),a[:4]);print('compens',q.sum(axis=1)[:9],b[:9])
 print('ratio',b[:9]/q.sum(axis=1)[:9])

'@ | ssh -o BatchMode=yes vm-ai 'cd /tmp && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -'
```

## 9. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'find "/home/tronlong/Desktop/AI Infra" -maxdepth 5 -iname "*zero*" -print'
```

## 10. WIN → VM；0

```powershell
scp -o BatchMode=yes research/rkllm-codec/make_control.py 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/'
```

## 11. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B make_control.py ../../models/Qwen2.5-0.5B-Instruct control/Qwen2.5-0.5B-Instruct'
```

## 12. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -lh && tail -c 430 w4a16.log'
```

## 13. WIN → VM；0

```powershell
scp -o BatchMode=yes research/rkllm-codec/fixed_plan.py research/rkllm-codec/rkllm_codec.py 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/'
```

## 14. WIN → VM；see control exports

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python && for i in $(seq 1 240); do grep -q RESULT_JSON w8a8.log 2>/dev/null && break; sleep 2; done && grep -q RESULT_JSON w8a8.log && for mode in fp16 w4a16 w8a8; do "$PY" -B ../../scripts/convert/hf2rkllm.py --model control/Qwen2.5-0.5B-Instruct --out "control/$mode.rkllm" --dtype "$mode" --target rk3576 --npu-core 1 > "control/$mode.log" 2>&1 || { tail -c 1200 "control/$mode.log"; exit 1; }; "$PY" -B fixed_plan.py "control/$mode.rkllm" control/Qwen2.5-0.5B-Instruct "plan_$mode.zip" || exit 1; rm -- "control/$mode.rkllm" || exit 1; done'
```

## 15. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -lh && ls -lh control && df -h .'
```

## 16. WIN → VM；0

```powershell
scp -o BatchMode=yes research/rkllm-codec/compare_image.py research/rkllm-codec/convert_fixed.py 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/'
```

## 17. WIN；0

```powershell
git status --short --branch
```

## 18. WIN → VM；1

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -lh plan*.zip && df -h .'
```

## 19. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -lh control && tail -c 320 control/fp16.log'
```

## 20. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export OPENBLAS_NUM_THREADS=1 && PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python && "$PY" -B convert_fixed.py ../../models/Qwen2.5-0.5B-Instruct plan_fp16.zip candidate_fp16.rkllm && "$PY" -B compare_image.py oracle_fp16.rkllm candidate_fp16.rkllm plan_fp16.zip'
```

## 21. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && df -h . && ls -lh plan*.zip && tail -c 280 control/w4a16.log'
```

## 22. WIN；0

```powershell
Get-PSDrive F | Select-Object Name,Free
```

## 23. WIN；0

```powershell
New-Item -ItemType Directory -Path 'F:/ToolsForFuture/RKLLM-Format-Study/build/wholefile-q1WEr1' | Select-Object -ExpandProperty FullName
```

## 24. WIN → VM；0

```powershell
scp -o BatchMode=yes 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/candidate_fp16.rkllm' 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/plan_fp16.zip' 'F:/ToolsForFuture/RKLLM-Format-Study/build/wholefile-q1WEr1/'
```

## 25. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -lh plan*.zip && tail -c 280 control/w4a16.log && df -h .'
```

## 26. WIN；0

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'F:/ToolsForFuture/RKLLM-Format-Study/build/wholefile-q1WEr1/candidate_fp16.rkllm' | Select-Object -ExpandProperty Hash
```

## 27. WIN → VM；0

```powershell
scp -o BatchMode=yes research/rkllm-codec/test_wholefile.py 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/'
```

## 28. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B -m unittest -v test_wholefile'
```

## 29. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -lh plan*.zip && df -h . && tail -c 180 control/w4a16.log'
```

## 30. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && cmp -s oracle_fp16.rkllm ../rkllm/qwen2.5-0.5b_fp16.rkllm && cmp -s candidate_fp16.rkllm oracle_fp16.rkllm && rm -- oracle_fp16.rkllm && df -h .'
```

## 31. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -lh plan*.zip && tail -c 220 control/w4a16.log && df -h .'
```

## 32. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && ls -l plan*.zip && head -c 380 control/w8a8.log'
```

## 33. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export OPENBLAS_NUM_THREADS=1 && PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python && "$PY" -B convert_fixed.py ../../models/Qwen2.5-0.5B-Instruct plan_w4a16.zip candidate_w4a16.rkllm && "$PY" -B compare_image.py oracle_w4a16.rkllm candidate_w4a16.rkllm plan_w4a16.zip'
```

## 34. WIN → VM；0

```powershell
@'
import sys, json
from pathlib import Path
import numpy as np
from rkllm_codec import mapping,unpack_weights
from fixed_plan import outer_records
root=Path(".")
def diff(a,b,off1,off2,n):
    return sum(int(np.count_nonzero(np.frombuffer(a,"u1",min(n-i,1<<20),off1+i)!=np.frombuffer(b,"u1",min(n-i,1<<20),off2+i))) for i in range(0,n,1<<20))
for mode in sys.argv[1:]:
 with mapping(root/("oracle_"+mode+".rkllm")) as a, mapping(root/("candidate_"+mode+".rkllm")) as b:
    _,ta=unpack_weights(a);_,tb=unpack_weights(b)
    for k in ("blk.0.attn_q.weight_B","blk.0.attn_k.weight_B","blk.0.attn_v.weight_B","blk.0.ffn_down.weight_B","output.weight_B"):
        ra,rb=ta[k],tb[k]; print(mode,k,ra["size"],diff(a,b,ra["offset"],rb["offset"],ra["size"]))
    posa,ma=outer_records(a);posb,mb=outer_records(b);key="output.weight";n=ma[key]["shape"][0]
    print(mode,'head scales & sums',n*8,diff(a,b,posa+ma[key]["rel"],posb+mb[key]["rel"],n*8))

'@ | ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B - w4a16'
```

## 35. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && tail -c 480 control/w8a8.log && df -h .'
```

## 36. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'sed -n "36,60p" /home/tronlong/miniforge3/envs/RKLLM-Toolkit/lib/python3.8/site-packages/rkllm/api/rkllm.py'
```

## 37. WIN → VM；see opt-level 0 results

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python && for i in $(seq 1 240); do test -f plan_w8a8.zip && break; sleep 2; done && test -f plan_w8a8.zip && for mode in w4a16 w8a8; do "$PY" -B ../../scripts/convert/hf2rkllm.py --model ../../models/Qwen2.5-0.5B-Instruct --out "off_$mode.rkllm" --dtype "$mode" --opt-level 0 --target rk3576 --npu-core 1 > "off_$mode.log" 2>&1 || { tail -c 800 "off_$mode.log"; exit 1; }; sha256sum "off_$mode.rkllm"; done'
```

## 38. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && tail -c 220 control/w8a8.log && ls -lh plan*.zip && df -h .'
```

## 39. WIN；0

```powershell
git remote -v
```

## 40. WIN；0

```powershell
git ls-remote origin refs/heads/research/rkllm-weight-codec
```

## 41. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && grep -ao "Optimizing model: *[0-9]*%" control/w8a8.log | tail -1'
```

## 42. WIN；0

```powershell
Get-Content -TotalCount 10 research/rkllm-codec/README.md
```

## 43. WIN；0

```powershell
& 'F:/ToolsForFuture/Git/bin/bash.exe' -n research/rkllm-codec/reproduce_wholefile.sh
```

## 44. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && grep -ao "Optimizing model: *[0-9]*%" control/w8a8.log | tail -1'
```

## 45. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && tail -c 180 control/w8a8.log && df -h .'
```

## 46. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && tail -c 170 control/w8a8.log && ls -lh plan*.zip'
```

## 47. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export OPENBLAS_NUM_THREADS=1 && PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python && "$PY" -B convert_fixed.py ../../models/Qwen2.5-0.5B-Instruct plan_w8a8.zip candidate_w8a8.rkllm && "$PY" -B compare_image.py oracle_w8a8.rkllm candidate_w8a8.rkllm plan_w8a8.zip'
```

## 48. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B compare_image.py off_w4a16.rkllm candidate_w4a16.rkllm plan_w4a16.zip'
```

## 49. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && OPENBLAS_NUM_THREADS=1 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -B compare_image.py off_w8a8.rkllm candidate_w8a8.rkllm plan_w8a8.zip'
```

## 50. WIN → VM；see matched control plan

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python && "$PY" -B ../../scripts/convert/hf2rkllm.py --model control/Qwen2.5-0.5B-Instruct --out control/w4_off.rkllm --dtype w4a16 --opt-level 0 --target rk3576 --npu-core 1 > control/w4_off.log 2>&1 && "$PY" -B fixed_plan.py control/w4_off.rkllm control/Qwen2.5-0.5B-Instruct plan_w4_off.zip && rm -- control/w4_off.rkllm'
```

## 51. WIN → VM；0

```powershell
scp -o BatchMode=yes research/rkllm-codec/convert_fixed.py 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/'
```

## 52. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && export OPENBLAS_NUM_THREADS=1 && PY=/home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python && "$PY" -B convert_fixed.py ../../models/Qwen2.5-0.5B-Instruct plan_w4_off.zip candidate_w4_off.rkllm && "$PY" -B compare_image.py off_w4a16.rkllm candidate_w4_off.rkllm plan_w4_off.zip'
```

## 53. WIN → VM；0

```powershell
scp -o BatchMode=yes 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/candidate_w8a8.rkllm' 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/candidate_w4_off.rkllm' 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/plan_w8a8.zip' 'vm-ai:/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1/plan_w4_off.zip' 'F:/ToolsForFuture/RKLLM-Format-Study/build/wholefile-q1WEr1/'
```

## 54. WIN；0

```powershell
$checks=@{
'candidate_fp16'='4df93987a77d6e70aa2e0a895a986728f6c9b5fc4d8fbcea9d8cc9d67f2c1313'
'candidate_w8a8'='743ac35b75beeda2a42811a126f92487d39b9f5ef747b341208acc29fee5b18e'
'candidate_w4a16'='f825c1af1845cf753ae8623b0a8d79d2d9ec571aad139827e9412accd51cc812'
'candidate_w4_off'='2428bc72bc4da02c70638c86cb31747e5014c9ec3b14186911985244c18a69e7'
}
foreach($name in $checks.Keys) { $hash=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path 'F:/ToolsForFuture/RKLLM-Format-Study/build/wholefile-q1WEr1' ($name+'.rkllm'))).Hash; if($hash -ne $checks[$name]) {throw "$name hash mismatch"}; "$name $hash" }
```

## 55. WIN → VM；0

```powershell
ssh -o BatchMode=yes vm-ai 'cd "/home/tronlong/Desktop/AI Infra/build/wholefile.q1WEr1" && cmp -s oracle_w4a16.rkllm ../rkllm/qwen2.5-0.5b_w4a16.rkllm && cmp -s oracle_w8a8.rkllm ../rkllm/qwen2.5-0.5b_w8a8.rkllm && cmp -s off_w4a16.rkllm candidate_w4_off.rkllm && cmp -s off_w8a8.rkllm candidate_w8a8.rkllm && rm -- oracle_w4a16.rkllm oracle_w8a8.rkllm off_w4a16.rkllm off_w8a8.rkllm && df -h .'
```
