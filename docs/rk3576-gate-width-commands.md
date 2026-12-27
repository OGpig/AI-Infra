# Gate 和 Up 三种输出宽度的板端验证

[结果](../results/fieldbook/gate-width.md)。从 Windows 仓库根目录的 PowerShell 调用。SSH 引号内命令及通过标准输入交给 python3 的探针在 RK3576 执行。未使用虚拟机。环境基于 cee23b2。

## 1 · Windows

```powershell
rg -n '4096|4864|2432|gate_up|gateup' src/cpp/quantize.cpp src/cpp/npu/backend.hpp src/cpp/model/qwen.hpp 2>$null
rg -n '2432|4096.{0,22}(限制|上限|768|失败)|(?:限制|上限|失败).{0,30}4096|4864.{0,35}(失败|限制|不支持|超过|上限)' docs -g '*.md' -g '!*-commands.md' | Select-Object -First 50
```

## 2 · Windows

```powershell
Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 424 -First 60
Get-Content -Encoding UTF8 src/cpp/model/qwen.hpp | Select-Object -Skip 525 -First 49
rg -n 'K_LIMIT|nseg|K_limit|K_MAX' src/cpp/quantize.cpp
rg -n -i "(4864|2432)" tools -g '*.cpp' -g '*.py' | Select-Object -First 26
rg -n '4864|n upper|N <=|N .*4096|N：' docs/exp-20261208-cpu-to-npu-journey.md | Select-Object -First 22
rg --files | rg 'matmul_api.h|matmul.*(test|probe)|matmul.*cpp$' | Select-Object -First 22
```

## 3 · Windows

```powershell
rg -n 'RK3576|4096|K, N|K and N|limit' third_party/rknn/include/rknn_matmul_api.h
rg -n 'split_cores|\.gate|\.up|core_mask' src/cpp/npu/backend.hpp
Get-Content docs/exp-20261208-cpu-to-npu-journey.md -Encoding utf8 | Select-Object -Skip 306 -First 17
rg -n '2432|4864' results -g '*matmul*' -g '*bench*.md' -g '*probe*.txt' | Select-Object -First 10
```

## 4 · Windows → RK3576

```powershell
Get-Content results/fieldbook/matmul-layout-check.md -Encoding utf8 | Select-Object -Skip 47 -First 71; Get-Content third_party/rknn/include/rknn_matmul_api.h -Encoding utf8 | Select-Object -Skip 148 -First 16; Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 123 -First 66; ssh -o ConnectTimeout=4 -o BatchMode=yes rk3576 'cat /sys/kernel/debug/rknpu/load; free -m; pgrep -x infer; pgrep -x rk; uname -r'
```

## 5 · Windows

```powershell
Get-Content results/fieldbook/matmul-layout-check.md -Encoding utf8 | Select-Object -Skip 36 -First 17; rg -n 'idx|index|偏移|32 × 32' docs/rk3576-lab/02-weights.md | Select-Object -Last 10; Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 65 -First 54; git status --short --branch
```

## 6 · Windows → RK3576

```powershell
@'
import ctypes as c, numpy as np,struct,time,random,itertools,statistics
from contextlib import ExitStack
lib=c.CDLL("librknnrt.so")
i,p,u=c.c_int,c.c_void_p,c.c_uint64
def fn(name,result,*args):
 f=getattr(lib,"rknn_"+name)
 f.argtypes=args
 f.restype=result
 return f
create=fn("matmul_create",i,p,p,p)
allocate=fn("create_mem",p,u,c.c_uint32)
bind=fn("matmul_set_io_mem",i,u,p,p)
sync=fn("mem_sync",i,u,p,i)
run=fn("matmul_run",i,u)
mask=fn("matmul_set_core_mask",i,u,i)
free=fn("destroy_mem",i,u,p)
destroy=fn("matmul_destroy",i,u)
class Attr(c.Structure):
 _fields_=[("name",c.c_char*256),("nd",i),("dims",i*16),("size",c.c_uint32),("type",i)]
def ok(rc):
 if rc: raise RuntimeError(rc)
def prepare(x,b,n,core,stack):
 m,k=x.shape
 y=np.empty((m,n),np.int32)
 info=c.create_string_buffer(struct.pack("<4i4hih34x",m,k,n,2,1,0,0,0,0,0))
 io=(Attr*3)()
 ctx=u()
 ok(create(c.byref(ctx),info,c.byref(io)))
 stack.callback(destroy,ctx)
 ok(mask(ctx,core))
 for attr,arr in zip(io,[x,b,y]):
  assert attr.size==arr.nbytes and arr.flags.c_contiguous,(attr.size,arr.nbytes)
  mem=allocate(ctx,attr.size)
  if not mem: raise MemoryError
  stack.callback(free,ctx,mem)
  ok(bind(ctx,mem,c.byref(attr)))
  addr=p.from_address(mem).value
  if arr is x: a,ap=mem,addr
  if arr is b:
   c.memmove(addr,arr.ctypes.data,arr.nbytes)
   ok(sync(ctx,mem,1))
 xp,yp=x.ctypes.data,y.ctypes.data
 def call():
  c.memmove(ap,xp,x.nbytes)
  ok(sync(ctx,a,1))
  ok(run(ctx))
  ok(sync(ctx,mem,2))
  c.memmove(yp,addr,y.nbytes)
  return y
 return call
pack=open("research/int8-mixed/w60.pack","rb")
magic,ver,cnt,_,data,_,meta,_=struct.unpack("<4sIIIQQQQ",pack.read(48))
desc={}
for t in range(cnt):
 name,n,k,bits,ns,off,sz,sc=struct.unpack("<48siiiiQQQ",pack.read(88))
 desc[name.rstrip(bytes(1)).decode()]=(n,k,off,sz)
def part(key):
 n,k,off,sz=desc[key]
 pack.seek(data+off)
 return np.frombuffer(pack.read(sz),np.int8).reshape(n//32,k//32,32,32)
rng=np.random.default_rng(3576)
for op,core in [('gate',1),('up',2)]:
 native=np.concatenate([part('L0.'+op+'.nseg'+s) for s in '01'])
 w=native.transpose(0,2,1,3).reshape(4864,896).astype(np.int32)
 for m in [1,64]:
  x=rng.integers(-127,128,(m,896),dtype=np.int8)
  ref=x.astype(np.int32)@w.T
  with ExitStack() as stack:
   calls={}
   for dims in [(4096,768),(2432,2432),(4864,)]:
    print('test',op,m,dims,flush=True)
    fs=[]
    start=0
    try:
     for n in dims:
      fs.append(prepare(x,native[start//32:(start+n)//32],n,core,stack))
      start+=n
     y=np.concatenate([f() for f in fs],axis=1)
     print('errors',np.count_nonzero(y!=ref),'of',y.size,flush=True)
     if np.array_equal(y,ref): calls[dims]=fs
    except Exception as ex: print('failed',repr(ex),flush=True)
   def timed(dims):
    t=time.monotonic_ns()
    for f in calls[dims]: f()
    return (time.monotonic_ns()-t)/1000
   for d in calls:
    for _ in range(10):timed(d)
   order=list(itertools.permutations(calls))*12
   random.Random(3576).shuffle(order)
   rows={d:[] for d in calls}
   for perm in order:
    for d in perm:rows[d].append(timed(d))
   for d,r in rows.items():
    print(op,m,d,'rounds',len(r),'us p25/p50/p75',np.round(np.percentile(r,[25,50,75]),2),flush=True)
'@ | ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra && timeout 50 taskset -c 4 python3 -u -'
```

## 7 · Windows

```powershell
git add -- results/fieldbook/gate-width.md docs/rk3576-gate-width-commands.md
git diff --cached --check
if ($LASTEXITCODE -ne 0) {throw 'check'}
git commit -m "Measure split, equal and single-call INT8 Gate and Up widths on RK3576" -- results/fieldbook/gate-width.md docs/rk3576-gate-width-commands.md
if ($LASTEXITCODE -ne 0) {throw 'commit'}
git push origin codex/rk3576-fieldbook
if ($LASTEXITCODE -ne 0) {throw 'push'}
git rev-parse HEAD
git ls-remote origin refs/heads/codex/rk3576-fieldbook
git status --short --branch
```
