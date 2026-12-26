# RK3576 分块矩阵乘校验记录

基于 16709aa。命令从 Windows PowerShell 发起，SSH 中的命令和管道输入的 Python 在 RK3576 上执行。未改动权重、模型与线上推理程序。参考路径从 HF 原始第 0 层独立量化并按普通行优先做矩阵乘，设备路径直接使用 w60.pack 的 INT8 权重。

## 1. 源码及依赖检查

第一次远端 NumPy 查询因引号转义失败，下一条已改为直接导入。

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
git log -1 --oneline
rg -n 'B_layout|A_layout|C_layout|const int32_t acc|row_scale|void gemm\(|nseg|kseg|part.data|xseg|std::copy_n|memcpy\(y|matmul_run' src/cpp/npu/backend.hpp
Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 422 -First 56
rg -n 'NATIVE|32,32|32\]\[32|int8.*layout' third_party/rknn/include/rknn_matmul_api.h
rg -n '比对|逐位|对拍|逐元素|对照|INT32|参考' docs/int8-affine.md docs/npu-matmul-api.md | Select-Object -First 22
Get-ChildItem 'C:/Users/ADMIN/.codex/visualizations/2026/12/06/01a248d7-e9bc-76c3-bf25-38d94e5d8acc' -Name
Test-Path 'build/infra-handbook/node_modules/playwright-core'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
rg -n -i 'native|na[tv]ive|rknn_matmul|verify' tools/int8_eval/verify_affine.py src/cpp/npu/backend.hpp | Select-Object -First 30
Get-Content -Encoding UTF8 third_party/rknn/include/rknn_matmul_api.h | Select-Object -Skip 120 -First 106
ssh -o BatchMode=yes -o ConnectTimeout=3 rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && ls -1; cat /sys/kernel/debug/rknpu/load; python3 -c "import importlib.util;print(importlib.util.find_spec(\x27numpy\x27))"'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06; head -125 native.py; python3 -c "import numpy;print(numpy.__version__)"'
Get-Content -Encoding utf8 tools/int8_eval/verify_affine.py | Select-Object -Skip 149 -First 42
Get-Content -Encoding utf8 third_party/rknn/include/rknn_matmul_api.h | Select-Object -First 116
[Console]::OutputEncoding = [Text.Encoding]::UTF8
rg -n 'RKNN_MAX_NAME_LEN|RKNN_MAX_DIMS|SYNC_TO_DEVICE|SYNC_FROM_DEVICE|typedef.*rknn_context|struct _rknn_tensor_memory|virt_addr|rknn_create_mem\(|rknn_destroy_mem\(' third_party/rknn/include/rknn_api.h | Select-Object -First 22
Get-Content results/int8-mixed/weights.json -Encoding UTF8 | Select-Object -First 5 | ForEach-Object {$_.Substring(0,[Math]::Min(900,$_.Length))}
rg -n "rknn_matmul_create|class MatmulInfo" tools research -g '*.py' | Select-Object -First 14
Get-Content -Encoding UTF8 src/cpp/npu/backend.hpp | Select-Object -Skip 65 -First 14
```

## 2. 真实权重与合成输入

前 3 行检查边界，第 4 行使用固定随机数。比较 NPU INT32 累加值与 CPU 参考。Gate 分段沿输出列拼接，Down 分段分配不同激活尺度后使用 FP64 还原并合并。此处由验证脚本执行拼接和加和，未调用 C++ 调度器。

```powershell
@'
import ctypes as c, numpy as np,struct,json
from pathlib import Path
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
free=fn("destroy_mem",i,u,p)
destroy=fn("matmul_destroy",i,u)
class Attr(c.Structure):
 _fields_=[("name",c.c_char*256),("nd",i),("dims",i*16),("size",c.c_uint32),("type",i)]
def ok(rc):
 if rc: raise RuntimeError(rc)
def npu(x,b,n):
 m,k=x.shape
 y=np.zeros((m,n),np.int32)
 info=c.create_string_buffer(struct.pack("<4i4hih34x",m,k,n,2,1,0,0,0,0,0))
 io=(Attr*3)()
 ctx=u()
 with ExitStack() as clean:
  ok(create(c.byref(ctx),info,c.byref(io)))
  clean.callback(destroy,ctx)
  for attr,arr in zip(io,[x,b,y]):
   assert attr.size==arr.nbytes and arr.flags.c_contiguous,(attr.size,arr.nbytes)
   mem=allocate(ctx,attr.size)
   if not mem: raise MemoryError
   clean.callback(free,ctx,mem)
   ok(bind(ctx,mem,c.byref(attr)))
   addr=p.from_address(mem).value
   if arr is not y:
    c.memmove(addr,arr.ctypes.data,arr.nbytes)
    ok(sync(ctx,mem,1))
  ok(run(ctx))
  ok(sync(ctx,mem,2))
  c.memmove(y.ctypes.data,addr,y.nbytes)
 return y
h=open("models/Qwen2.5-0.5B-Instruct/model.safetensors","rb")
length=struct.unpack("<Q",h.read(8))[0]
header=json.loads(h.read(length))
def hf(op):
 key=header["model.layers.0."+op+"_proj.weight"]
 start,end=key["data_offsets"]
 h.seek(8+length+start)
 return (np.frombuffer(h.read(end-start),"<u2").astype(np.uint32)<<16).view(np.float32).reshape(key["shape"])
pack=open("research/int8-mixed/w60.pack","rb")
magic,ver,cnt,_,data,_,meta,_=struct.unpack("<4sIIIQQQQ",pack.read(48))
desc={}
for t in range(cnt):
 name,n,k,bits,ns,off,sz,sc=struct.unpack("<48siiiiQQQ",pack.read(88))
 desc[name.rstrip(bytes(1)).decode()]=(t,n,k,off,sz,sc)
policy=pack.read(cnt)
def check(key,w,x):
 t,n,k,off,sz,sc=desc["L0."+key]
 assert policy[t]==0 and w.shape==(n,k)
 scale=np.max(np.abs(w),axis=1)/np.float32(127.)
 scale[scale==0]=1
 raw=np.clip(np.rint(w/scale[:,None]),-127,127).astype(np.int32)
 pack.seek(data+off)
 native=np.frombuffer(pack.read(sz),np.int8)
 pack.seek(meta+sc)
 np.testing.assert_array_equal(np.frombuffer(pack.read(4*n),"<f4"),scale)
 expected=x.astype(np.int32)@raw.T
 y=npu(np.ascontiguousarray(x),native,n)
 print(key,'shape',y.shape,'mismatches',np.count_nonzero(y!=expected),'maxdiff',np.abs(y-expected).max())
 np.testing.assert_array_equal(y,expected)
 return y,raw,scale
rng=np.random.default_rng(3576)
x=rng.integers(-127,128,(4,896),dtype=np.int8)
x[:3]=0
x[0,31]=1
x[1,32]=1
x[2,31:33]=[2,3]
qkv=np.vstack([hf('self_attn.'+s) for s in 'qkv'])
y,q,_=check("qkv",qkv,x)
print("qkv: elements [0,31] [0,32] [1,0]",q[0,31],q[0,32],q[1,0],"NPU y[:3,0]",y[:3,0])
g=hf("mlp.gate")
a,qa,_=check("gate.nseg0",g[:4096],x)
b,qb,_=check("gate.nseg1",g[4096:],x)
np.testing.assert_array_equal(np.hstack((a,b)),x.astype(np.int32)@np.vstack((qa,qb)).T)
print('N concat: PASS')
d=hf("mlp.down")
x=rng.integers(-127,128,(4,4864),dtype=np.int8)
x[:3]=0
x[0,4095]=1
x[1,4096]=1
x[2,4095:4097]=[2,3]
a,qa,sa=check("down.kseg0",d[:,:4096],x[:,:4096])
b,qb,sb=check("down.kseg1",d[:,4096:],x[:,4096:])
s1,s2=0.015625,0.03125
merged=a.astype('f8')*sa*s1+b.astype('f8')*sb*s2
whole=np.hstack((x[:,:4096].astype('f8')*s1,x[:,4096:].astype('f8')*s2))@np.hstack((qa*sa[:,None],qb*sb[:,None])).T
print('K merge with independent scales: maxdiff',float(np.max(abs(merged-whole))))
np.testing.assert_allclose(merged,whole,rtol=1e-10,atol=1e-10)
'@ | ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra && OPENBLAS_NUM_THREADS=1 python3 -'
```


```text
qkv shape (4, 1152) mismatches 0 maxdiff 0
qkv: elements [0,31] [0,32] [1,0] -13 10 16 NPU y[:3,0] [-13  10   4]
gate.nseg0 shape (4, 4096) mismatches 0 maxdiff 0
gate.nseg1 shape (4, 768) mismatches 0 maxdiff 0
N concat: PASS
down.kseg0 shape (4, 896) mismatches 0 maxdiff 0
down.kseg1 shape (4, 896) mismatches 0 maxdiff 0
K merge with independent scales: maxdiff 0.0
```

## 3. 故意传错布局的对照，以及单行和 64 行校验

负对照给 Native 接口传入普通行优先数据，只在进程内创建临时缓冲区。

```powershell
@'
import ctypes as c, numpy as np,struct,json
from pathlib import Path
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
free=fn("destroy_mem",i,u,p)
destroy=fn("matmul_destroy",i,u)
class Attr(c.Structure):
 _fields_=[("name",c.c_char*256),("nd",i),("dims",i*16),("size",c.c_uint32),("type",i)]
def ok(rc):
 if rc: raise RuntimeError(rc)
def npu(x,b,n):
 m,k=x.shape
 y=np.zeros((m,n),np.int32)
 info=c.create_string_buffer(struct.pack("<4i4hih34x",m,k,n,2,1,0,0,0,0,0))
 io=(Attr*3)()
 ctx=u()
 with ExitStack() as clean:
  ok(create(c.byref(ctx),info,c.byref(io)))
  clean.callback(destroy,ctx)
  for attr,arr in zip(io,[x,b,y]):
   assert attr.size==arr.nbytes and arr.flags.c_contiguous,(attr.size,arr.nbytes)
   mem=allocate(ctx,attr.size)
   if not mem: raise MemoryError
   clean.callback(free,ctx,mem)
   ok(bind(ctx,mem,c.byref(attr)))
   addr=p.from_address(mem).value
   if arr is not y:
    c.memmove(addr,arr.ctypes.data,arr.nbytes)
    ok(sync(ctx,mem,1))
  ok(run(ctx))
  ok(sync(ctx,mem,2))
  c.memmove(y.ctypes.data,addr,y.nbytes)
 return y
h=open("models/Qwen2.5-0.5B-Instruct/model.safetensors","rb")
length=struct.unpack("<Q",h.read(8))[0]
header=json.loads(h.read(length))
def hf(op):
 key=header["model.layers.0."+op+"_proj.weight"]
 start,end=key["data_offsets"]
 h.seek(8+length+start)
 return (np.frombuffer(h.read(end-start),"<u2").astype(np.uint32)<<16).view(np.float32).reshape(key["shape"])
pack=open("research/int8-mixed/w60.pack","rb")
magic,ver,cnt,_,data,_,meta,_=struct.unpack("<4sIIIQQQQ",pack.read(48))
desc={}
for t in range(cnt):
 name,n,k,bits,ns,off,sz,sc=struct.unpack("<48siiiiQQQ",pack.read(88))
 desc[name.rstrip(bytes(1)).decode()]=(t,n,k,off,sz,sc)
policy=pack.read(cnt)
def check(key,w,x):
 t,n,k,off,sz,sc=desc["L0."+key]
 assert policy[t]==0 and w.shape==(n,k)
 scale=np.max(np.abs(w),axis=1)/np.float32(127.)
 scale[scale==0]=1
 raw=np.clip(np.rint(w/scale[:,None]),-127,127).astype(np.int32)
 pack.seek(data+off)
 native=np.frombuffer(pack.read(sz),np.int8)
 pack.seek(meta+sc)
 np.testing.assert_array_equal(np.frombuffer(pack.read(4*n),"<f4"),scale)
 expected=x.astype(np.int32)@raw.T
 y=npu(np.ascontiguousarray(x),native,n)
 print(key,'shape',y.shape,'mismatches',np.count_nonzero(y!=expected),'maxdiff',np.abs(y-expected).max())
 np.testing.assert_array_equal(y,expected)
 return y,raw,scale
rng=np.random.default_rng(3576)
x=rng.integers(-127,128,(4,896),dtype=np.int8)
x[:3]=0
x[0,31]=1
x[1,32]=1
x[2,31:33]=[2,3]
qkv=np.vstack([hf('self_attn.'+s) for s in 'qkv'])
y,q,_=check("qkv",qkv,x)
bad=npu(x,q.astype(np.int8),1152)
print("first three expected",y[:3,0],"bad layout",bad[:3,0],"wrong elements",np.count_nonzero(y!=bad),"out of",y.size)
for m in (1,64):
 test=rng.integers(-127,128,(m,896),dtype=np.int8)
 check('qkv',qkv,test)
'@ | ssh -o BatchMode=yes rk3576 'cd /userdata/ai-infra && OPENBLAS_NUM_THREADS=1 python3 -'
```


```text
qkv shape (4, 1152) mismatches 0 maxdiff 0
first three expected [-13  10   4] bad layout [ -13  -67 -227] wrong elements 4541 out of 4608
qkv shape (1, 1152) mismatches 0 maxdiff 0
qkv shape (64, 1152) mismatches 0 maxdiff 0
```
