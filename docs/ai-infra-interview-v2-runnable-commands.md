# AI Infra 面试现场可运行命令

这份清单面向允许现场操作的面试场景。每条命令都标明运行环境、可观察结果和解释方法。命令基于当前项目三端环境，板端路径和工具均来自已核验配置。

|环境|入口|职责|路径|
|---|---|---|---|
|Windows|PowerShell|编辑、Git、SSH、传输|当前仓库根目录|
|Linux VM|ssh 别名 vm-ai|交叉编译、模型转换|/home/tronlong/Desktop/AI Infra|
|RK3576|ssh 别名 rk3576|部署、NPU 实测、debug|/userdata/ai-infra|

没有开发板时可以先完成 Windows 和 VM 部分。NPU debugfs 只能在 RK3576 上观察。

## 1. 一分钟确认三端环境

### 环境

Windows PowerShell，仓库根目录。

### 命令

```powershell
git status --short --branch
ssh vm-ai "uname -m; /usr/bin/aarch64-linux-gnu-gcc --version | head -1"
ssh rk3576 "uname -m; uname -r; cat /sys/kernel/debug/rknpu/version; ls -l /usr/lib/librknnrt.so"
```

### 预期结果

VM 输出 x86_64 和 aarch64-linux-gnu-gcc 11.4.0。开发板输出 aarch64、6.1.115-rt16、RKNPU v0.9.8 和 librknnrt.so。

### 怎么解释

VM 是 x86_64，产物面向 ARM64。板端 runtime 和驱动必须匹配。面试中可以用这条命令说明交叉编译与部署边界。

## 2. 用 Git 固定实验版本

### 环境

Windows PowerShell。

### 命令

```powershell
git branch --show-current
git log -3 --oneline --decorate
git status --short
git diff -- src/cpp/npu/backend.hpp src/cpp/model/qwen.hpp
```

### 预期结果

看到当前分支、提交号、工作区修改和后端差异。

### 怎么解释

性能数字必须和源码、模型、Pack、驱动版本绑定。实验记录至少保存提交号、模型哈希、Pack 哈希和板端二进制哈希。

### 注意

不要在已有修改的工作区执行 git reset --hard。

## 3. 用 rg 找到推理调用链

### 环境

Windows PowerShell。

### 命令

```powershell
rg -n "step_batch|matmul_rows|gemm_once|KV_MODE|ATTN_NPU|NATIVE_KV" src/cpp
rg -n "mmap|madvise|mlock|getrusage|clock_gettime" src/cpp tools
rg -n "4096|4864|K_LIMIT|nseg|kseg" src/cpp docs
```

### 预期结果

第一条会定位 Transformer 入口、矩阵后端和 KV 统计。第二条会定位 Linux 系统调用。第三条会定位 Gate、Up、Down 的形状与切分逻辑。

### 怎么解释

先用日志字段和函数名缩小范围，再阅读分支、线程和异常路径。最终输出错误时应寻找第一处错误中间张量。

## 4. 确认 RKNN Python 环境

### 环境

Windows PowerShell 发起，Python 在 Linux VM 执行。

### 命令

```powershell
ssh vm-ai 'source /home/tronlong/miniforge3/etc/profile.d/conda.sh && conda activate RKNN-Toolkit2 && python -c "import sys,numpy; print(sys.executable); print(sys.version.split()[0]); print(numpy.__version__)"'
ssh vm-ai '/home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python -c "from rknn.api import RKNN; print(RKNN)"'
```

### 预期结果

Python 路径是 RKNN-Toolkit2 环境，版本约 3.8.20，NumPy 约 1.24.4，并成功导入 rknn.api.RKNN。

### 怎么解释

模型转换在 VM 进行，板上只保留 runtime 和驱动。多个 conda 环境并存时要写绝对 Python 路径。

## 5. 读取模型配置

### 环境

Linux VM。

### 命令

```powershell
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && /home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python - <<''PY''
import json
from pathlib import Path
p=Path("models/Qwen2.5-0.5B-Instruct")
c=json.loads((p/"config.json").read_text())
for k in ("hidden_size","intermediate_size","num_hidden_layers","num_attention_heads","num_key_value_heads","vocab_size","max_position_embeddings"):
    print(k,c.get(k))
PY'
```

### 预期结果

关键值包括 hidden_size 896、intermediate_size 4864、层数 24、Q 头 14、KV 头 2、词表 151936。

### 怎么解释

14 个 Q 头和 2 个 KV 头说明 GQA。头维度是 896 除以 14，也就是 64。Gate 和 Up 输出宽度为 4864，Down 的归约维度也是 4864。

## 6. 读取 Safetensors 的张量偏移

### 环境

Linux VM，仅读取文件。

### 命令

```powershell
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && /home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python - <<''PY''
import json,struct
from pathlib import Path
p=Path("models/Qwen2.5-0.5B-Instruct/model.safetensors")
with p.open("rb") as f:
    n=struct.unpack("<Q",f.read(8))[0]
    h=json.loads(f.read(n))
for name in ("model.embed_tokens.weight","model.layers.0.mlp.gate_proj.weight","model.layers.0.mlp.down_proj.weight"):
    x=h[name]; lo,hi=x["data_offsets"]
    print(name,x["dtype"],x["shape"],lo,hi,hi-lo)
PY'
```

### 预期结果

Gate 形状是 [4864,896]，Down 形状是 [896,4864]，同时看到每个张量相对数据区的字节偏移。

### 怎么解释

Safetensors 的 data_offsets 相对数据区起点。文件绝对偏移还要加 8 字节长度字段和头部长度。忘记这一步会读错数据。

## 7. 用 CPU 参考矩阵乘生成可重复结果

### 环境

Linux VM。

### 命令

```powershell
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra" && /home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python - <<''PY''
import numpy as np
rng=np.random.default_rng(3576)
m,k,n=4,896,4864
x=rng.integers(-127,128,(m,k),dtype=np.int8)
w=rng.integers(-127,128,(n,k),dtype=np.int8)
y=x.astype(np.int32) @ w.astype(np.int32).T
print("X",x.shape,"W",w.shape,"Y",y.shape)
print("range",int(y.min()),int(y.max()),"checksum",int(y.astype(np.int64).sum()))
PY'
```

### 预期结果

形状是 X (4,896)、W (4864,896)、Y (4,4864)，并有确定的范围和 checksum。

### 怎么解释

这是设备 INT32 输出的参考定义。先对比算子整数结果，再验证 scale、zero point 和最终 Logits。

## 8. 检查交叉编译器和 ELF

### 环境

Linux VM。

### 命令

```bash
cat >/tmp/hello.cpp <<'CPP'
#include <iostream>
int main(){std::cout<<"hello aarch64\n";}
CPP
/usr/bin/aarch64-linux-gnu-g++ -O2 -static -std=c++17 /tmp/hello.cpp -o /tmp/hello.aarch64
file /tmp/hello.aarch64
/usr/bin/aarch64-linux-gnu-readelf -h /tmp/hello.aarch64 | grep -E 'Class|Machine|Type'
```

### 预期结果

file 报告 ARM aarch64 ELF。readelf 报告 ELF64 和 Machine AArch64。

### 怎么解释

这是从 VM 交叉生成 ARM64 产物的最小闭环。静态链接可以减少基础运行库差异，NPU runtime 仍需单独处理。

## 9. 把 ARM 程序传到板上运行

### 环境

Windows PowerShell 发起，编译在 VM，运行在板。

### 命令

```powershell
scp vm-ai:/tmp/hello.aarch64 "$env:TEMP/hello.aarch64"
scp "$env:TEMP/hello.aarch64" rk3576:/userdata/ai-infra/hello.aarch64
ssh rk3576 'chmod +x /userdata/ai-infra/hello.aarch64 && file /userdata/ai-infra/hello.aarch64 && /userdata/ai-infra/hello.aarch64'
```

### 预期结果

输出 hello aarch64。出现 Exec format error 通常是架构错误，出现动态库错误时查 readelf -d 和板端库路径。

## 10. 运行 Pack 验证器

### 环境

Linux VM。

### 命令

```powershell
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra/research/int8-affine" && sha256sum w60.pack && /home/tronlong/miniforge3/envs/RKNN-Toolkit2/bin/python verify_affine.py --model ../../models/Qwen2.5-0.5B-Instruct --mixed w60.pack'
```

### 预期结果

验证器检查 Pack 头、段数量、权重编码、scale、zero point 和对应 HF 张量，成功时返回码为 0。

### 怎么解释

Pack 校验只说明格式和量化映射正确，不等于 NPU 已执行，也不等于整模型困惑度正确。三层验证要分开。

## 11. 在板上跑一个确定性请求

### 环境

RK3576。

### 命令

```bash
cd /userdata/ai-infra/research/resident-vs-rk8
sha256sum infer ../int8-mixed/w60.pack ../../models/Qwen2.5-0.5B-Instruct/model.safetensors
taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct \
  --steps 1 --pack ../int8-mixed/w60.pack --bits 8 \
  --mode npu-all --attention npu-resident --ids 16
```

### 预期结果

程序完成初始化并输出一个 Token ID，同时日志中出现 warmup、NPU 或 KV 统计。

### 怎么解释

固定 ID、固定步数和固定 Pack 可以用于最小复现。启动失败先查路径、动态库、Pack 版本和参数。

## 12. 采集阶段时间线

### 环境

RK3576，采集器在 /userdata/ai-infra/research/fieldbook。

### 命令

```bash
cd /userdata/ai-infra/research/fieldbook
python3 capture.py interview-pass.json
python3 analyze.py interview-pass.json
head -c 500 interview-pass.json
```

### 预期结果

JSON 中有 launch、marks、children、samples 和 meta。分析结果分为 init、prefill、decode。marks 应包含 main、ready 和 24 个 token 标记。

### 怎么解释

ready 到首 Token 是 TTFT，后续 Token 的平均间隔是 TPOT。采样器同时记录 RSS、缺页、线程状态和 NPU 负载。

## 13. 对比普通运行和 strace

### 环境

RK3576。

### 命令

```bash
cd /userdata/ai-infra/research/fieldbook
python3 capture.py plain-interview.json --mode plain
python3 capture.py trace-interview.json --mode trace
cat trace-interview.strace
python3 analyze.py plain-interview.json trace-interview.json
```

### 预期结果

strace 会列出 futex、ioctl、mmap、munmap、mlock 等调用的次数和耗时。已有一次实测中普通 Decode 约 69.65 ms 每 Token，strace 运行约 131.18 ms。

### 怎么解释

strace 用于定位等待和调用类型，不适合与无跟踪运行混合做性能主表。多线程累计系统调用时间可能大于墙钟时间。

## 14. 观察线程和等待点

### 环境

RK3576，推理运行期间执行。

### 命令

```bash
pid=$(pgrep -n -x infer)
ps -L -p "$pid" -o pid,tid,psr,stat,comm
taskset -pc "$pid"
for t in /proc/"$pid"/task/*; do
  echo "$t"
  grep -E 'State|Cpus_allowed_list|voluntary_ctxt_switches|nonvoluntary_ctxt_switches' "$t/status"
  cat "$t/wchan"
  cat "$t/schedstat"
done
```

### 预期结果

可以看到 TID、最近运行 CPU、线程状态、允许 CPU 范围和等待点。futex_wait_queue 常表示条件变量等待，rknpu_submit_ioctl 表示设备提交路径。

### 怎么解释

psr 只是最近运行的 CPU。Cpus_allowed_list 才是允许范围。线程数量不等于并行度。

## 15. 观察内存、缺页和磁盘

### 环境

RK3576。

### 命令

```bash
pid=$(pgrep -n -x infer)
grep -E 'VmSize|VmRSS|VmHWM|VmLck|RssAnon|RssFile|RssShmem|Threads' /proc/"$pid"/status
grep -E 'Rss|Pss|Private|Shared|Locked|Swap' /proc/"$pid"/smaps_rollup
cat /proc/"$pid"/stat | sed 's/.*)//' | awk '{print "state="$1,"minflt="$8,"majflt="$10,"utime="$12,"stime="$13}'
grep mmcblk0p8 /proc/diskstats
cat /sys/block/mmcblk0/mmcblk0p8/stat
```

### 预期结果

可以看到 RSS、峰值 RSS、锁页、文件页、匿名页、缺页和分区读计数。板上没有 Swap。

### 怎么解释

VSZ 是虚拟范围，RSS 是驻留页，PSS 会分摊共享页，VmHWM 是历史峰值。大缺页不能直接乘 4096 推断磁盘字节。分区计数是系统级观察，要和进程计数及时间窗口对应。

## 16. 观察 NPU 负载和频率

### 环境

RK3576。

### 命令

```bash
cat /sys/kernel/debug/rknpu/version
cat /sys/kernel/debug/rknpu/load
cat /sys/kernel/debug/rknpu/freq
cat /sys/class/devfreq/27700000.npu/cur_freq
cat /sys/class/devfreq/27700000.npu/governor
cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq
```

### 预期结果

驱动通常为 v0.9.8，NPU 频率约 700000000 Hz，governor 为 rknpu_ondemand。CPU 频率通常以 kHz 读出。

### 怎么解释

NPU 负载是驱动统计窗口，短任务可能漏采样，也可能有滞后。需要结合应用层调用计数、时标、线程等待和输出正确性。

## 17. 通过 readelf 和哈希确认部署一致

### 环境

Windows PowerShell 发起，命令在板端执行。

### 命令

```powershell
ssh rk3576 'file /userdata/ai-infra/research/resident-vs-rk8/infer'
ssh rk3576 'readelf -h /userdata/ai-infra/research/resident-vs-rk8/infer | grep -E "Class|Machine"'
ssh rk3576 'sha256sum /userdata/ai-infra/research/resident-vs-rk8/infer /usr/lib/librknnrt.so'
```

### 预期结果

程序是 AArch64 ELF，并得到二进制和 runtime 哈希。部署前后哈希不一致时先不要解释性能差异。

## 18. 面试时的一条完整口述路径

### 命令顺序

```text
1. ssh vm-ai 和 ssh rk3576 确认架构、编译器、驱动和 runtime。
2. git log 和 sha256sum 固定源码、模型、Pack 和二进制。
3. config.json 与 Safetensors 头部确认模型形状。
4. rg 找到 step_batch、gemm_once、KV 和系统调用。
5. VM 用 readelf、file 和交叉编译器确认产物。
6. 板端用 capture.py 切出 init、prefill、decode。
7. 用 /proc、NPU debugfs、分区 stat 和 strace 解释瓶颈。
8. 用 analyze.py 复算数据，再决定下一次只改一个变量。
```

### 可直接回答

我先固定版本和环境，再确认模型形状和权重布局。之后把推理分成初始化、Prefill 和 Decode，用程序时标和 Linux 计数器分别测墙钟、CPU、RSS、缺页、磁盘和 NPU。若需要定位系统调用，用 strace 做单独诊断，因为它会改变时序。最后用算子级 CPU 参考和整模型质量指标验证改动，不把一次 top 截图当结论。

### 边界

性能数字来自固定 RK3576、Qwen2.5-0.5B、固定输入和驱动版本。换板卡、模型、频率、线程数或 Pack 后要重新采集。
