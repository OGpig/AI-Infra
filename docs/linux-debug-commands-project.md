# Linux 调试指令与 RK3576 项目实践

这份手册把常见 Linux 调试命令和当前 Qwen2.5-0.5B 部署项目对应起来。示例默认使用三端环境。

| 环境 | 连接方式 | 主要职责 |
|---|---|---|
| Windows | 本机 PowerShell 或 Git Bash | 编码、Git、SSH、文件同步 |
| Linux VM | `ssh vm-ai` 或 `ssh tronlong@192.168.31.17` | 交叉编译、模型转换、x86 侧检查 |
| RK3576 | `ssh rk3576` 或 `ssh root@192.168.31.153` | 部署、运行、性能采样、驱动调试 |

项目中的板端工作目录是 `/userdata/ai-infra`，Linux VM 工作目录是 `/home/tronlong/Desktop/AI Infra`。

## 一、基本原则

1. 先记录环境，再记录程序版本、Git commit 和运行参数。
2. 先区分冷启动与热启动，再比较性能。
3. 先用应用内部计时定位阶段，再用系统工具解释原因。
4. `strace`、`perf record` 和调试器会改变时序，诊断结果与正式性能结果分开保存。

## 二、系统和硬件

### `uname`

```bash
uname -a
uname -m
cat /proc/version
```

用于确认开发板是 AArch64，以及内核版本是否符合实验记录。交叉编译产物的目标架构需要与 `uname -m` 对齐。

### `lscpu`

```bash
lscpu
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
```

用于查看 CPU 核、线程拓扑、在线状态和频率。CPU 绑核实验先根据这里的编号选择执行核。

### `free` 和 `/proc/meminfo`

```bash
free -h
grep -E 'MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree' /proc/meminfo
```

用于判断 FP16、W8A8 和 W4A8 版本是否接近 2 GB 板端内存上限。完整词表、Pack、NPU context、KV Cache 和匿名内存需要一起观察。

### `df`、`du` 和 `findmnt`

```bash
df -h /userdata
du -sh /userdata/ai-infra/* 2>/dev/null
findmnt -T /userdata/ai-infra
```

用于确认模型、Pack、二进制、日志的空间，以及模型所在文件系统。文件系统和挂载属性会影响冷启动读取。

## 三、进程和线程

### `ps`

```bash
ps -eo pid,ppid,stat,psr,pcpu,pmem,rss,vsz,etime,cmd --sort=-pcpu | head -n 20
ps -T -p "$PID" -o pid,tid,psr,stat,pcpu,comm
```

用于确认推理程序 PID、线程数量、运行在哪个 CPU 核以及线程状态。项目中可以用它观察 Gate/Up worker、词表头 worker 和主线程。

### `top` 和 `htop`

```bash
top -H -p "$PID"
htop
```

`top -H` 展开线程后能看到各线程 CPU 占用。板端没有 `htop` 时使用 `top`。

### `pidstat`

```bash
pidstat -p "$PID" -t -u -w 1
pidstat -p "$PID" -t -r -d 1
```

用于观察线程 CPU、上下文切换、缺页和 I/O。

- CPU 低且上下文切换高，常见于等待 NPU 或频繁唤醒。
- CPU 高且缺页增加，可能是词表精排或激活处理占用 CPU。
- 某线程长期运行在单核，说明绑核或调度策略正在生效。

### `taskset`

```bash
taskset -cp 4-7 "$PID"
taskset -c 4-7 ./llm_bench --mode npu-all ...
```

用于固定 CPU 采样范围，减少迁核对 CPU 核当量和时延的影响。

### `chrt`

```bash
chrt -p "$PID"
chrt -f 50 ./llm_bench --mode npu-all ...
```

用于查看或实验实时调度策略。实时优先级会改变系统行为，正式性能实验要单独记录。

### `/proc/<pid>/sched`、`wchan` 和 `status`

```bash
cat /proc/$PID/sched
cat /proc/$PID/wchan
grep -E 'State|Threads|voluntary_ctxt_switches|nonvoluntary_ctxt_switches' /proc/$PID/status
```

`wchan` 可以显示线程正在等待的内核位置。结合 `strace` 可判断线程等待 futex、设备完成事件，还是正在执行用户态代码。

## 四、CPU 性能

### `/usr/bin/time -v`

```bash
/usr/bin/time -v ./llm_bench --mode npu-all \
  --prompt-file prompts/zh.txt --max-new-tokens 24 2> results/time-v.log
```

重点字段包括墙钟时间、峰值 RSS、用户态时间、内核态时间、主缺页、次缺页和上下文切换。在项目中用于快速记录一次完整推理的系统开销。

### `perf stat`

```bash
perf stat -e cycles,instructions,cache-references,cache-misses,\
context-switches,cpu-migrations,page-faults,minor-faults,major-faults \
  ./llm_bench --mode npu-all --max-new-tokens 24
```

附加到运行中的程序：

```bash
perf stat -p "$PID" -e cycles,instructions,cache-misses,context-switches \
  -- sleep 10
```

用于分析 CPU 侧 RMSNorm、Softmax、SiLU、KV 写入和词表精排。板端缺少 `perf` 时，使用 `/proc`、`getrusage` 和应用内部 Stats。

### `perf record` 和 `perf report`

```bash
perf record -g -F 99 -o results/perf.data -- \
  ./llm_bench --mode npu-all --max-new-tokens 24
perf report -i results/perf.data
```

用于定位 CPU 热点是否集中在 `rmsnorm`、`softmax`、`memcpy`、Tokenizer 或 top-K 精排。NPU 内核耗时仍需结合 RKNN 统计和 debugfs。

## 五、内存和缺页

### `/proc/<pid>/status`

```bash
grep -E 'VmPeak|VmSize|VmRSS|VmHWM|RssAnon|RssFile|VmLck|Threads' \
  /proc/$PID/status
```

项目中的含义如下。

- `RssAnon` 主要观察激活、KV Cache 和匿名运行时缓冲。
- `RssFile` 主要观察词表、Pack 和动态库映射。
- `VmLck` 观察 `mlock` 锁定的词表页。
- `VmHWM` 记录进程峰值驻留集。

### `smaps_rollup`

```bash
cat /proc/$PID/smaps_rollup
```

重点查看 `Rss`、`Pss`、`Private_Clean`、`Private_Dirty` 和 `Locked`，用于区分 Pack、BF16 词表、匿名 KV 和设备映射。

### `pmap` 和 `maps`

```bash
pmap -x "$PID" | grep -E 'pack|safetensors|librknn|llm_bench'
grep -E 'pack|safetensors|librknn|llm_bench' /proc/$PID/maps
```

用于确认模型、Pack 和动态库是否成功 mmap。板端没有 `pmap` 时直接读取 `/proc/$PID/maps`。

### `/proc/<pid>/io` 和 `getrusage`

```bash
cat /proc/$PID/io
```

程序内部使用 `getrusage(RUSAGE_SELF, ...)` 记录 `ru_majflt`、`ru_minflt`、用户态时间和内核态时间。词表精排实验把缺页数量和精排耗时一起分析。

## 六、系统调用和驱动

### `strace`

```bash
strace -f -ttT -yy \
  -e trace=ioctl,futex,poll,read,write,mmap,munmap,openat,close \
  -o results/strace.log \
  ./llm_bench --mode npu-all --max-new-tokens 8
```

参数作用如下。

- `-f` 跟踪线程和子进程
- `-ttT` 显示时间戳和每次调用耗时
- `-yy` 显示文件描述符对应的设备或文件
- `-e trace=...` 限制系统调用集合
- `-o` 保存日志

在本项目中重点观察：

- `ioctl` 代表驱动提交或查询设备任务
- `futex` 代表线程等待和唤醒
- `mmap` 代表模型、Pack 或设备映射
- `read` 代表文件读取
- `poll` 可能对应设备完成等待

当前项目的历史诊断中，`strace` 版本 Decode 明显慢于普通版本，因此它用于判断调用链和等待位置，正式性能使用无追踪版本。

### `dmesg`

```bash
dmesg | tail -n 100
dmesg | grep -i -E 'rknpu|rknn|iommu|dma|fault|oom'
```

用于排查 NPU 驱动初始化、IOMMU 映射、DMA 错误、设备复位和 OOM。Buildroot 系统通常以 `dmesg` 作为主要内核日志入口。

### `/proc/<pid>/fd` 和 `limits`

```bash
ls -l /proc/$PID/fd
cat /proc/$PID/limits | grep -E 'open files|locked memory'
```

用于观察 NPU context 的设备句柄，以及 `RLIMIT_NOFILE` 和锁页限制。

## 七、NPU 负载和频率

### RKNPU debugfs

```bash
mount -t debugfs none /sys/kernel/debug 2>/dev/null || true
find /sys/kernel/debug/rknpu -maxdepth 2 -type f -print
cat /sys/kernel/debug/rknpu/load
```

具体文件名随驱动版本变化，先用 `find` 确认路径。

项目中，NPU load 用于观察 Core 0 和 Core 1 的驱动忙碌比例。它是采样窗口统计，应用层单个 `rknn_matmul_run` 的精确耗时仍要看程序 Stats。

### devfreq

```bash
find /sys/class/devfreq -type f \( -name cur_freq -o -name governor -o -name available_frequencies \) \
  -print -exec sh -c 'echo --- $1; cat "$1"' _ {} \;
```

用于判断 NPU 是否因温度或 governor 降频。比较调度策略时，频率、温度和 NPU load 要一起记录。

### 温度

```bash
for f in /sys/class/thermal/thermal_zone*/temp; do
  printf '%s ' "$f"
  cat "$f"
done
```

温度通常以千分之一摄氏度表示。长上下文实验中，温度变化会影响频率和 TPOT。

## 八、磁盘和文件

### `iostat` 和 `vmstat`

```bash
iostat -xm 1
vmstat 1
```

`iostat` 重点查看 `rkB/s`、`wkB/s`、`await` 和 `%util`。在项目中用于判断词表预读、Pack 映射和冷启动是否受到存储影响。

`vmstat` 重点查看 `r`、`b`、`si`、`so`、`bi`、`bo` 和 `wa`。`wa` 较高时，CPU 有较多时间等待 I/O。

### `file`、`readelf` 和 `ldd`

```bash
file build/out/bin/llm_bench
readelf -h build/out/bin/llm_bench
readelf -d build/out/bin/llm_bench
ldd build/out/bin/llm_bench
```

在项目中用于确认 AArch64 ELF、动态库依赖和 RKNN 符号。板端动态链接器功能受 Buildroot 配置影响，也可以直接检查：

```bash
ls -l /usr/lib/librknnrt.so
```

### `sha256sum`

```bash
sha256sum models/model.safetensors models/qwen.w60.pack
```

在 Windows、VM 和开发板之间传输后都执行一次，确认模型、Pack 和二进制来自同一版本。

## 九、崩溃和源码定位

### `gdbserver` 和 AArch64 GDB

板端启动：

```bash
gdbserver :1234 /userdata/ai-infra/bin/llm_bench \
  --mode npu-all --max-new-tokens 8
```

VM 或 Windows 侧连接：

```bash
aarch64-linux-gnu-gdb build/out/bin/llm_bench
(gdb) target remote 192.168.31.153:1234
(gdb) bt
(gdb) info threads
(gdb) thread apply all bt
```

常用命令：

```text
break function_name
continue
next
step
bt
info locals
info threads
thread apply all bt
p variable
x/16gx address
```

适合定位 Pack 段名错误、KV 越界、NPU context 生命周期错误和线程异常。

### `addr2line`

```bash
addr2line -Cfipe build/out/bin/llm_bench 0x地址
```

编译时保留 `-g)，并使用与板端一致的二进制，才能得到可靠的文件名和行号。

### `nm` 和 `objdump`

```bash
nm -C build/out/bin/llm_bench | grep -E 'NpuBackend|QwenCPU|gemm'
objdump -dC build/out/bin/llm_bench | less
```

用于确认 C++ 符号、调用关系、编译器优化和 AArch64 指令。NEON 指令可以从反汇编和 `perf` 计数器两方面观察。

## 十、网络和远程调试

### `ip`、`ping` 和 `ss`

```bash
ip -br addr
ip route
ping -c 3 192.168.31.153
ss -lntp
ss -tnp | grep 1234
```

用于检查网络、SSH、临时服务和 `gdbserver` 端口。

### `scp`

```bash
scp build/out/bin/llm_bench rk3576:/userdata/ai-infra/bin/
scp models/qwen.w60.pack rk3576:/userdata/ai-infra/models/
```

传输完成后在两端执行 `sha256sum)。项目统一由 Windows 发起同步，VM 负责编译和转换，开发板负责执行和采样。

## 十一、日志和命令记录

### `tee`、`script` 和 `watch`

```bash
./llm_bench --mode npu-all --max-new-tokens 8 2>&1 | \
  tee results/run-$(date +%Y%m%d-%H%M%S).log

script -q -c './llm_bench --mode npu-all --max-new-tokens 8' \
  results/session-$(date +%Y%m%d-%H%M%S).log

watch -n 0.5 'grep -E "VmRSS|VmHWM|Threads" /proc/'"$PID"'/status'
watch -n 0.5 'cat /sys/kernel/debug/rknpu/load'
```

`tee` 适合同时显示和保存输出，`script` 适合保存完整终端会话，`watch` 适合周期采样 RSS、线程数和 NPU load。最终命令追加到 `docs/commands.md` 或对应实验命令文档。

## 十二、项目中的完整诊断流程

### 首 Token 变慢

先记录版本和环境：

```bash
git rev-parse HEAD
uname -a
free -h
```

运行普通版本：

```bash
/usr/bin/time -v ./llm_bench --mode npu-all --max-new-tokens 8 \
  2> results/ttft-time.log
```

再观察系统调用：

```bash
strace -f -ttT -e trace=ioctl,futex,mmap,read \
  -o results/ttft-strace.log \
  ./llm_bench --mode npu-all --max-new-tokens 2
```

判断顺序如下：

1. 初始化时间高，查看 context 建立、B 上传和词表预读。
2. Prefill 高，查看矩阵 M、Attention 和 CPU Softmax。
3. Decode 高，查看 A 同步、NPU 等待、词表 Tile 和 KV 读取。
4. RSS 高，查看词表、Pack、NPU context 和 KV Cache。
5. `strace` 中 futex 或 ioctl 时间高，进一步检查 CPU/NPU 重叠和驱动等待。

### 长上下文变慢

```bash
vmstat 1
iostat -xm 1
perf stat -e cycles,instructions,cache-misses,major-faults,minor-faults \
  ./llm_bench --mode npu-all --prompt-file prompts/long.txt --max-new-tokens 8
```

同时记录 NPU load、KV Cache bytes 和 Attention 阶段耗时。历史 K/V 读取量随上下文长度增长，原生 KV 可以减少重复打包，仍然需要访问历史数据。

### NPU 利用率低

```bash
pidstat -p "$PID" -t -u -w 1
cat /sys/kernel/debug/rknpu/load
find /sys/class/devfreq -name cur_freq -exec sh -c 'echo $1; cat $1' _ {} \;
```

再对照应用 Stats：

```text
npu_a_ms
npu_run_ms
npu_c_ms
cpu_norm_ms
cpu_attn_ms
cpu_res_ms
head_scan_ms
```

如果 `npu_run_ms` 很短而 CPU 同步时间长，方向是减少提交次数、复用 A/B buffer 和重叠 CPU 准备。如果 `npu_run_ms` 较长而 load 低，需要检查矩阵形状、Core mask、频率和驱动采样窗口。

## 十三、命令与项目源码的对应关系

| 观察问题 | 首选命令 | 项目对应位置 |
|---|---|---|
| 模型和 Pack 是否来自同一版本 | `sha256sum`、`git rev-parse` | HF 权重、QWPK Pack、板端二进制 |
| 交叉编译架构是否正确 | `file`、`readelf -h` | VM 生成的 AArch64 `llm_bench` |
| 进程是否等待 NPU | `ps -T`、`wchan`、`strace` | `rknn_matmul_run` 和 futex 等待 |
| 权重是否重复上传 | 应用 Stats、`strace`、`/proc/$PID/io` | `backend.hpp` 的 `weight_uploaded` |
| 激活同步是否占比高 | 应用 Stats、`perf stat` | `rknn_mem_sync(A, TO_DEVICE)` |
| C 结果读回是否占比高 | 应用 Stats、`strace` | `rknn_mem_sync(C, FROM_DEVICE)` |
| NPU 两核是否工作 | debugfs load、devfreq、时间线 | Gate/Up、词表 Tile、Attention Head |
| KV 是否重复搬运 | KV metrics、RSS、perf | `kv_attention.hpp` 和 `attention.hpp` |
| 词表精排是否缺页 | `getrusage`、`perf stat`、`smaps_rollup` | BF16 tied embedding 精排 |
| CPU 是否被线程调度拖慢 | `pidstat -w`、`/proc/$PID/sched` | OpenMP、Gate/Up worker、head worker |

## 十四、常见误区

### 把 `top` 的 CPU 百分比当成 NPU 利用率

`top` 只显示 CPU 任务。NPU load 需要读取 RKNPU debugfs 或驱动统计接口。

### 把 `strace` 时间当成正式性能

`strace` 会增加系统调用开销并改变线程与驱动时序。它适合定位等待点，正式性能使用无追踪版本。

### 只看平均值

端侧推理应同时记录中位数、P90、P99、首 Token、后续 Token、峰值 RSS、页错误和频率。平均值容易掩盖冷启动和偶发缺页。

### 只看 NPU load

NPU load 高并不自动代表端到端高效。还要检查 A/C 同步、CPU 后处理、DDR 带宽、频率和请求尾延迟。
