# RK3576 开发板面试现场命令手册

这份手册只收录当前 RK3576 板上可以直接执行、能看到结果的命令。每个实验都注明运行环境、预期观察、面试解释和注意事项。大文件统一放在 /userdata/ai-infra。命令不会清空页缓存、改频率或停止系统服务。

## 1. 先证明自己连到了正确的板子

### 环境

Windows PowerShell，当前仓库根目录。

### 命令

```powershell
ssh rk3576 "uname -m; uname -r; free -m; cat /sys/kernel/debug/rknpu/version; ls -l /usr/lib/librknnrt.so"
```

### 应看到

输出包含 aarch64，内核类似 6.1.115-rt16，内存约 1954 MiB，RKNPU driver v0.9.8，以及 librknnrt.so 文件。

### 怎么解释

这条命令同时验证 SSH 别名、CPU 架构、内核版本、可用内存、NPU 驱动和用户态 runtime。面试中可以说明，程序能否运行取决于二进制架构、驱动版本和 runtime 版本三者匹配。

### 注意事项

不要只说 SSH 通了。如果 runtime 或驱动版本变化，历史性能数据不能直接横向比较。

## 2. 观察 CPU 在线状态和调频策略

### 环境

RK3576 板端 Bash。

### 命令

```bash
cat /sys/devices/system/cpu/online
cat /sys/devices/system/cpu/cpufreq/policy*/related_cpus
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do
    printf "%s " "$f"
    cat "$f"
done
```

### 应看到

本次板测中 CPU 0 到 7 在线，分成 0 到 3 和 4 到 7 两个策略组，调频策略为 performance。频率文件单位是 kHz。

### 怎么解释

online 表示哪些 CPU 可调度，related_cpus 表示同一调频策略管理的 CPU。scaling_cur_freq 是观测时刻的频率，不能代表整个实验期间的平均频率。比较性能时应固定 governor 或至少记录它。

### 注意事项

这组命令只读。不要在面试现场直接写 scaling_governor，改频率可能影响别人正在运行的任务。

## 3. 观察进程和线程在哪个核上运行

### 环境

先启动短任务，再在另一个板端终端观察。

### 命令

```bash
cd /userdata/ai-infra/research/resident-vs-rk8
taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct \
  --steps 24 --pack ../int8-mixed/w60.pack --bits 8 \
  --mode npu-all --kbatch 64 --head-threads 4 \
  --drop-pack-pages --reuse-workers --split-cores \
  --threads 4 --decode-m1 \
  --kv-mode gqa+neon+head+paged --attention-threads 2 \
  --attention npu-resident --ids 151644,77091,198
```

另一个终端执行。

```bash
pid=$(pgrep -n -x infer)
ps -L -p "$pid" -o pid,tid,psr,stat,comm
taskset -pc "$pid"
for t in /proc/"$pid"/task/*; do
    echo "$t"
    grep -E 'Cpus_allowed_list|State|voluntary_ctxt_switches|nonvoluntary_ctxt_switches' "$t/status"
    cat "$t/wchan"
    echo
done
```

### 应看到

主进程允许 CPU 通常为 4-7。ps -L 会列出 TID、最近运行的 CPU、状态和线程名。等待驱动或条件变量的线程可能显示 futex_wait_queue，内存页等待可能显示 folio_wait_bit_common。

### 怎么解释

Cpus_allowed_list 是允许范围，psr 是最近运行在哪个核，两者含义不同。线程数量表示调度实体数量，不能直接推导出同时使用了多少个核。wchan 只是等待位置线索，需要结合时标和计数器。

### 注意事项

短命线程可能在读取过程中退出。pgrep 找不到进程时不要把它解释成程序没有线程，先确认任务已经启动。

## 4. 读取 RSS、锁页和文件映射内存

### 环境

RK3576 上存在存活的 infer 进程时执行。

### 命令

```bash
pid=$(pgrep -n -x infer)
grep -E '^(Name|State|Threads|VmSize|VmRSS|VmHWM|VmLck|RssAnon|RssFile|RssShmem):' /proc/"$pid"/status
grep -E '^(Rss|Pss|Private_|Shared_|Locked|Swap):' /proc/"$pid"/smaps_rollup
grep -E 'safetensors|w60.pack|rknpu|dma' /proc/"$pid"/maps
```

### 应看到

status 给出当前 RSS、历史峰值 VmHWM 和锁定内存 VmLck。smaps_rollup 给出 Rss、Pss、文件页、匿名页和 Locked 的汇总。maps 可看到 safetensors、w60.pack 或驱动相关映射。

### 怎么解释

RSS 是当前进程映射的常驻页总量，PSS 会按共享关系分摊，VmHWM 是历史峰值，不能当实时内存。VmLck 已计入相应常驻页，不要把 VmLck 再加到 RSS。

### 注意事项

smaps_rollup 会遍历页表，适合偶尔采样，不适合每毫秒执行。读取 status 的各字段也不是同一时刻的原子快照。

## 5. 读取缺页、CPU 时间和调度统计

### 环境

板端存活进程，使用上一步的 pid。

### 命令

```bash
cat /proc/"$pid"/stat
cat /proc/"$pid"/schedstat
python3 -c "import os; print('CLK_TCK=',os.sysconf('SC_CLK_TCK'),'PAGE=',os.sysconf('SC_PAGESIZE'))"
for t in /proc/"$pid"/task/*; do
    printf "%s " "$t"
    cat "$t/schedstat"
done
```

### 应看到

schedstat 通常包含运行纳秒、等待调度纳秒和运行次数。当前板的 CLK_TCK 是 100，页大小是 4096。

### 怎么解释

读取 stat 时要从最后一个右括号分割，因为 comm 可能包含右括号。两次采样相减才能得到阶段增量。schedstat 的运行时间和等待时间能帮助区分线程在执行还是排队。

### 注意事项

大缺页不等于固定大小的磁盘读取。一次缺页可能触发预读，设备读也可能来自其他线程或内核后台活动。

## 6. 观察 NPU 核心、频率和设备版本

### 环境

RK3576 板端，推理运行时另开终端。

### 命令

```bash
cat /sys/kernel/debug/rknpu/version
cat /sys/kernel/debug/rknpu/load
cat /sys/kernel/debug/rknpu/freq
cat /sys/class/devfreq/27700000.npu/cur_freq
cat /sys/class/devfreq/27700000.npu/governor
```

### 应看到

本次环境中驱动版本为 0.9.8，NPU 频率常见 700000000 Hz，负载输出有 Core0 和 Core1 百分数，governor 为 rknpu_ondemand。

### 怎么解释

负载是驱动统计窗口，不是某个算子的精确执行时间。短任务可能被漏采样，读到 0% 也不能断言没有使用 NPU。频率为 Hz，CPU scaling_cur_freq 通常为 kHz，不能混写单位。

### 注意事项

debugfs 没挂载或权限不足时文件可能不存在。记录没有读数和读数为零是两种不同情况。

## 7. 采集一次完整推理

### 环境

Windows PowerShell 负责传输，RK3576 负责运行。采集器不依赖 PyTorch 和 RKNN Python 包。

### 命令

```powershell
ssh rk3576 "mkdir -p /userdata/ai-infra/research/fieldbook"
scp tools/fieldbook/capture.py tools/fieldbook/analyze.py `
  rk3576:/userdata/ai-infra/research/fieldbook/
ssh rk3576 "cd /userdata/ai-infra/research/fieldbook && python3 capture.py viva1.json"
scp rk3576:/userdata/ai-infra/research/fieldbook/viva1.json results/fieldbook/
python tools/fieldbook/analyze.py results/fieldbook/viva1.json
```

### 应看到

采集器会打印实际 infer 命令、子进程 PID、ready 到首 Token 和平均 TPOT。JSON 包含 marks、samples、children、meta、NPU 负载和分区扇区计数。analyze.py 输出 init、prefill、decode 三行。

### 怎么解释

marks 来自程序内部 steady clock 和 getrusage。samples 来自外部轮询。两者时间窗口不同，外部采样只用于资源趋势，阶段耗时以程序标记为主。JSON 保留 command 和 overrides，便于复核运行口径。

### 注意事项

输出文件使用独占创建，重复运行要换新名字。不要覆盖原始记录。采集器默认依赖已有 resident-vs-rk8、int8-mixed 和 models 部署。

## 8. 比较普通运行和 strace 诊断运行

### 环境

RK3576 板端，单独运行两次，不要把跟踪运行混入正式性能均值。

### 命令

```bash
cd /userdata/ai-infra/research/fieldbook
python3 capture.py plain-viva.json --mode plain
python3 capture.py trace-viva.json --mode trace
python3 analyze.py plain-viva.json trace-viva.json
cat trace-viva.strace
```

### 应看到

strace 汇总会列出 futex、ioctl、mmap、munmap、mlock 等调用次数、耗时和 errors。历史同配置中普通 Decode 约 69.65 ms 每 Token，strace 约 131.18 ms。

### 怎么解释

strace 在系统调用入口和返回处增加跟踪成本，改变线程调度、锁竞争和设备提交节奏。它适合回答程序在哪类调用上等待，不适合回答无跟踪时性能是多少。

### 注意事项

trace 模式保存的是汇总，不包含每个 ioctl 的请求码和 errno。需要细节时单独做 -ff -ttt -T 诊断，并把它与基准归档分开。

## 9. 观察块设备读取和阶段缺页

### 环境

板端运行前后各读取一次同一分区的计数。

### 命令

```bash
findmnt -T /userdata/ai-infra
cat /sys/block/mmcblk0/mmcblk0p8/stat
python3 capture.py io-viva.json
cat /sys/block/mmcblk0/mmcblk0p8/stat
python3 - <<'PY'
from pathlib import Path
a=Path('/sys/block/mmcblk0/mmcblk0p8/stat').read_text().split()
print('read sectors=', a[2], 'read MiB=', int(a[2])/2048)
PY
```

### 应看到

分区 stat 的第三个字段是读完成的扇区数，常见扇区大小是 512 字节。capture JSON 还包含 sectors_before 和 sectors_after，以及进程级 ru_majflt。

### 怎么解释

两次扇区计数差除以 2048 得到 MiB。只选择 mmcblk0p8，避免同时统计整盘和分区造成重复。分区读量是系统级计数，不能单独归因到某个进程，应与阶段内大缺页、warmup 和 upload 时间一起判断。

### 注意事项

不要用大缺页次数乘 4096 就断言读取了固定大小磁盘数据。预读、页缓存和后台 I/O 会破坏这种一一对应关系。

## 10. 观察网络接口和部署空间

### 环境

Windows PowerShell 或板端都可执行，不修改网络配置。

### 命令

```powershell
ssh -G rk3576 | Select-String 'hostname|user|port'
ssh rk3576 "cat /proc/net/dev"
ssh rk3576 "cat /proc/net/route"
ssh rk3576 "df -h /userdata"
```

### 应看到

ssh -G 会展开实际使用的主机名、用户和端口。/proc/net/dev 列出网卡收发字节和包计数，/proc/net/route 显示路由，df 显示 /userdata 剩余空间。

### 怎么解释

SSH 能连接只说明当前链路可用，不能说明模型推理没有网络影响。端侧推理应尽量把权重和输入准备放在板上，避免大文件传输时间混入 TTFT。/userdata 剩余空间决定能否保存模型、日志和原始结果。

### 注意事项

/proc/net/dev 是累计计数，要做两次采样差分。不要在面试现场修改路由或重启网络服务。

## 11. 检查源码、二进制、模型和 Pack 是否对应

### 环境

Windows PowerShell，从仓库根目录执行。

### 命令

```powershell
git rev-parse HEAD
ssh rk3576 "cd /userdata/ai-infra/research/resident-vs-rk8 && sha256sum infer rk ../int8-mixed/cases.json ../int8-mixed/w60.pack"
ssh rk3576 "ls -lh /userdata/ai-infra/models /userdata/ai-infra/research/resident-vs-rk8"
```

### 应看到

本地显示当前 Git 提交。板端输出每个文件的 SHA256 和大小。模型、二进制或 Pack 发生变化后，哈希会变化。

### 怎么解释

性能数据必须绑定源码提交、二进制、模型、Pack 和驱动版本。只记录“运行了 infer”无法复现实验。大文件哈希校验会预读数据，研究冷启动时要把校验放在准备阶段。

### 注意事项

不要在性能计时窗口内执行 SHA256。它会主动读取大量文件，污染页缓存和 I/O 计数。

## 12. 面试中怎样从观察结果得出结论

### 环境

不需要新工具，使用前面命令输出。

### 命令

```text
墙钟变长，CPU 时间不变，线程 wchan 是 futex_wait_queue
→ 先查条件变量、设备完成等待和队列依赖

初始化变长，大缺页和分区读一起上涨
→ 重点查 mmap、warmup、mlock 和文件页状态

Decode 变慢，分区读为零，KV 历史长度增加
→ 转查 KV 访问、Attention 算术量、DDR 带宽和缓存事件

NPU load 为零，但应用日志有 ATTN_NPU 计数
→ 负载采样可能漏掉短任务，不能直接判定 CPU 执行

strace 后延迟翻倍
→ 先排除跟踪干扰，再谈 futex 或 ioctl 是否是主瓶颈
```

### 应看到

这一步不追求某个固定数字，而是把多个独立观察组合成可证伪的假设。

### 怎么解释

面试时先说现象，再说证据，再说还没有排除的因素，最后给出下一条最小实验。不要仅凭 top 一张截图宣称 CPU 或 NPU 没跑满。

### 注意事项

这些命令用于诊断和复现。若要形成正式性能结论，至少固定模型哈希、输入 ID、输出长度、频率策略、运行顺序和重复次数。
