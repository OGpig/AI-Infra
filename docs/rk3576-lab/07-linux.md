# 用 Linux 还原一次推理的时间线

假设同学给你发了一张 top 截图，说 CPU 只有 78%，NPU 一度两个核都为零，建议把线程数开满。先把截图换成一条有起点、终点和计数单位的请求。这一章用同一块板上五个新进程的原始记录，区分“做了多少事”“经过多久”和“这时谁在等”。没有板也可以复算。

## 只有一个可执行文件，怎样在板上留下可复核的记录？

### 先检查起跑条件

这次测量从已有的两个 C++ 程序开始。`infer` 读 HF 权重和混合 INT8 pack，`rk` 调用 RKLLM W8A8。两者都认识 `INT8_EVAL`，都会把每个输出 ID 的到达时刻写入日志。换成不含打点的官方示例，即便能生成同一句话，也无法切出相同区间。先看[自研打点](../../src/cpp/main.cpp#L75)、[RKLLM 包装器](../../tools/int8_eval/rk.cpp#L18)和[当时的版本清单](../../results/resident-vs-rk8/hashes.txt)。

三端分工沿用[环境说明](../environment.md)。Windows 在仓库根目录操作。Linux VM 负责构建，只有二进制缺失或改动 C++ 才需要按[自研构建记录](../resident-kv-commands.md)与[对照程序记录](../resident-vs-rk8-commands.md)重新编译部署。以下命令复用已部署的文件。板上 Python 只要标准库，采样本身不依赖 HF、PyTorch 或 RKNN 转换包。

```powershell
# Windows PowerShell，rk3576 是已经配置好的 SSH 主机别名
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && sha256sum infer rk ../int8-mixed/cases.json'
ssh rk3576 'mkdir -p /userdata/ai-infra/research/fieldbook'
scp tools/fieldbook/capture.py tools/fieldbook/analyze.py rk3576:/userdata/ai-infra/research/fieldbook/
ssh rk3576
```

本次核验前三个哈希前缀为 `ea5bd431`、`2bb8738e`、`48d55d4c`。还要确认 `../int8-mixed/w60.pack` 与 `../../models/` 下 HF 目录及 RKLLM 模型存在。完整校验大文件本身会预读数据。如研究冷启动，把哈希校验放在准备阶段，另行恢复约定的初始条件。检查设备时我还会先跑一遍下面的只读查询。

```bash
# RK3576，登录后执行
cd /userdata/ai-infra/research/fieldbook
uname -r
free -m
cat /sys/devices/system/cpu/online
cat /sys/devices/system/cpu/cpufreq/policy*/related_cpus
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
cat /sys/kernel/debug/rknpu/version
python3 -c "import os; print(os.sysconf('SC_CLK_TCK'), os.sysconf('SC_PAGESIZE'))"
```

本板内核 6.1.115-rt16，CPU 0–7 在线，分成 0–3、4–7 两组，CPU 调频策略均为 performance。可见内存约 1954 MiB，无交换空间。驱动 0.9.8。末行给出每秒 100 个用户态计数单位和 4096 字节页大小。换内核请重新查询，尤其别把用户态时钟单位和内核调度频率混用。

### 先跑一次，再挑一个对照

[采集器](../../tools/fieldbook/capture.py)从 cases 的 long 取 103 个 ID，断言长度后传给两个程序，要求输出 24 个 ID。自研运行在 4–7 核，使用 `--attention npu-resident`、`--decode-m1`、`--split-cores` 等已有配置。RKLLM 使用自身调度，环境含 `EVAL_RK_CONTEXT=512`。这是两个部署方案的整体比较。每份 JSON 的 command 与 overrides 才是这次实际用的参数。

```bash
# RK3576，以下输出名必须未被占用，重复实验时改名
python3 capture.py new1.json
python3 capture.py new2.json
python3 capture.py newplain.json --mode plain
python3 capture.py newtrace.json --mode trace
python3 capture.py newrk.json --engine rk8
python3 analyze.py new1.json new2.json newplain.json newtrace.json newrk.json
```

默认每次扫描结束后睡眠约 50 ms。plain 保留进程内时标，省掉轮询。trace 另存系统调用汇总，要求有 strace。后两种模式的采样列为空，空格表示未观测。独立进程逐个运行，保存 stdout、stderr 中选定的标记和摘要，临时原始日志不随 JSON 保存。遇到失败先看退出码和终端末尾，检查内存、输入长度、动态库和标记格式。不要把不完整的输出塞入均值。

### 只有 Windows，也能完成第一遍实验

可在另一窗口用 `scp 'rk3576:/userdata/ai-infra/research/fieldbook/new*' 新建的本地目录` 取回自己的文件。想检查书中数字，直接运行下面一行。

```powershell
python tools/fieldbook/analyze.py results/fieldbook/pass1.json results/fieldbook/pass2.json results/fieldbook/plain.json results/fieldbook/trace.json results/fieldbook/rk8.json
```

对照[汇总表](../../results/fieldbook/summary.csv)，应该得到 15 行数据。每个文件分成初始化、提示处理、解码三行。先确认 `rc=0`、标记有 main、ready、24 个 token、时标递增、CPU 累计时间不回退，再比较阶段。换成长输出前还要同步改采集和分析脚本中的 24、26、23 及模型上下文限制。本章脚本有意固定了题目，防止不同长度被误混在一起。

## 为什么秒表走了 844 毫秒，CPU 却干了 1199 毫秒的活？

### 用两把尺分别量等待和工作量

想象两个工人各工作了 600 ms。若他们同时开工，钟表只过 600 ms，工资却要按 1200 ms 结算。若他们排队使用同一把工具，钟表会走近 1200 ms。推理也一样。用单调时钟测用户等多久，用进程的用户态加内核态 CPU 时间测所有线程占用了多少处理器时间。线程睡在驱动里时，前一个数继续增加，后一个几乎不动。

[第一轮原始记录](../../results/fieldbook/pass1.json)的 marks 每行依次为事件名、单调纳秒数、进程累计 CPU 毫秒数、进程历史最高常驻集 KiB。launch 在父进程里读，缺少子进程 CPU 起始值。我会保留这个空值。

|事件|单调时标 ns|累计 CPU ms|发生的事|
|---|---:|---:|---|
|launch|111769067693424|—|父进程即将创建子进程|
|main|111769090254301|10.098|程序已经进入入口|
|ready|111776751997688|3428.502|初始化与预热结束|
|token_16|111777595688639|4627.615|第一个 ID 可用|
|token_13|111777670965062|4686.369|第一个解码间隔结束|
|token_23031|111779111364318|5808.476|第 24 个 ID 可用|

```text
就绪首 ID = (111777595688639 − 111776751997688) / 10⁶ = 843.691 ms
累计工作量 = 4627.615 − 3428.502 = 1199.113 CPU ms
平均核当量 = 1199.113 / 843.691 = 1.4213
首个解码间隔 = (111777670965062 − 111777595688639) / 10⁶ = 75.276 ms
平均解码间隔 = (111779111364318 − 111777595688639) / 10⁶ / 23 = 65.899 ms
解码核当量 = (5808.476 − 4627.615) / 1515.676 = 0.7791
```

1.4213 表明这个窗口里发生了 CPU 并行，但不能看出两个线程是否始终重叠，更不能凭这个数断言 CPU 与 NPU 重叠了多少。按一个逻辑核为 100% 的显示习惯相当于 142.13%。若主动用四个允许核做分母是 35.53%，用八个在线核是 17.77%。分母变了，实际工作量没变。大小核性能也不同，核当量只描述占用的时间。

### 在 C++ 里放一个测点需要付出什么

以下是便于移植的 Linux 示例，放在目标程序内的两个边界调用。工程用 `std::chrono::steady_clock` 和相同的 rusage 字段。该板上的 libstdc++ 与 Python 的 `time.monotonic_ns()` 使用相容的单调时钟。跨机器、换标准库或换成 `CLOCK_MONOTONIC_RAW` 前要重新校准，不能仅凭“都是纳秒”就相减。

```cpp
#include <ctime>
#include <sys/resource.h>
#include <system_error>
#include <cerrno>

struct Mark { long long ns, cpu_us, peak_kib; };
Mark sample_mark() {
    timespec t{};
    rusage r{};
    if (clock_gettime(CLOCK_MONOTONIC, &t) || getrusage(RUSAGE_SELF, &r))
        throw std::system_error(errno, std::generic_category());
    auto us = [](timeval v) { return v.tv_sec * 1000000LL + v.tv_usec; };
    return {t.tv_sec * 1000000000LL + t.tv_nsec,
            us(r.ru_utime) + us(r.ru_stime), r.ru_maxrss};
}
```

`clock_gettime` 可能通过 vDSO 在用户态完成。在 strace 中搜不到它，仍可有完整时标。`getrusage(RUSAGE_SELF)` 覆盖当前进程所有线程，`RUSAGE_THREAD` 能测调用线程。采集器在子进程退出并被回收后读取 `RUSAGE_CHILDREN`，覆盖已回收子进程的累计统计。若一个长期运行的父进程连续启动多个任务，就要做差或改用每次回收的资源记录。峰值的差不能当阶段内存用量。当前脚本每次只发起一条命令，trace 模式还多了一层跟踪器。

### 动手换一个观看尺度

先看全程，把 pass1 换到 pass2，留意 ready 左侧缩短了多少。再切到解码，把游标移向末端。事件标记来自程序，折线来自外部轮询。即使两个点在屏幕上重合，也不能据此断言某次 NPU 提交正好处理这个词。解码间隔只约 66 ms，采样也要五十多毫秒，想观察更细的因果关系应在算子入口和完成点打标。

参考 [clock_gettime(2)](https://man7.org/linux/man-pages/man2/clock_gettime.2.html) 与 [getrusage(2)](https://man7.org/linux/man-pages/man2/getrusage.2.html)。试着用最后两个累积 CPU 值计算第 2 至 24 个 ID 的核当量，记住这一段只有 22 个间隔。

## 四个核都允许用，怎样知道哪条线程真的干了活，谁在等？

### 先找对进程，再找对线程

`python3 capture.py ... &` 后的 `$!` 是采集器。对它执行 top 通常只能看到周期性醒来的 Python。默认模式里 taskset 设置亲和性后通过 exec 运行 infer，PID 保留。跟踪模式的直接子进程却是 strace。下面用普通采样模式，在同一个板端 Bash 会话里一次执行。新开一轮做诊断，以免额外命令干扰基准。

```bash
cd /userdata/ai-infra/research/fieldbook
python3 capture.py inspect1.json > inspect1.log 2>&1 &
probe=$!
pid=
for i in {1..100}; do
    pid=$(pgrep -P "$probe" -x infer | head -n 1)
    [ -n "$pid" ] && break
    sleep 0.02
done
if [ -n "$pid" ]; then
    ps -L -p "$pid" -o pid,tid,psr,stat,comm
    taskset -pc "$pid"
    for path in /proc/"$pid"/task/*; do
        echo "$path"
        grep -E 'Cpus_allowed_list|ctxt_switches' "$path/status"
        cat "$path/schedstat"
        cat "$path/wchan"; echo
    done
    grep -E 'VmRSS|VmHWM|VmLck|Rss' /proc/"$pid"/status
    head -n 12 /proc/"$pid"/smaps_rollup
fi
wait "$probe"
```

短命线程可能在列出 TID 和读取文件之间退出。查看失败时要先确认进程是否还活着，少了一条线程记录不能当成零。`taskset -pc` 没给新列表时只做查询，默认检查指定任务。主线程亲和性不能替代所有线程。`psr` / processor 指最近运行的 CPU，`Cpus_allowed_list` 是允许范围。采集器只存了进程入口的 allowed，想确认每个工作线程要看上面那组逐 TID 的 status。

### 不依赖 top 的刷新周期

`/proc/PID/stat` 是进程级计数。文件开头的第二字段 comm 有括号，里面可能有空格甚至右括号。先按最后一个右括号切开，再 split。余下的第 0 项对应原字段 3，按原字段号减 3 就能定位。

|原字段|切开后下标|怎样用|
|---|---:|---|
|3 state|0|R 可运行或正在运行，S 可中断睡眠，D 不可中断睡眠|
|10 minflt / 12 majflt|7 / 9|两次读数相减得到该区间小缺页与大缺页次数|
|14 utime / 15 stime|11 / 12|相加后作差，再除以每秒计数单位|
|39 processor|36|最后运行在哪个 CPU，不能据此恢复完整迁移记录|

第一次解码首尾采样的 ticks 从 462 到 580，相隔 1510.469 ms。`(580−462)/100/1.510469 = 0.7812` 核，和进程内得到的 0.7791 核接近。两者窗口并不重合。首个点晚于首 ID 约 2.96 ms，末点开始时距末 ID 约 2.25 ms，扫描却耗时 13.63 ms，后半段已越界。`ns` 标记扫描开始，`span_ns` 给出这次扫描的耗时。严格处理时可过滤 `ns + span_ns > end` 的点，重新报告覆盖时间和差异。一次扫描里线程状态和 NPU 负载也有先后。

### 用 TID 把低占用拆开

第一轮两次快照都出现了主线程 29707 和线程 29709。前者从 341 到 391 ticks，后者从 84 到 138，合计增加 104，少于整个进程的 118。中间可能有短命的工作线程，独立读取也有偏差。不能把差的 14 ticks 直接记给某一条线程。长期驻留的线程可以从 `/proc/PID/task/TID/schedstat` 相邻读数获得运行纳秒、等待 CPU 调度纳秒和运行次数的变化。部分内核关闭调度统计，先确认第二列是否有效。

- 线程为 R，等待调度时间也持续增加，优先检查同核竞争、绑核和工作线程数。单次 R 仍不足以说明它正在执行指令。
- 线程为 S，`wchan` 常出现 `futex_wait_queue`，先检查条件变量、线程池队列和其他线程是否还有工作。工作线程在空队列休眠本来就合理。
- `rknpu_submit_ioctl` 指向驱动提交路径，`folio_wait_bit_common` 指向内存页事件。前者需要与任务提交和完成对应，后者要再查缺页和块设备。`0` 或空串可能源于权限、正在运行或读取时状态已变。

复核字段可读 [proc_pid_stat(5)](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html) 和 [Linux 调度统计](https://docs.kernel.org/scheduler/sched-stats.html)。先挑某个长间隔，再看那个窗口内各 TID 的增量，比整段运行截一张图更容易找到下一处测点。

## NPU 两个核都显示 0%，怎么知道它有没有在处理提示？

### 先查读数从哪来

板上本次读的是驱动 debugfs 与 devfreq。路径随设备树和驱动版本变化，权限不足或没有挂载时应记为缺失。驱动给出的百分数描述设备统计窗口，进程内计时描述一次调用的经历，两者没有天然的一一对应关系。

```bash
# RK3576，只读。另开终端在推理时重复观察
ls /sys/class/devfreq
cat /sys/kernel/debug/rknpu/version
cat /sys/kernel/debug/rknpu/load
cat /sys/kernel/debug/rknpu/freq
cat /sys/class/devfreq/27700000.npu/cur_freq
cat /sys/class/devfreq/27700000.npu/governor
cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq
```

这次三个采样文件中 NPU 频率读数都为 700000000 **Hz**，板上策略是 rknpu_ondemand。CPU4 一次读数为 1608000 **kHz**。两者单位不同。时钟有频率并不说明每个周期都有有效乘加。两次读数相同也不能排除采样之间发生过调频。记录路径、单位和频率分布后，才谈跨轮次比较。

### 拿一条有矛盾的记录练习

pass1 的 ready 到首 ID 有 15 个采样点，两个百分数始终为零。如果把这个结果解释成“全部由 CPU 算”，下面几条信息就需要解释。

1. 命令选择了 npu-resident，日志报告 `ATTN_NPU qk=1200 pv=1200`。在 24 层、2 组、每组一个历史块的条件下，23 次解码每类最多解释 `23 × 24 × 2 = 1104` 次。剩余各 96 次正好是两个提示块。这个推导依赖第四、五章的实际循环与统计范围。
2. `NATIVE_KV pre_rows=4944` 说明给 103 个位置逐层逐组准备了输入。单有打包计数还不足以说明提交成功，要连同成功返回、调用计数和输出检查。
3. 在该段线程采样还见到一次 `rknpu_submit_ioctl`。这只是一条旁证。下一次 pass2 有 16 个点，两个核的算术均值变成 1.875% 和 0.875%，首 ID 依旧约 0.85 秒。

设备统计可能平滑、滞后、重复读到同一窗口，几十毫秒的轮询也会漏掉很短的工作。这里没有校准驱动窗口的确切宽度，不能据此恢复指令级忙闲。若想验证滞后，可先录空闲基线，连续重复同形状 MatMul 数秒，再留空闲尾段，比较提交边界和负载上升、回落时间。改采样间隔，保持总工作量不变，观察读数是否稳定。单独做这项实验，避免把额外循环混进真实 TTFT。

### 两个核的读数应该怎么写

|一轮解码窗口|CPU 核当量|NPU 0 平均|NPU 1 平均|间隔 ms|
|---|---:|---:|---:|---:|
|自研 pass1|0.779|27.24%|15.03%|65.90|
|自研 pass2|0.789|26.37%|14.93%|63.44|
|RKLLM rk8|2.092|32.60%|0.00%|71.01|

[复算程序](../../tools/fieldbook/analyze.py)按每段内有效采样点算术平均。若扫描间隔变化大，还应按相邻时间加权另报结果。不能把 27.24 和 15.03 相加后称为整颗芯片的利用率，更不能从 RKLLM 本轮第二列为零推断闭源实现永远只用单核。两组 prompt ID 一致，输出会分叉，最后的 ID 已经不同。每组只有很少几次诊断样本，性能结论回到第十章。

### 如果目标是提高重叠率

对同一层记录 CPU 准备开始和结束、提交入口、返回、结果可读、下一算子第一次使用。先检查数据依赖，只有独立的缓冲区才允许提前写。若能取得设备真正的开始和完成时间，合并各自有重叠的区间，再算 `长度(CPU准备 ∩ 设备忙) / 长度(设备忙)`。只有主机提交到返回的包围区间时，结果只能叫“与主机调用重叠的准备时间”，其中还可能包含排队和同步。最后看整步时间是否下降、输出是否一致、额外缓冲占了多少内存。只看到百分数更高，还缺少用户实际受益的证据。
