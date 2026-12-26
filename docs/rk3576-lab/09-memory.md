# 怎样证明长上下文受访存限制

假设回答速度从每步 58 ms 降到每步 187 ms。先计时定位变慢的阶段，再设计只改变读地址的对照，接着查处理器缓存事件，最后通过外部争用和频率变化交叉验证。本章的完整模型使用 NPU 线性层和 CPU 双线程 FP32 注意力，另有一个只运行注意力的 CPU 实验。判断新版 NPU 原生 KV 常驻路径时，需要重新划分计时区间。

## 历史增长到 4096，注意力过半，能说带宽已经用满了吗？

### 先估算一个 Token 需要找回多少数据

我们让模型在前面已有 4096 个 Token 的情况下继续写一个字。假设这个字正好对应一个 ID。这个 ID 经 Embedding 变成 896 个数。在某一层投影后，有 14 个查询头，每个长 64，还有两个 K 头和两个 V 头。前 7 个查询头共用第 0 组 K、V，后 7 个共用第 1 组。每个查询要和可见位置逐一做点积，算出权重后再按权重求 V 的和。

一个历史位置给这一层留下 `2 组 × 2 种向量 × 64 元素 × 4 B = 1024 B`。沿着 24 层走一遍，唯一的 K、V 数据共 24576 B。4096 个位置有 96 MiB，8192 有 192 MiB。这里假定每个位置每组只需读取一次，且只数 K、V 本身。还有页表、注意力分数、临时输出、栈上的局部变量、权重和缓存行对齐开销。把 192 MiB 当作进程总内存，容量预算会明显偏低。

时间上也有两件事一起增长。每增加一个历史位置，一层要多做 `14 × 64` 次 QK 乘加和等量的加权 V 乘加。24 层共增加 43008 次乘加，尚未计入指数、归约与归一化。假如每次乘加都花固定时间，输入长度翻倍同样可以让注意力耗时接近翻倍。**时间随长度线性增长，单靠这一点分不出等待数据与执行指令。**

### 完整模型的计时从哪儿开始？

[长上下文入口](../../tools/int8_eval/long_model.cpp#L69)取一条 103 ID 提示，保留前 24 个，循环重复其后 64 个，构造长度可控的前缀。程序每次推进 64 行，经过指定检查点就保存前缀状态。先用最后一行选出第一个 ID，提前给续写分配好 KV 页，再计时生成接下来的五个 ID。下一轮沿用同一前缀，重写尾部。这样 8192 位置的结果不必混入重新读取全部提示的开销。

|历史位置 T|前缀 KV MiB|每步 ms|CPU 注意力 ms|注意力占比|逻辑读取 GB/s|
|---:|---:|---:|---:|---:|---:|
|128|3|58.45|3.33|5.7%|0.97|
|512|12|64.69|9.03|14.0%|1.40|
|2048|48|89.01|32.36|36.4%|1.56|
|4096|96|118.99|62.72|52.7%|1.61|
|8192|192|186.57|127.89|68.5%|1.57|

表取[空闲背景三轮中位数](../../results/long-context/model.csv)。注意力包括点积、Softmax、加权求和与同步。128 到 8192 的整步增加 128.12 ms，注意力增加 124.56 ms，解释约 97% 的增量。4096 是第一个注意力超过一半的采样点，交点还可能在 2048 与 4096 之间。若只将 8K 的注意力加速一倍，其他时间不变，整步约 `186.57 - 127.89 / 2 = 122.63 ms`，预期整体加速约 1.52 倍。这才是值得继续下钻的依据。

### 1.57 GB/s 究竟怎么算出来的？

第一步解码先把新位置写入，因此依次访问 T+1 到 T+5 个位置，平均 T+3。按十进制 GB 计，`8195 × 24576 / (127.89 × 10⁶) ≈ 1.575`。若 CPU 用相同时间处理每个位置，这个商自然趋于常数。多少数据由缓存满足、实际读了几遍、NPU 同期发起多少 DMA，从这个商里都看不出来。

在 Windows 仓库根目录用 PowerShell 检查[逐轮记录](../../results/long-context/model.jsonl)。每个长度有三种干扰条件，每种三轮，先检查六个输出 ID 一致，再读空闲条件的时间。程序也记录了 `getrusage` 的主缺页增量。4096 曾有一个背景热缓存窗口出现 8 次主缺页，需保留这条信息解释异常值。

```powershell
@'
from pathlib import Path
from statistics import median
import json
data = list(map(json.loads, Path("results/long-context/model.jsonl").read_bytes().splitlines()))
for t in sorted({x["length"] for x in data}):
    group = [x for x in data if x["length"] == t]
    assert len(group) == 9 and len({tuple(x["tokens"]) for x in group}) == 1
    idle = [x for x in group if x["mode"] == 0]
    att, step = (median(x[k] for x in idle) for k in ("att_ms", "step_ms"))
    print(t, round(100*att/step, 1), round((t+3)*24576/att/1e6, 2),
          [(x["mode"], x["rep"], x["majflt"]) for x in group if x["majflt"]])
'@ | python -
```

## 能否只让 CPU 更容易取到数据，同时保持算题的难度不变？

### 把历史内容和历史地址分开

把实验缩成四个位置，设 K 依次为 A、B、A、B，V 也按两个位置循环。下图中每个位置都有自己的存储空间。用同一条 Q 依次读四个位置，与让 Q 反复读前两个位置，产生完全相同的四个点积。后者实际触及的地址范围只有一半。

```text
逻辑位置            0     1     2     3
完整寻址            0     1     2     3
只读热区            0     1     0     1
取出的 K            A     B     A     B
分数                a     b     a     b
Softmax 分母        exp(a) + exp(b) + exp(a) + exp(b)
```

最容易犯的错是把分母也缩成两项。哪怕在这个特殊输入上求出的加权平均数碰巧相同，指数运算、访存和循环开销都一起变了。这样的实验证明不了读取地址的影响。

[实际微基准](../../tools/int8_eval/long_kernel.cpp#L14)先把四层、两个 KV 头、32768 个位置全部写好，填入的 K、V 每 16 个位置重复一次，所有查询仍各不相同。只在 `View::read` 中给位置加掩码。两种模式走同一读取函数，示意如下。

```cpp
int mask = hot ? 15 : 32767;
const float* row = cache.read(layer, t & mask, kv_head, is_value, tmp);
```

例如位置 19，低四位是 3。完整模式读第 19 个位置，热区模式读第 3 个位置。对于 0 到 32767 的所有 t，完整模式保留原下标，热区模式等价于 `t % 16`。两种模式都已经分配了 128 MiB 的四层 KV，热区模式实际反复触及的 KV 只有 `4 × 16 × 1024 = 64 KiB`。分数区仍随长度增长。切换掩码缩小了工作集，RSS 可以保持原样。这里的 16 是 KV 分页粒度，和 Linux 管理虚拟内存的系统页大小各有自己的单位。

### 如何同时评价七头复用？

两个 A72 工作者分担四层的八个独立层头任务。每个任务有七个查询，要产生七个 64 维输出。方案甲调用七次单头内核，每个查询各读一次整段 K、V。方案乙调用一次七头内核，把同一位置的向量用于七条查询。两种方案都要得到同样的 448 个数。实际计算见[七头与单头调用](../../tools/int8_eval/long_kernel.cpp#L81)和[NEON 内核](../../src/cpp/model/kv_attention.hpp)。这些查询预先生成，四层之间没有真实模型的前后依赖。

|每个头的历史长度|甲完整 ms|甲热区 ms|乙完整 ms|乙热区 ms|
|---:|---:|---:|---:|---:|
|128|0.437|0.358|0.276|0.259|
|512|2.202|1.415|1.201|1.025|
|2048|12.853|5.616|4.894|4.089|
|8192|55.070|22.449|19.104|16.313|
|32768|216.768|89.977|77.041|65.204|

[五轮中位数](../../results/long-context/reuse.csv)有两种读法。横向固定甲，32K 只改地址就少了 126.791 ms，降幅 58.5%。固定乙，只改地址少了 11.837 ms，降幅 15.4%。可见甲对访存局部性非常敏感，乙已缓解大量重复读取。若直接拿甲完整与乙完整比较，可以得到约 2.81 倍的实际内核加速，但同时包含指令数量、循环结构和分数区访问的变化。

### 哪些改法会让这个对照失效？

若把甲换成只计算一个查询的 `group=1`，乙仍算七个，运算量就不配对。复核应选 `reuse.jsonl` 中同为 `group=7` 的行，区别在 `passes=7` 或 `1`。32K 全量甲每次逻辑上要扫 896 MiB，原始字段 `kv_bytes` 只记录唯一容量乘循环次数，还要乘 `passes` 才是逻辑访问量。检查同一长度所有输出校验值一致，再看耗时。即使结果一致，也不能在真实模型里把位置 19 替换为 3，真实 K、V 的数值通常不同。

这个对照同时改善了缓存命中、地址翻译局部性与预取条件。TLB 缓存虚拟页到物理页的翻译，TLB 未命中可能触发页表遍历，即使数据早已在 RAM 中也会发生。进程主缺页为零并不能排除这种成本。下一步用硬件事件检查地址变化究竟伴随了哪些变化。

## 板上没有 perf 命令，C++ 怎样读取每个工作线程的缓存回填和 IPC？

### 第一步，确认内核暴露了什么设备

`perf` 是一个用户态工具。Linux 还提供 [perf_event_open 系统调用](https://man7.org/linux/man-pages/man2/perf_event_open.2.html)，它返回可由 `ioctl` 控制、由 `read` 取数的文件描述符。PMU 是 CPU 中记录硬件事件的单元。先在开发板检查设备和访问策略。

```bash
ls /sys/bus/event_source/devices
cat /sys/bus/event_source/devices/armv8_cortex_a72/type
cat /proc/sys/kernel/perf_event_paranoid
grep Cpus_allowed_list /proc/self/status
```

[项目采集器](../../tools/int8_eval/long_pmu.hpp#L24)从 sysfs 读取 A72 的设备类型。不把这个动态编号写死，也不能把 A72 的事件定义直接套到其他处理器。两名工作线程进入大核集合后分别创建 `LongPmu`。事件按以下顺序打开。

|A72 事件|记录的量|用它回答的问题|
|---|---|---|
|0x11|CPU 周期|执行这段用户态代码消耗多少个核心周期|
|0x08|退休指令|最终完成了多少条指令|
|0x03|L1 数据缓存回填|多少次需要从 L1 以外补入数据|
|0x17|L2 数据缓存回填|扩大地址范围后更深一级回填增加多少|
|0x19|总线访问事件|相关访问事件是否随之改变|

读 `syscall(SYS_perf_event_open, &attr, 0, -1, leader, PERF_FLAG_FD_CLOEXEC)` 时，从中间的 0 和 -1 入手。0 表示当前调用线程，-1 表示随这个线程运行。若只在主线程打开，另一个工作线程的乘加就漏了。首个事件用 `leader=-1` 并初始禁用，之后四个传入首个返回的描述符组成一组。`attr.size` 告诉内核结构体大小，`exclude_kernel` 和 `exclude_hv` 排除内核与虚拟机管理程序。这组统计不覆盖 NPU 内部操作。

### 第二步，弄清每次 read 返回了什么

先预热，读停用状态的基线，`ioctl` 对组长发 `PERF_EVENT_IOC_ENABLE`，并用 `PERF_IOC_FLAG_GROUP` 启用整组。循环结束后整组禁用，再读一次并逐项相减。即使重置事件计数，启用与实际运行时间也不会一起清零，所以这两个时间同样要做差。[快照代码](../../tools/int8_eval/long_pmu.hpp#L89)遇到中断会重读，长度或事件数量不对就判失败。

```text
内核读出 8 个 uint64    nr=5, enabled, running, cycles, ins, l1, l2, bus
日志保存 7 个差值       cycles, ins, l1, l2, bus, enabled, running
```

若启用 10 ms，实际只获准计数 8 ms，读到 80 万条指令，可按 `80 万 × 10 / 8` 粗估 100 万条，前提是计数片段足够代表全程。每个线程先独立校正，再累加。`running=0`、时间颠倒或整行全零时应将 PMU 样本标为无效。先检查 `errno`，权限不足、事件不支持和整组无法被调度应分开处理。只有耗时仍可用时就只报告耗时。

### 第三步，用历史样本亲手算一次

Windows 仓库根目录运行下面的 PowerShell，读取[原始事件组](../../results/long-context/reuse.jsonl)。所有 300 个窗口的两名工作者运行比例均为 1，代码仍保留校正步骤。每种配置先分别取五轮计数的中位数，再按[仓库汇总口径](../../tools/int8_eval/long_report.py)计算 IPC 和 MPKI。两个工作线程的用户态周期可以相加，重合的墙钟时间只取主计时器的 `ns`，短序列还需除以 `loops`。

```powershell
@'
import json
from pathlib import Path
from statistics import median
data = list(map(json.loads, Path("results/long-context/reuse.jsonl").read_bytes().splitlines()))
assert len(data) == 300 and all(0 < p[6] <= p[5] for r in data for p in r["pmu"])
print("min duty", min(p[6]/p[5] for r in data for p in r["pmu"]))
d = [r for r in data if r["length"] == 32768 and r["mode"] == 0]
assert len({r["checksum"] for r in d}) == 1
for passes in (7, 1):
    for hot in (0, 1):
        rows = [r for r in d if r["passes"] == passes and r["hot"] == hot]
        assert sorted(r["rep"] for r in rows) == list(range(5))
        def count(j):
            return median(sum(p[j]*p[5]/p[6] for p in r["pmu"])/r["loops"] for r in rows)
        cycles, ins, l2 = map(count, (0, 1, 3))
        ms = median(r["ns"]/1e6/r["loops"] for r in rows)
        print(passes, hot, *(round(x, 3) for x in
              (ms, ins/1e6, l2/1e6, 1000*l2/ins, ins/cycles)))
'@ | python -
```

|路径|指令数，百万|L2 回填，百万|每千指令 L2 回填 MPKI|每周期指令 IPC|
|---|---:|---:|---:|---:|
|甲完整|442.24|18.044|40.80|0.612|
|甲热区|442.24|0.027|0.062|1.470|
|乙完整|314.05|2.893|9.21|1.220|
|乙热区|314.05|0.346|1.10|1.443|

甲的指令总数几乎不变，L2 回填和耗时一起下降，说明大幅加速可以在没有减少运算的情况下发生。乙完整仍有较多回填，但改为热区后 IPC 提升较小，可能有更多乘加与取数同时进行。PMU 还覆盖分数区等访问。把 L2 回填直接乘缓存行大小，会漏掉其他设备流量、写回和缓存层次之间的差异，无法得到 DDR 控制器读写字节。

## 小核也开始读内存，或者大核降频，怎样用结果排除错误解释？

### 把小核忙碌和大量外部访问尽量分开

如果拿系统空闲和四个后台线程持续读内存对比，会同时改变 CPU 活跃度、发热和共享资源占用。[干扰线程](../../tools/int8_eval/long_load.hpp#L38)用 `pthread_setaffinity_np` 将四个后台线程分别绑在 CPU 0 到 3，并用 `sched_getcpu` 核对。每个线程都分配 8 MiB，按 4096 字节为一块运行相同的 NEON 加载和加法。

- `mode=0` 让后台线程睡眠，作为空闲基线。
- `mode=1` 每次读取同一块 4 KiB，数据很容易由缓存供应，线程仍在工作。
- `mode=2` 走完 8 MiB 再回头。四个线程合计轮转 32 MiB，增加对共享访存路径的需求。

控制线程等所有后台线程确认新模式，再等 40 ms 才继续。前台的 `hot` 切换 KV 读地址，后台的 `mode` 切换小核干扰。把它们看成两个独立开关。先固定前台，再只改后台条件。

|前台任务|小核重复 4 KiB，ms|小核扫描 8 MiB，ms|变化|
|---|---:|---:|---:|
|32K 四层，甲完整|215.50|252.75|+17.3%|
|32K 四层，甲热区|89.99|90.12|约 +0.1%|
|32K 四层，乙完整|76.97|79.71|+3.6%|
|8K 整模中的注意力|129.20|132.18|+2.3%|
|8K 整模每步|186.31|192.37|+3.3%|

甲完整的五轮范围分别为 213.49 至 220.14 ms 和 249.52 至 254.87 ms，甲热区几乎不变。只用「小核忙导致全机都慢」很难解释这种差异。另一个看似矛盾的现象是 8K 整模下，后台重复 4 KiB 统计出约 27.68 GB/s，而扫描 8 MiB 只有 5.25 GB/s。这里计的是循环完成次数乘访问字节，反复读缓存能很快累积大量逻辑字节。看[原始分组](../../results/long-context/reuse.csv)时需对齐前后台两个条件。

### 反过来只改变大核频率会怎样？

[历史脚本](../../tools/int8_eval/long_clock.sh)在独立实验中临时把大核最高频率从 1608 MHz 降到 816 MHz，读回确认，再恢复并校验。假设执行周期数不变，时间应变为约 1.97 倍。实测 32K 双线程七头复用变为 1.80 倍，纯扫描变为 1.59 倍。前者仍明显依赖 CPU 速度。注意 [effects.csv](../../results/long-context/effects.csv) 的 `group=1` 只算一个查询，不能冒充甲。低频和高频各三轮，按先低后高执行，温度和顺序可能影响结果。频率也会影响访问并发度，无法把 1.80 倍直接换算成计算时间百分比。

### 在开发板复查，如何避免测量污染？

已有测试目录的 `long_reuse` 由[这份 C++](../../tools/int8_eval/long_kernel.cpp)交叉编译而来，只依赖 CPU 和 OpenMP。需要重建时，可在 Linux 虚拟机对应源码根目录运行下面的命令，产物另存，按[原传输步骤](../long-context-commands.md#L236)同步到开发板。下面的板端示例使用原有二进制。

```bash
aarch64-linux-gnu-g++ -O3 -std=c++17 -pthread -fopenmp -Isrc/cpp \
  tools/int8_eval/long_kernel.cpp -o long_reuse_check
```

开发板先查时钟及温度，再用 `probe` 跑两行长度 1024 的样本。`strace` 仅用于查看系统调用是否成功，正式测量另开一次，避免跟踪器放大耗时。

```bash
cd /userdata/ai-infra/research/long-context || exit 1
cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq
cat /sys/class/thermal/thermal_zone0/temp
cat /sys/kernel/debug/clk/scmi_clk_ddr/clk_rate
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
strace -f -e trace=perf_event_open,ioctl,read taskset -c 4-7 ./long_reuse probe
```

在空闲测试板同一终端执行完整对照时，会额外启动四个小核压力线程。新建文件保留标准输出，轮次提示走标准错误。期望看到 300 行，即五种长度、四种前台组合、三种背景、五轮重复。

```bash
out=$(mktemp ./reuse-check.XXXXXX) || exit 1
taskset -c 4-7 ./long_reuse reuse > "$out" && wc -l "$out"
```

历史窗口末尾读到 DDR 时钟 2112 MHz，它只描述频率。若要进一步证明整机 DDR 饱和，需要同一窗口的控制器读写字节、同板同频可持续带宽基准，以及其他频率受控时改变内存带宽的实验。目前能确认重复扫描受访存显著限制，七头复用降低了这种敏感度。完整模型只测到 8K，32K 的证据来自四层模拟内核。下一步若分析 NPU 原生 KV，需再分别测增量写入、主机同步、设备矩阵乘与 CPU Softmax，检查整步到底在等哪一段。
