# 怎样读懂一次性能对照

同一块 RK3576，同一个 Qwen2.5-0.5B-Instruct，输入 103 个 token，自研版可以早 419 ms 给出第一个 ID，用户也可能多等 2.47 秒。两个数字来自同一批测量。下面从一条原始记录出发，重算 42 次历史板测，再用自研框架内部的消融回答一个更难的问题，究竟是哪项改变节省了时间。

## 明明首个 token 快了，为什么打开程序反而等得更久？

### 先画出坐在电脑前的人会经过哪几段

想象在板上打开一个只能回答一次的命令行程序。你按下回车，系统启动进程，程序加载模型，计算输入，选出第一个 ID，接着每生成一个 ID 就汇报一次。换成已经常驻的助手，进程启动和模型加载可能在你打开对话框前就完成。比较两者时，秒表的起点应当随使用场景改变。

```text
父进程 launch → 子进程 main → ready → ID₁ → ID₂ → … → ID₂₄ → 退出
  |───────── 初始化 ─────────|  |首段|  |───── 23 个解码间隔 ─────|
  |──────────── 启动到首 ID ─────────|
```

[采集器](../../tools/int8_eval/board.py#L71)在板端创建子进程前读 `time.monotonic_ns()`。后续标记也来自同一块板的单调时钟，用纳秒差除以一百万换算成毫秒。电脑上量一次 SSH 总时间还会混入连接和终端传输。这里两边直接传入 ID，计时截止于程序拿到 ID 的标记，没有测到原文分词、网络流式传输和界面渲染，也没把进程退出计入末 ID 时间。

| 读者想知道的事 | 在每条记录里怎么算 | 解释时要保留的条件 |
|---|---|---|
| 一次启动的准备成本 | `ready − launch` | 包括启动进程和就绪前所做的工作 |
| 模型就绪后多久有第一个 ID | `TTFT = first − ready` | 包括处理提示和首次选词 |
| 一个新进程多久有第一个 ID | `first − launch` | 两边就绪前后分工不同时也适用 |
| 后面生成一个 ID 平均等多久 | `TPOT = (last − first) / (n − 1)` | 输出 n 个 ID 只有 n−1 个间隔，n=1 时无定义 |
| 只看连续解码有多快 | `1000 / TPOT_ms` | 先算整段平均间隔，避免逐步取倒数后平均而高估吞吐 |

自研版在 `ready` 前已上传权重、预热并预取词表。RKLLM 在初始化成功后、首次运行前报告就绪。自研提前做的工作在 TTFT 里看不见。两边每次都开新进程，系统文件页缓存沿用当时状态。想回答断电重启后的第一条请求，或常驻进程连续服务几十轮的实际表现，还需要各自的实验。

### 拿一行数据用手算

打开[主实验原始记录](../../results/resident-vs-rk8/pairs.jsonl)，找 `length=103`、`mode=resident`、`rep=0`。为便于读数，下面已经减去该次 `launch=79192533555682` 纳秒。

| 事件 | 距启动 ms | 进程累计 CPU ms |
|---|---:|---:|
| main | 7.225 | 6.576 |
| ready | 7425.298 | 3498.667 |
| 第 1 个 ID | 8244.941 | 4706.403 |
| 第 24 个 ID | 9713.630 | 5881.133 |

这一轮从就绪到首 ID 只要 819.64 ms。接下来用 1468.69 ms 生成 23 个 ID，平均间隔 63.86 ms，约 15.66 ID/s。如果从启动计时，整段 24 个 ID 花了 9.714 秒，平均每秒只交付 2.47 个。后者包含了一次性成本。

回到[三轮中位数](../../results/resident-vs-rk8/summary.csv)，103 输入时自研与 RKLLM 就绪到首 ID 分别为 823.94 和 1242.66 ms，启动到首 ID 却为 8125.17 和 5654.45 ms。若产品每次启动只答一句，优先处理加载路径。若用户连续提问，应在同一进程内记录每次请求到达和返回的时标，先验证初始化确实只付一次，再谈摊销。

## 只有归档文件，怎样从原始时标复核 42 次板测？

### 点清实验单位，看看两边到底吃到了什么

一次记录对应一次新建进程的请求。三份文件解决三个不同问题。把它们混起来取中位数，会使 103 个输入这一档占据过大的权重，还会把输出长度的变化误当作版本差异。

| 文件 | 输入 → 输出 ID 数 | 测试路径与轮数 | 次数 |
|---|---|---|---:|
| [pairs](../../results/resident-vs-rk8/pairs.jsonl) | 37、103、999、2023、4071 → 24 | 自研 w60 常驻与 RKLLM W8A8，各 3 轮 | 30 |
| [extended](../../results/resident-vs-rk8/extended.jsonl) | 103 → 96 | 两条原路径加 RKLLM 启动时绑定 CPU 4–7，各 3 轮 | 9 |
| [cap4096](../../results/resident-vs-rk8/cap4096.jsonl) | 103 → 24 | RKLLM 上下文上限固定为 4096，3 轮 | 3 |

[构造输入的代码](../../tools/int8_eval/resident_pair.py#L13)取[样本](../../results/int8-mixed/cases.json)中 37 或 103 个 ID。更长的提示在第 24 个 ID 之后插入重复的 64 个 ID 片段，截取到目标长度。这样可以准确控制矩阵形状和历史长度。它也带来明显限制，模型看见的大段文字高度重复，不能用这组输入评价长文理解。对照前还要逐项比较命令行里的 ID，长度相同的两段文本也可能完全不同。

### 在本机复算，不重新运行推理

在 Windows 或 Linux 的仓库根目录用 Python 3.9 以上版本运行下段，无需第三方库。保持 Python 的断言开启。只借用仓库的 [check](../../tools/int8_eval/resident_pair_report.py#L26) 校验返回码、输出个数、标记顺序、模式与调用次数，独立计算时间和资源，再与三个汇总文件核对。脚本全程只读。

```python
import csv, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, "tools/int8_eval")
from resident_pair_report import check

root = Path("results/resident-vs-rk8")
plans = [
    ("pairs", "", [37, 103, 999, 2023, 4071], ["rk8", "resident"], 24),
    ("extended", "extended-", [103], ["rk8", "resident", "rk8-bound"], 96),
    ("cap4096", "cap4096-", [103], ["rk8"], 24),
]
prompts = {}
count = 0
for name, prefix, lengths, modes, steps in plans:
    groups = defaultdict(dict)
    prev_last = -1
    for line in (root / (name + ".jsonl")).read_bytes().splitlines():
        r = json.loads(line)
        ids = check(r)
        L, mode, rep = r["length"], r["mode"], r["rep"]
        assert prompts.setdefault(L, ids) == ids and r["steps"] == steps
        assert L in lengths and mode in modes
        if mode != "resident":
            cap = 4096 if name == "cap4096" else max(512, 1 << (L + steps - 1).bit_length())
            assert r["context"] == cap
        m = r["marks"]
        ready, first, last = m[1][1], m[2][1], m[-1][1]
        assert prev_last < r["launch"] <= m[0][1]
        prev_last = last
        gaps = [(b[1]-a[1])/1e6 for a, b in zip(m[2:], m[3:])]
        rss = [s[1] for s in r["samples"] if first <= s[0] < last]
        d = (last-first)/1e6
        group = groups[L, mode]
        assert rep not in group
        group[rep] = dict(ttft_ms=(first-ready)/1e6,
                          start_first_ms=(first-r["launch"])/1e6,
                          tpot_ms=d/(steps-1), max_gap_ms=max(gaps),
                          dec_cpu=(m[-1][2]-m[2][2])/d,
                          dec_rss_mib=max(rss)/1024, peak_mib=m[-1][3]/1024)
        if name == "extended" and mode == "resident":
            print("gap", rep, gaps.index(max(gaps))+1, round(max(gaps), 2))
        count += 1

    with (root / (prefix + "summary.csv")).open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    expected = {(L, mode) for L in lengths for mode in modes}
    assert len(summary) == len(expected)
    for line in summary:
        key = int(line["length"]), line["mode"]
        expected.remove(key)
        g = groups[key]
        assert sorted(g) == [0, 1, 2]
        for col in g[0]:
            mid = median(r[col] for r in g.values())
            assert abs(mid-float(line[col])) <= 0.000051, (name, key, col)
    if name == "pairs":
        a, b = groups[103, "rk8"], groups[103, "resident"]
        print("paired ms", [round(a[i]["tpot_ms"]-b[i]["tpot_ms"], 2)
                            for i in range(3)])
assert count == 42
print(count, "runs verified")
```

### 为什么要留下三列资源数据

每个 `marks` 元素依次存标签、单调时钟纳秒、进程累计 CPU 毫秒、进程峰值 RSS KiB。上例首末 ID 的 CPU 差为 1174.73 ms，除以 1468.69 ms 得 0.80 核当量。线程可能短时同时跑满几个核，再一起等待 NPU。这个平均数无法告诉我们哪一核一直在忙。

`samples` 的第二列来自 `/proc/PID/status` 的 `VmRSS`，每约 25 ms 读取一次。用左闭右开区间筛选，避免阶段交界处重复计数。4071 输入下，自研与 RKLLM 的解码 RSS 采样峰值中位数为 1134.74 和 957.15 MiB。查看末次 `getrusage` 留下的 `ru_maxrss`，两者又变成 1136.41 和 1141.81 MiB。启动时短暂占用的页已经释放，高水位仍会记住它。两种读数还都无法完整覆盖设备分配。若目标是同时接纳更多请求，尤其要看解码期持续留存的内存，并另外核查驱动分配。

## 三轮都跑完了，哪些提升可信，哪些还要找反例？

### 把每一轮配对，再看差多少

把两辆车在同一时段各跑一圈，比较这一圈差几秒，可以减少早晚温度变化的干扰。推理也一样。[采集顺序](../../tools/int8_eval/resident_pair.py#L68)按相同长度、相同轮次串行交替。令 A 为 RKLLM 默认调度，B 为自研常驻。103 输入、24 输出时，上一段脚本打印的 `paired ms` 来自下表，数值为每轮 TPOT，单位 ms。

| 轮次 | 顺序 | A | B | 同轮 A − B |
|---|---|---:|---:|---:|
| 0 | A 后接 B | 70.779 | 63.856 | 6.923 |
| 1 | B 后接 A | 72.396 | 65.947 | 6.449 |
| 2 | A 后接 B | 71.459 | 68.513 | 2.946 |

三轮差值都为正，但范围很宽。两列中位数相减约 5.51 ms，同轮差值的中位数约 6.45 ms。前者描述两组各自的典型表现，后者描述相邻两次请求的差。三轮里 A 有两次先跑，热状态和页缓存的影响还没有平衡。若加上第三个绑核版本，简单反转三项的顺序会让中间的 B 永远排第二。想打散位置效应，可以让三个版本的六种排列各出现一次。

还有一个常见的算术陷阱。4071 输入时，自研初始化中位数 7025.80 ms 加就绪首 ID 中位数 55229.08 ms，得 62254.88 ms，实际启动到首 ID 的中位数为 61279.85 ms。不同列的中间值可以来自不同轮次。求单次请求总时长时先在每条记录里相减，再汇总。999 是本轮首个计入启动后仍领先的采样长度，103 与 999 之间没有更密的测点，不能直接把 999 写进调度器当阈值。

### 用两个反例缩小可能原因

| 猜想 | 已有的对照 | 能支持到哪一步 |
|---|---|---|
| RKLLM 慢在没有绑大核 | [103 → 96](../../results/resident-vs-rk8/extended-summary.csv) 默认 69.21–69.91，绑定 CPU 4–7 后 66.79–70.13 ms | 两组范围交叠，三轮中位数差 0.87 ms。需再查各线程实际亲和性和更多轮次 |
| 只要配置 4096 上限就会拖慢解码 | [103 → 24](../../results/resident-vs-rk8/cap4096-summary.csv) 上限从 512 到 4096，TPOT 从 71.46 到 69.03 ms，解码 RSS 从 889 到 932 MiB | 提高上限没有复现实际输入 4071 时的 275.68 ms。附加组在主实验之后跑，也无法由此断言调高上限能提速 |

### 最长的一步比平均值多告诉了我们什么

脚本打印的三个 `gap` 都落在 26，耗时分别为 87.15、83.28、87.53 ms。输入 103 个 ID，模型先预测第 1 个 ID。第 25 次 Decode 把第 25 个输出写入 KV，历史刚好 128，随后给出第 26 个 ID。再把第 26 个输出写回，历史增至 129，触发扩容，之后才给出第 27 个。这正是第 26 个间隔。三轮都记录了 1.5 MiB 迁移，另有分配和建立新矩阵形状。若要拆出复制本身的代价，应给这些操作分别打点，再加提前分配的对照。

95 个间隔共享同一个进程、温度、KV 和生成轨迹，不能把三轮当成 285 次独立请求。这里可以报告三次最大值和位置，不能承诺服务的 P99。研究服务尾延迟要另收大量独立请求，记录并发、排队和超时，预先说明要统计的是每个请求的首 ID、最长停顿，还是所有间隔的分布。

## 4071 输入时解码吞吐达到 3.24 倍，能给 KV 常驻记多少功劳？

### 保持其他条件不变，查明具体省掉了什么

4071 输入、24 输出时，自研三轮 TPOT 为 84.83–85.68 ms，RKLLM 为 268.74–301.51 ms。用中位数算，吞吐之比为 `275.68 / 85.0456 ≈ 3.24`，等价于平均间隔降低约 69.2%。这描述两套完整系统。两边的量化、词表头、线程调度、缓存管理和实际生成序列都可能不同，RKLLM 三轮还出现了[两种输出](../../results/resident-vs-rk8/examples.json)。同一档启动到第 24 个 ID 为 63.23 和 79.46 秒，计入初始化和提示计算后，整段时间仅缩短约 20.4%。

换一个容易验证的问题。保持自研 w60 权重、FP16 Attention 矩阵乘、CPU Softmax、线程配置和输入不变，只切换 `--attention npu` 全量重排与 `npu-resident` 增量常驻。[历史消融](../../results/resident-kv/summary.csv)中，两条路径在下面各档的输出 ID 一致。箭头左为全量，右为常驻。时间均为毫秒。

| 输入 → 输出 | 轮数 | 每步 Attention | 整步 TPOT | 就绪首 ID | 新增活跃原生 KV |
|---|---:|---:|---:|---:|---:|
| 103 → 12 | 3 | 8.80 → 7.89 | 70.88 → 68.65 | 812.80 → 824.70 | 1.5 MiB |
| 999 → 12 | 3 | 23.54 → 12.75 | 85.15 → 72.81 | 8283.99 → 8301.04 | 12 MiB |
| 4071 → 24 | 1 | 63.91 → 27.12 | 122.68 → 87.38 | 56595.35 → 54535.85 | 48 MiB |

999 输入的 11 次 Decode，旧路径要重排 `48 × (1000 + … + 1010) = 530640` 对 K、V。新路径只需 `48 × 11 = 528` 对。两者记录的 `dec_sync` 却都是 138412032 字节。这个字段累计同步接口涉及的字节，实际 DRAM 流量还需要硬件计数器。重排行数、Attention 时间和整步时间同时下降，支持减少重排有效。旧的 4071 对照只有一轮，可报告该轮 TPOT 降低 28.8%，不能把它从跨框架的 69.2% 中直接扣除，两个百分数的分母都不同。

还要保留反例。103 输入时，`npu-prefill` 在解码把 Attention 交给 CPU，TPOT 为 65.70 ms，比常驻还短。常驻也没有在 999 这一档缩短首 ID 等待。短上下文、内存紧张或请求只生成几个字时，选择可能改变。

### 下一轮怎样检验常驻收益是否随长度增加

下面是待做的两因素交叉实验。因素一选 103 或 999 个输入，因素二选全量 A 或常驻 B。固定输出 24，两个长度的末次历史分别为 126 和 1022，避开 128 和 1024 的扩容边界。每块执行 2 轮，一次 AB 再 BA，下一块改成 BA 再 AB，同时反转长度顺序。共 4 块、32 次新进程。使用[既有板端目录和依赖](../resident-kv-commands.md)，在 RK3576 的 Bash 中运行。输出目录由 `mktemp` 独立创建，保留原始归档。

```bash
set -eu
cd /userdata/ai-infra/research/resident-kv
out=$(mktemp -d ./ablation.XXXXXX)
printf '%s\n' "$out"
sha256sum ./infer ../int8-mixed/w60.pack ../int8-mixed/cases.json > "$out/files.sha256"
for block in 0 1 2 3
do
    lengths=(103 999)
    modes=(npu npu-resident)
    if (( block % 2 == 1 ))
    then
        lengths=(999 103)
        modes=(npu-resident npu)
    fi
    python3 attention_bench.py "$out/block-$block.jsonl" \
        --lengths "${lengths[@]}" --rounds 2 --steps 24 --modes "${modes[@]}"
done
```

开跑前记录 CPU 和 NPU 调频策略、环境变量、温度与板上其他负载，块间复查温度和实际频率。[脚本](../../tools/int8_eval/attention_bench.py#L45)会核对 QK、PV 调用数和增量行数。分析时另查 `early_stop`、输出 ID、一轮内两条路径的 `dec_moved` 和运行顺序。发生早停、输出分叉或意外迁移时保留记录，先查原因，避免把做得更少算成做得更快。

每块内各长度先算同轮 `TPOT_A − TPOT_B` 并对两轮取平均，最后用长输入的节省量减短输入的节省量。如果四块差值持续为正，且 `dec_rows`、`dec_attn_ms` 方向一致，就有证据说明这两个长度之间常驻的收益随历史增长。若只有重排行数下降，整步时间没动，应继续查同步和等待。若要推广到真实对话，还要更换不同内容的提示、增加重复块，并单独加入跨边界的长度测试。
