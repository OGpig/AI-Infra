# 从权重到首个 Token · RK3576 端侧推理实验手册

**[打开单文件 HTML](../rk3576-lab.html)**　·　[这次的终端命令](../rk3576-lab-commands.md)　·　[原始记录](../../results/fieldbook/)　·　[采集与复算工具](../../tools/fieldbook/)

GitHub 上请从 HTML 文件页面选择 **Download raw file**，在本地浏览器打开下载的文件。阅读、搜索、KV 扩容演示和资源时间线均可离线使用。点击源码和原始实验文件会跳到 GitHub。也可以直接在下面分章读 Markdown。

## 怎么用这本手册

- **想从零理清一次推理**，从第一章的 ID 16 开始。先算一个词表偏移和四个激活值，再去第二、三章看这行输入如何与整数权重相乘。
- **想读懂 C++ 调度**，对照第四、五章和[源码](../../src/cpp/)。在交互版中切换第 26、27、28 个输出，看为何同样只新增一行，耗时会突然变长。
- **想动手定位瓶颈**，先复算第七章样本，再打开「资源时间线」，切换两次自研运行和 RKLLM 的全程与 Decode。第八章追查启动，第九章追查长上下文。第十章检查结论能推广到什么范围。
- **查阅时**，按 `/` 搜全文，多个关键词用空格分隔。例如 `futex 9423`、`K 拆开`、`4096 频率`。按 Esc 清除条件。小屏先点「目录」。代码框可以单独复制，请先确认代码上方写的执行环境。

|章|带着什么问题读|可复核的对象|
|---|---|---|
|[01 从一句提问跟到前两个输出](01-request.md)|输入一个 ID 为什么要查 896 个数字|词表行、RMSNorm、初始激活、24 个输出与 23 个间隔|
|[02 从 HF 权重到 NPU 矩阵](02-weights.md)|文件里的一行怎样变成分块矩阵|字节偏移、32×32 布局、切 N 与切 K、故意错位的负对照|
|[03 量化策略与精度验证](03-quant.md)|哪些值要减零点，哪些保留浮点|补偿项、w60 策略、中文困惑度和精度对照|
|[04 CPU 与双核 NPU](04-scheduling.md)|为什么拆 64 和 39，谁在做 Top-K|融合与分段、设备提交、线程同步、缺页|
|[05 Attention 与原生 KV](05-attention.md)|普通 KV 已经存在，为什么还要存一份|因果掩码、跨块 Softmax、NEON、K 与 V 两种偏移、扩容|
|[06 分页与多请求调度](06-paging.md)|共享前缀后怎样保证请求互不污染|逻辑页、写时复制、批处理、排队时延|
|[07 Linux 时间线](07-linux.md)|CPU 只用了 0.78 核，其他线程在等谁|时标、进程和线程计数、驱动读数及采样误差|
|[08 内存和 I/O](08-faults.md)|为什么同一份模型这次多等四秒|映射、常驻、锁页、分区扇区、futex、ioctl|
|[09 访存限制](09-memory.md)|Attention 占比上升是否足以证明 DDR 饱和|同算量对照、硬件事件、争用与频率实验|
|[10 如何读性能对照](10-evidence.md)|就绪首 ID 更快，为何新进程反而更慢|42 条历史记录、配对分析、消融边界、后续设计|

## 最短复现路径

在 Windows 仓库根目录运行，复算现有五个进程的 15 行阶段数据。只依赖 Python 3 标准库，无需板卡和模型。输出对应[归档 CSV](../../results/fieldbook/summary.csv)。

```powershell
python tools/fieldbook/analyze.py results/fieldbook/pass1.json results/fieldbook/pass2.json results/fieldbook/plain.json results/fieldbook/trace.json results/fieldbook/rk8.json
```

要采新数据，按[第七章第一问](07-linux.md)准备已有部署和脚本。Windows 负责编辑与传输，Linux VM 用于交叉编译，RK3576 用于板测。板上默认复用 `/userdata/ai-infra/research/resident-vs-rk8` 内的两个程序，采集目录为同级的 `fieldbook`。本轮没有重编译推理程序。设备、模型和工具链见[环境说明](../environment.md)与[版本清单](../../results/resident-vs-rk8/hashes.txt)。

### 证据的范围

- [布局正负对照](../../results/fieldbook/matmul-layout-check.md)来自此前的矩阵检查记录。本次新抓了 [pass1](../../results/fieldbook/pass1.json)、[pass2](../../results/fieldbook/pass2.json)、[plain](../../results/fieldbook/plain.json)、[trace](../../results/fieldbook/trace.json)、[rk8](../../results/fieldbook/rk8.json)。前两轮连续执行，未主动清缓存。普通和跟踪分别仅一轮，另有 [strace 汇总](../../results/fieldbook/trace.strace)。部分 C++ 提示语在 JSON 的 meta 中有编码替换字符，数值和英文标记能正常解析。保留了原始采集结果。
- 第五章滑块用[103 入、96 出的历史对照](../../results/resident-vs-rk8/extended.jsonl)。第七章时间线用本次 103 入、24 出的三次采样。图上 NPU 百分比是设备采样，不能从中读取单个算子真实开始和结束的时刻。
- 第十章复算[已有同板对照](../resident-vs-rk8.md)。其中提出的 32 次交叉消融、额外锁页干预和统计窗口校准均为后续实验设计。手册中出现的教学小矩阵、估计的数据量与实际硬件计数分别标注。

## 下一轮实验记录模板

```text
问题 / 若猜想正确应出现的变化 / 什么观察会推翻猜想
代码提交、二进制、模型与 pack 哈希 / 量化策略与精排 K 的实际值
板卡内核、驱动、频率、温度、可用内存 / 其他负载与页缓存准备
完整命令与环境 / 输入 ID、输出限制、停止条件 / 对照组和唯一主动变量
执行顺序、预热、重复数 / 无跟踪基准与诊断运行分别存放
原始文件和退出状态 / 完整输出、参考 ID 或同序列 NLL、误差阈值
launch、ready、首末 ID / 逐步间隔分布、最慢步及该步历史长度
进程 CPU 时间、分线程等待 / RSS、锁页、缺页、分区读、NPU 分核与有效样本数
重算命令、每轮结果与配对差异 / 能支持的结论、没排除的因素、下一次只改什么
```

## 修改手册后重建

编辑本目录中有两位数字前缀的 Markdown。页面与交互脚本位于 [tools/fieldbook](../../tools/fieldbook/)。以下命令在 Windows 仓库根目录执行，依赖安装到未跟踪的 build 目录。HTML 会被重新生成，直接编辑它的改动不会保留。历史代码链接固定到 `16709aa`，新材料指向 `codex/rk3576-fieldbook`。

```powershell
python -m pip install --target build/fieldbook/lib markdown-it-py==4.0.0 mdurl==0.1.2
python tools/fieldbook/build.py
```

如需重新测试交互，准备 Node.js、Microsoft Edge 与 playwright-core。检测脚本在离线模式下打开 1366 和 375 像素宽的页面，检查搜索定位、锚点刷新、代码复制按钮、图表数据和横向溢出。截图写到 `build/fieldbook`。

```powershell
npm install --prefix build/fieldbook playwright-core@1.56.1
$env:NODE_PATH = (Resolve-Path build/fieldbook/node_modules).Path
node tools/fieldbook/check.cjs
```
