# RK3576：为推理和同板业务分别留出 CPU 预算

**推荐**：板子专用于交互推理，从四大核 dedicated 开始；CPU 时间比逐 token 延迟更紧，用 passive；另有周期性业务时，把推理限制在大核 4、5，再用该业务的真实截止时间验收。三个配置均沿用 hybrid：词表头用双 NPU，decode gate/up 不强行分核。这里的配置是进程启动策略，不是在线自动调度器。

## 板上用法

```sh
cd /userdata/ai-infra/research/serving-budget-dec07
sh rk3576-budget.sh shared ./budget-run generate ../direct-matmul-dec06/cpp/pkg9 \
  --prompt 你好 --steps 8 --greedy-head tile
```

把 shared 改成 dedicated 或 passive 即可。CPU 预算封装在 [启动脚本](../tools/rk3576-budget.sh)：dedicated 使用 4–7，libgomp 默认等待；passive 保持相同四核、等待时允许休眠；shared 使用 4、5，最多两个 OpenMP 线程，等待时允许休眠。taskset 的初始亲和性加上 OpenMP places 并非 cpuset/cgroup 隔离，不限制系统 IRQ、内核线程或其他业务。切回 `--greedy-head full` 即为参考词表路径，亦是未传参数时的默认值。

## 独立进程对比

同一块板、同一二进制、同一组显式输入 ID、贪心输出 8 个，Qwen W4A8 主干/W8 head/FP32 KV，四轮轮换顺序，各列是轮中位数。TTFT 从模型就绪到首 ID，不含加载；TPOT 只取后 7 个间隔；CPU ms/token 是同期进程 user+sys 总增量除以 7，不是墙钟时间、功耗或 NPU 占用。

| 输入 | 配置/词表 | TTFT ms | TPOT ms | CPU ms/token |
|---:|---|---:|---:|---:|
| 30 | dedicated/full | 321 | 55.5 | 23.1 |
| 30 | dedicated/tile | 322 | 55.8 | 23.0 |
| 30 | passive/tile | 324 | 55.0 | 22.4 |
| 30 | shared/tile | 342 | 53.2 | 22.3 |
| 229 | dedicated/full | 1675 | 56.6 | 78.8 |
| 229 | dedicated/tile | 1681 | 54.4 | 79.0 |
| 229 | passive/tile | 1685 | 65.6 | 51.8 |
| 229 | shared/tile | 2135 | 69.6 | 47.2 |

短输入 TPOT 波动重叠，不足以证明保留两核能提高吞吐；长输入的 attention 本来就会使用四大核。tile 对 full 的长输入 TPOT 范围也有重叠（53.8–55.7 / 54.8–57.4 ms），不能承诺固定加速比。各配置峰值 RSS/HWM 约 576 MiB（短）/ 623 MiB（长），没有可辨认的整进程峰值改善。独立三轮检查将 libgomp 自旋次数设为 4096（balanced）：229 ID 的 TPOT/CPU ms 为 66.2/52.9，未优于同组 passive 的 64.6/51.2，不推荐额外调这个旋钮。系统 CPU governor 读数为 performance，NPU 为 rknpu_ondemand，未改系统设置。

## 词表头流水

[Head::greedy_tiles](../research/direct-matmul-dec06/cpp/matmul.cpp) 把 [1,896] 激活量化一次；两个 NPU 核分别处理交错的 19 个词表 tile（共 151936 行，每块至多 4096 行）。每个提交线程在其 tile 的 C 同步读回后，在本地做逐行反量化并选局部最大值，可和另一核尚未完成的作业重叠。不额外启动第三个常驻归约线程，不跨 token 猜测。最终按词表顺序合并，有限分数相等取较小 ID。正常生成不再为该词表头构造整个 int32 和 FP32 数组；带 --dump 时写完整 FP32 行，CPU BF16 head 回退到原路径。这是贪心专用路径，不能用局部最大值实现 top-p 采样。

![词表头双核及 CPU 在核运行区间](../results/serving-budget-dec07/head.png)

另取 30 个 ID、只生成一个 token，私有 ftrace 检查无丢失，将每次自研提交与该核完成 IRQ 对齐。词表头窗口 11.177 ms，双核作业窗口相交 6.121 ms。依据 sched_switch 裁剪后，两线程执行归约的合计 CPU 时间 0.833 ms，其中 0.688 ms 与至少一个 NPU 作业窗口相交。这里是提交到完成中断，不是硬件 PMU；包含打点开销。归约的时间上限很小，不应期待它改变整个模型的数量级。

## 工业共载

另做三轮 229 ID 共载：CPU 6、7 各有一个普通优先级的合成周期任务，每 10 ms 释放一项约需 2 ms 进程 CPU 时间的工作。响应时间从预定释放到完成，包含迟唤醒；按释放时间划入 prefill 或 decode，先合并两核取每轮 P95 再取三轮中位数。超期数为三轮实数。不同策略阶段时间不同，因此总任务数也不同。

| 策略 | TTFT / TPOT ms | 邻居响应 P95 ms（prefill / decode） | 超 10 ms（prefill / decode） |
|---|---|---|---|
| dedicated/tile | 1698 / 57.3 | 9.35 / 4.25 | 30/1019；0/238 |
| passive/tile | 1695 / 64.5 | 8.92 / 2.68 | 11/1018；0/276 |
| shared/tile | 2153 / 64.5 | 2.26 / 2.48 | 20/1290；7/270 |

留核改善常见响应，但 shared 在 decode 仍有 7 次超期。不能用一个好看的 P95 代替尾部验收，也不能断言这些离群值的原因。该实验不是实际 PLC、音视频链路或硬实时测试。若漏 deadline 不可接受，应在真实采集/控制业务上测最大响应、漏期、热稳态和掉频，核查 IRQ 亲和性与调度策略；不能仅凭本启动脚本上线。若上线延迟包括排队与加载，还需常驻 worker、有限队列、上下文/KV 容量准入，并记录请求到达→首 ID；本轮未实现多会话或验证功耗。

## 回归与复现

独立比对 4 种主要模式，30/229 ID，FP32 KV 各 8 步、INT8 KV 各 3 步，全部输出 ID、NPU tile 调用数和每步完整 FP32 logits 文件 SHA-256 一致。带 dump 的性能不入表。[原始数据与汇总](../results/serving-budget-dec07/) · [独立计时及数值检查](../tools/serving_budget_board.py) · [合成共载](../tools/serving_budget_colocate.py) · [时空图与重叠分析](../tools/serving_budget_trace.py) · [命令记录](serving-budget-commands.md)。

VM 与板端均在各自项目的 research/serving-budget-dec07；Windows ELF 在本工作树 research/direct-matmul-dec06/cpp/build-local/budget-run。没有覆盖原部署。
