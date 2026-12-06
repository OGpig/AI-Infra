# results/

实测指标归档。**JSON / Markdown 入库**，日志类（`*.log`）不入库。

## 文件命名

```
<exp-id>_<metric>.json      例: exp-20261206-smoke_latency.json
<exp-id>_report.md          例: exp-20261206-smoke_report.md
```

## 指标 JSON 建议结构

```json
{
  "exp_id": "exp-20261206-smoke",
  "date": "2026-12-06",
  "board": "TL3576-MiniEVM / RK3576",
  "model": "n/a",
  "precision": "n/a",
  "runs": 100,
  "metrics": {
    "latency_ms_mean": 179.5,
    "latency_ms_p50": 0,
    "latency_ms_p99": 0,
    "throughput_fps": 0,
    "npu_util_pct": 0
  },
  "notes": "hello_env CPU 计时循环，非推理指标，仅作链路基线"
}
```

## 当前记录

| exp-id | 日期 | 内容 | 结论 |
|---|---|---|---|
| exp-20261206-smoke | 2026-12-06 | 三端链路冒烟测试 | 通过，20 M 次循环 179.5 ms（CPU 基线，非推理） |
| exp-20261206-qwen05b | 2026-12-06 | Qwen2.5-0.5B 三档量化 + 板端推理 | W4A16 587 MiB / 17.3 tok/s；FP16 余量仅 40 MiB |

## 归档流程

```bash
# [WIN] 从板端拉回 results/ 与 logs/
bash scripts/sync/fetch_results.sh
```
