"""Draw the paired RK3576 summary. Run from the repository root with matplotlib."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch


MODES = {"resident": ("自研 · 原生 KV 常驻", "#00786F"), "rk8": ("RKLLM W8A8", "#6546AC")}
INK, NOTE = "#162D41", "#466076"
LATENCY = [
    ("ttft_ms", "就绪到首个 ID", "秒", 1000, 2),
    ("start_first_ms", "进程启动到首个 ID", "秒", 1000, 2),
    ("tpot_ms", "后续每个 token", "毫秒", 1, 2),
]
RESOURCES = [
    ("dec_cpu", "CPU 核当量", "核", 1, 2),
    ("dec_rss_mib", "RSS 采样峰值", "MiB", 1, 0),
    ("dec_npu0", "NPU 0", "%", 1, 1),
    ("dec_npu1", "NPU 1", "%", 1, 1),
]


def read_summary(path):
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["mode"] not in MODES:
                continue
            key = (int(row["length"]), row["mode"])
            if key in data:
                raise ValueError(f"Duplicate summary row {key}")
            data[key] = {}
            for field, _, _, divisor, _ in LATENCY + RESOURCES:
                value = float(row[field]) / divisor
                if not math.isfinite(value) or value < 0 or (field.startswith("dec_npu") and value > 100):
                    raise ValueError(f"Unexpected {field} for {key}")
                data[key][field] = value
    lengths = sorted({n for n, _ in data})
    if not lengths or len(data) != len(lengths) * len(MODES):
        raise ValueError("Expected one resident and one rk8 measurement per input length")
    return lengths, data


def render(dest, lengths, data, title, fields, footnote):
    peaks = {field: max(r[field] for r in data.values()) or 1 for field, *_ in fields}
    if "ttft_ms" in peaks:
        peaks["ttft_ms"] = peaks["start_first_ms"] = max(peaks["ttft_ms"], peaks["start_first_ms"])
    if "dec_npu0" in peaks:
        peaks["dec_npu0"] = peaks["dec_npu1"] = max(peaks["dec_npu0"], peaks["dec_npu1"])

    height = 2.22 + len(lengths) * .8
    fig = plt.figure(figsize=(13.2, height), facecolor="white")
    fig.text(.025, 1 - .39/height, title, size=19, color=INK, weight="bold")
    fig.text(.025, 1 - .75/height, "RK3576   /   Qwen2.5-0.5B-Instruct   /   各项取中位数",
             size=12, color=NOTE)
    handles = [Patch(facecolor=c, label=label) for label, c in MODES.values()]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.98, 1 - .47/height),
               frameon=False, labelcolor=INK, fontsize=12, ncol=2, handlelength=1.4)
    fig.text(.025, 1 - 1.28/height, "输入长度", size=12, color=NOTE)
    step = .88 / len(fields)
    for col, (field, label, unit, _, precision) in enumerate(fields):
        left = .102 + step * col
        fig.text(left, 1 - 1.28/height, f"{label}（{unit}）", size=13, color=INK, weight="bold")
        ax = fig.add_axes([left, .70/height, step - .018, .80*len(lengths)/height])
        ax.set_axis_off()
        ax.set_ylim(len(lengths) - .5, -.5)
        ax.set_xlim(0, 1)
        # Leave a fixed-width right margin for the values. All bars start at 0.
        span = 1 - .80 / (13.2 * (step - .018))
        for i, n in enumerate(lengths):
            if col == 0:
                ax.text((.025 - left) / (step - .018), i, str(n), color=INK, size=14,
                        va="center", weight="bold")
            ax.axhline(i - .5, color="#D8E2EC", lw=.8, clip_on=False)
            for (mode, (_, color)), dy in zip(MODES.items(), (-.205, .205)):
                value = data[n, mode][field]
                ax.barh(i + dy, span*value/peaks[field], height=.25, color=color)
                ax.text(1, i + dy, f"{value:.{precision}f}", ha="right", va="center",
                        fontsize=12, color=color, weight="bold")
    fig.text(.025, .22/height, footnote, color=NOTE, size=11)
    fig.savefig(dest, dpi=165, facecolor="white")
    plt.close(fig)


def gap_chart(root):
    rows = [json.loads(line) for line in (root / "pairs.jsonl").read_bytes().splitlines()]
    lengths = sorted({r["length"] for r in rows})[-3:]
    if len(lengths) != 3 or {r["steps"] for r in rows} != {24}:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.97, bottom=.23, top=.69, wspace=.12)
    fig.text(.025, .865, "不同历史长度下，生成每个 token 要等多久", size=19, color=INK, weight="bold")
    fig.legend(handles=[Patch(facecolor=c, label=s) for s, c in MODES.values()],
               loc="upper right", bbox_to_anchor=(.98, .95), ncol=2, frameon=False,
               fontsize=12, labelcolor=INK)
    for ax, length in zip(axes, lengths):
        ax.set_title(f"{length:,} 个输入 token", color=INK, fontsize=13, pad=10)
        ax.set_xticks([2, 6, 12, 18, 24])
        ax.set_xlim(1.5, 24.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=NOTE, pad=5)
        ax.grid(axis="y", color="#D8E2EC", linewidth=.7)
        for mode, (_, color) in MODES.items():
            curves = []
            for row in rows:
                if (row["length"], row["mode"]) == (length, mode):
                    marks = row["marks"][2:]
                    curves.append([(b[1]-a[1])/1e6 for a,b in zip(marks,marks[1:])])
            if len(curves) != 3 or any(len(c) != 23 for c in curves):
                raise ValueError("Need three complete 24-ID runs per route")
            x = range(2, 25)
            gaps = list(zip(*curves))
            ax.fill_between(x, list(map(min, gaps)), list(map(max, gaps)), color=color, alpha=.17)
            ax.plot(x, list(map(median, gaps)), color=color, linewidth=2, marker="o", markersize=3)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("相邻 ID 间隔（毫秒）", color=NOTE, labelpad=9)
    axes[1].set_xlabel("输出 token 序号", color=NOTE, labelpad=7)
    fig.text(.025, .032, "实线为同一位置三轮中位数，阴影为三轮范围。图中不含首 token 等待。", color=NOTE, size=11)
    fig.savefig(root / "gaps.png", dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/resident-vs-rk8"))
    root = parser.parse_args().directory
    lengths, data = read_summary(root / "summary.csv")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    families = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei")
    family = next((name for name in families if name in fonts), None)
    if not family:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC to render the labels")
    plt.rcParams["font.family"] = family
    if (root / "pairs.jsonl").exists():
        gap_chart(root)
    render(root / "latency.png", lengths, data, "首个 token 与后续解码延迟", LATENCY,
           "输入长度按 token 计。前两列使用相同刻度，后续延迟取首末 ID 间隔除以解码步数。")
    render(root / "resources.png", lengths, data, "解码阶段的资源占用", RESOURCES,
           "CPU 与 RSS 按进程统计。两列 NPU 使用相同刻度，数值来自整机驱动滑窗采样。")


if __name__ == "__main__":
    main()
