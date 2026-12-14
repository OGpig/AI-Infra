"""Plot one real, median-TPOT long run per route; no cross-run averaging."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from summary import measure, read


LABELS = {"custom": "自研 INT8 基线", "m64": "自研 INT8 M64/M1",
          "rk8": "RKLLM W8A8", "fp16": "RKLLM FP16"}
PHASES = {"加载与初始化": "#eef2f6", "预填充至首 token": "#ffefd2", "后续解码": "#dcf2ed"}
NPU = ["#b34813", "#244cab"]


def main(folder):
    records = read(folder / "comparison.jsonl")
    runs = []
    for route in LABELS:
        group = [r for r in records if r["name"] == route and r["case"] == "long"]
        assert len(group) == 3 and len({tuple(r["ids"]) for r in group}) == 1
        runs.append(sorted(group, key=lambda r: measure(r)["tpot"])[1])
    assert len({(r["n"], len(r["ids"])) for r in runs}) == 1

    available = {f.name for f in fontManager.ttflist}
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "PingFang SC"]
    font = next((name for name in fonts if name in available), None)
    if not font:
        raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK SC to render Chinese labels.")
    plt.rcParams.update({"font.family": font,
                         "axes.unicode_minus": False, "font.size": 10,
                         "text.color": "#263445", "axes.labelcolor": "#263445"})
    fig, axes = plt.subplots(3, 4, sharex=True, sharey="row", figsize=(16, 7.4))
    fig.subplots_adjust(left=.075, right=.985, top=.756, bottom=.166, wspace=.08, hspace=.18)
    duration = max((r["marks"][-1][1]-r["marks"][0][1])/1e9 for r in runs)
    for col, row in enumerate(runs):
        marks = row["marks"]
        start = marks[0][1]
        t = np.array([(m[1]-start)/1e9 for m in marks])
        cpu = np.diff([m[2] for m in marks]) / (np.diff(t)*1000)
        samples = np.array([s for s in row["samples"] if start <= s[0] <= marks[-1][1]])
        x = (samples[:, 0]-start)/1e9
        ax, npu, rss = axes[:, col]
        for part in (ax, npu, rss):
            for a,b,color in zip(t[:3], [t[1],t[2],t[-1]], PHASES.values()):
                part.axvspan(a, b, color=color, lw=0, zorder=-3)
            for edge in t[1:3]:
                part.axvline(edge, color="#657183", lw=.8, ls=":")
            part.spines[:].set_visible(False)
            part.tick_params(length=0, pad=6, colors="#536274")
            part.grid(axis="y", alpha=.22)
        ax.stairs(cpu, t, baseline=None, color="#145e54", linewidth=1.7)
        for i, color in enumerate(NPU):
            npu.step(x, samples[:, 3+i], where="post", color=color, lw=1.8, ls="--" if i else "-")
        rss.plot(x, samples[:, 1]/1024, lw=1.8, color="#6c4696")
        ax.set_title(LABELS[row["name"]], fontsize=13, weight="bold", pad=26)
        ax.text(.5, 1.044, f"第 {row['trial']+1} 轮  |  TPOT {measure(row)['tpot']:.1f} ms/token",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="#536274")
    axes[0,0].set_ylabel("进程 CPU（核当量）")
    axes[1,0].set(ylabel="NPU 负载（%）", ylim=(-4,104), yticks=[0,25,50,75,100])
    axes[2,0].set(ylabel="进程 RSS（MiB）", ylim=(-50,1750), yticks=[0,400,800,1200,1600])
    axes[0,0].set_ylim(bottom=0)
    axes[0,0].set_xlim(0, np.ceil(duration))
    fig.text(.075,.935, f"RK3576  |  {runs[0]['n']} 个输入 token、{len(runs[0]['ids'])} 个输出 token 的资源时间线",
             fontsize=17, weight="bold")
    legend = [Patch(facecolor=color,label=name) for name,color in PHASES.items()]
    legend += [Line2D([0],[0],color=color,ls="--" if i else "-",lw=2,label=f"NPU {i}")
               for i,color in enumerate(NPU)]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.067,.917), ncol=5, frameon=False)
    fig.text(.53,.096, "自 main() 起的时间（秒）", ha="center")
    fig.text(.075,.054,"各列取三轮中 TPOT 居中的实际请求。CPU 按相邻标记计算区间平均值，加载和预填充各只有一个区间。", fontsize=9.5)
    fig.text(.075,.022,"RSS 与 NPU 约每 25 ms 采样。NPU 为整机驱动滑窗读数，可能跨阶段滞后，不是逐算子硬件追踪；白色区域为请求结束后。", fontsize=9.5)
    fig.savefig(folder / "timeline.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/int8-dec14"))
    main(parser.parse_args().folder)
