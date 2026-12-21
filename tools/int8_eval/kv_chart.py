"""Render the single-thread decode breakdown from kv_report.py's summary."""
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape


def main():
    root = Path("results/kv-ablate")
    with (root / "summary.csv").open(encoding="utf-8", newline="") as f:
        data = {(r["suite"], r["mode"]): r for r in csv.DictReader(f)
                if r["attention_threads"] == "1"}
    rows = []
    for suite, length in [("short", 103), ("long", 999)]:
        for mode, label in [("legacy", "原版"), ("gqa+neon+head", "组合优化")]:
            r = data[suite, mode]
            total, attn = float(r["tpot_ms"]), float(r["dec_attn_ms"])
            if int(r["runs"]) != 3 or not 0 <= attn <= total:
                raise ValueError(f"Unexpected measurement for {suite}/{mode}")
            rows.append((length, label, attn, total))

    ink, muted, teal, blue = "#122940", "#435a71", "#087965", "#adcae7"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="410" '
           'viewBox="0 0 900 410" role="img" aria-labelledby="title desc">',
           '<title id="title">RK3576 每个后续 token 的解码耗时</title>',
           '<desc id="desc">单线程注意力。横向堆叠条形图比较原版与组合优化的注意力和其余耗时。</desc>',
           '<rect width="900" height="410" fill="white"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(x, y, s, size=16, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def rect(x, y, width, height, fill):
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" '
                   f'height="{height}" fill="{fill}"/>')

    text(24, 36, "解码每个后续 token 用了多久？", 24, weight=700)
    text(24, 67, "RK3576  ·  Qwen2.5-0.5B  ·  单线程注意力  ·  三轮中位数", 16, muted)
    for x, color, label in [(627, teal, "注意力"), (729, blue, "其余耗时")]:
        rect(x, 53, 16, 16, color)
        text(x+23, 67, label)

    text(24, 109, "输入长度", 15, muted)
    text(119, 109, "实现", 15, muted)
    text(209, 109, "每个 token 的总耗时（ms）", 15, muted)
    for x, name in [(707, "注意力"), (786, "其余"), (870, "总计")]:
        text(x, 109, name, 15, muted, anchor="end")
    origin, width = 209, 412
    step = max(1, math.ceil(max(r[3] for r in rows) / 20)) * 5
    scale = width / (4 * step)
    for i in range(5):
        x = origin + i * width / 4
        rect(x, 124, 1, 194, "#dce5ed")
        text(x, 338, i * step, 14, muted, anchor="middle")
    rect(24, 218, 852, 1, "#dce5ed")
    for i, (length, label, attn, total) in enumerate(rows):
        y = (146, 190, 247, 291)[i]
        if i % 2 == 0:
            text(24, y+28, f"{length} token", 16, weight=700)
        text(119, y+6, label)
        rect(origin, y-12, attn*scale, 24, teal)
        rect(origin+attn*scale, y-12, (total-attn)*scale, 24, blue)
        for x, value, color in [(707, attn, teal), (786, total-attn, muted), (870, total, ink)]:
            text(x, y+6, f"{value:.2f}", 17, color, 700 if x == 870 else 400, "end")
    text(24, 369, "组合优化启用 GQA 分组复用、NEON 和按头存储。各列单位均为毫秒。", 15, muted)
    text(24, 393, "其余耗时取每步总耗时中位数减去注意力耗时中位数，图中数值保留两位小数。", 15, muted)
    svg.append("</g></svg>")
    (root / "decode.svg").write_text("\n".join(svg)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
