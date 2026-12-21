"""Draw the second RK3576 staggered-arrival run on a shared time axis."""
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path("results/serving-lab")
PANELS = (
    ("sweep", "每个待处理请求都做一块预填充", "#2361a6"),
    ("fair", "每轮最多做一块预填充", "#087766"),
    ("strict", "有请求在解码时暂停预填充", "#805196"),
)


def main():
    with (ROOT / "arrival32.jsonl").open(encoding="utf8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    samples = [r for r in records if r["rep"] == 1 and r["mode"] in {p[0] for p in PANELS}]
    data = {r["mode"]: r for r in samples}
    if len(samples) != 3 or len(data) != 3:
        raise ValueError("Expected one record per scheduling policy in round two")
    axis_end = math.ceil(max(r["ms"] for r in samples) / 1000)
    left, right = 112, 936
    navy, dim, warm = "#132d48", "#466078", "#b75308"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="858" '
           'viewBox="0 0 1090 858" role="img" aria-labelledby="title desc">',
           '<title id="title">六个请求错峰到达时的输出时间线</title>',
           '<desc id="desc">横坐标为距实验开始的秒数。橙色菱形为请求到达，实心圆为首次输出，短竖线为后续输出。</desc>',
           '<rect width="1090" height="858" fill="white"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def x(ms):
        return left + (right-left) * ms / (axis_end * 1000)

    def text(x0, y, label, size=15, color=navy, weight=400, anchor="start"):
        svg.append(f'<text x="{x0:.2f}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def arrival(cx, cy):
        svg.append(f'<path d="M{cx:.2f} {cy-5}l5 5-5 5-5-5Z" fill="{warm}"/>')

    def first(cx, cy, color):
        svg.append(f'<circle cx="{cx:.2f}" cy="{cy}" r="5.5" fill="{color}"/>')

    text(26, 35, "六个请求错峰到达后，用户何时看到输出？", 24, weight=700)
    text(26, 65, "RK3576  ·  第二轮实测  ·  每块最多 32 个 token  ·  解码最多合并 4 行", 15, dim)
    arrival(684, 59)
    text(697, 65, "请求到达")
    first(803, 59, navy)
    text(816, 65, "首个 token")
    line(931, 53, 931, 65, navy, 2)
    text(945, 65, "后续 token")
    for j, (mode, title, color) in enumerate(PANELS):
        row = data[mode]
        if len(row["requests"]) != 6:
            raise ValueError("Expected six requests")
        top = 87 + 245 * j
        svg.append(f'<rect x="16" y="{top}" width="1058" height="34" rx="5" fill="#f0f5f9"/>')
        text(28, top+23, title, 17, color, 700)
        text(910, top+23, f'整批用时 {row["ms"]/1000:.2f} 秒', 15, dim, anchor="end")
        text(1053, top+23, "首响（ms）", 15, dim, anchor="end")
        for s in range(axis_end + 1):
            tick = x(1000*s)
            line(tick, top+40, tick, top+206, "#dce6ed")
            text(tick, top+226, f"{s} s", 14, dim, anchor="middle")
        for i, request in enumerate(row["requests"]):
            y = top+53 + 28*i
            start, marks = request["arrival"], request["marks"]
            text(29, y+5, f"请求 {i+1}", 15)
            line(x(start), y, x(marks[0]), y, "#edcaa4", 2)
            line(x(marks[0]), y, x(marks[-1]), y, "#c5d4df", 2)
            arrival(x(start), y)
            first(x(marks[0]), y, color)
            for mark in marks[1:]:
                line(x(mark), y-6, x(mark), y+6, color, 2.3)
            text(1042, y+5, round(marks[0]-start), 16, navy, 500, "end")
    text(26, 840, "横轴从整批开始计时。右列按每个请求的到达时刻计算首次响应延迟，包含排队时间。", 15, dim)
    svg.append("</g></svg>")
    (ROOT / "timeline.svg").write_text("\n".join(svg)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
