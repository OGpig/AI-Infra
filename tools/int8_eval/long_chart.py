"""Plot the results of long_report.py. No third-party Python packages."""
import csv
from html import escape
from pathlib import Path

ROOT=Path("results/long-context")
def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

ink="#122c45"
dim="#48637b"
blue="#aaccdf"
teal="#087769"
amber="#b15324"
s=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="680" viewBox="0 0 980 680">',
   '<rect width="980" height="680" fill="#fff"/>',
   '<g font-family="Arial,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']

def text(x,y,t,size=16,c=ink,weight=400,anchor="start"):
    s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(t))}</text>')

def rect(x,y,w,h,c):
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

text(26,38,"长上下文下，每生成一个 token 要等多久？",25,ink,700)
text(26,68,"RK3576   /   Qwen2.5-0.5B   /   单请求 W8A8，FP32 分页 KV，双线程注意力，无后台读压测",16,dim)
m=[r for r in rows("model") if r["load"]=="idle"]
rect(27,92,15,15,teal)
text(50,105,"注意力计算与读取",15)
rect(218,92,15,15,blue)
text(241,105,"其余时间",15)
for x,t in [(690,"注意力 ms"),(817,"总计 ms"),(941,"占比")]:
    text(x,105,t,15,dim,anchor="end")
factor=462/max(float(r["step_ms"]) for r in m)
for i,r in enumerate(m):
    y=134+i*34
    total,att=float(r["step_ms"]),float(r["att_ms"])
    text(92,y+6,f'{int(r["length"]):,}',17,ink,600,"end")
    rect(113,y-10,att*factor,20,teal)
    rect(113+att*factor,y-10,(total-att)*factor,20,blue)
    text(690,y+6,f"{att:.2f}",17,teal,600,"end")
    text(817,y+6,f"{total:.2f}",17,ink,600,"end")
    text(941,y+6,f"{100*att/total:.1f}%",17,ink,400,"end")

rect(26,404,926,1,blue)
text(26,439,"同样的七个查询头，重复读取 KV 的代价有多大？",22,ink,700)
text(26,467,"独立内核实验   /   32,768 个历史位置，双线程。前两栏为耗时倍数，最后一栏为无干扰时的耗时。",15,dim)
e=[r for r in rows("reuse") if r["length"]=="32768"]
def time(p,view="full",load="idle"):
    return float(next(r["ms"] for r in e if r["passes"]==str(p) and r["view"]==view and r["load"]==load))
for i,label in enumerate(["全量读 / 循环读热页","流式干扰 / 热缓存干扰","全量读耗时（ms）"]):
    x=26+320*i
    text(x,501,label,16,ink,600)
    vals=[(time(p)/time(p,"hot16"),time(p,load="stream8m")/time(p,load="hot4k"),time(p))[i] for p in (7,1)]
    scale=135/max(vals)
    for j,(name,value) in enumerate(zip(["分读七次","共享一次"],vals)):
        y=536+45*j
        text(x,y+5,name,15,dim)
        rect(x+80,y-8,value*scale,16,teal if j else amber)
        text(x+285,y+5,f"{value:.2f}"+("×" if i!=2 else ""),16,ink,600,"end")
    if i!=2:
        rect(x+80+scale,518,1,85,"#608097")
text(26,648,"上图为全模型三轮中位数。下图为四层注意力内核五轮中位数，计算相同七个查询头。灰线为 1.00×。",15,dim)
s.append("</g></svg>")
(ROOT/"memory.svg").write_text("\n".join(s)+"\n",encoding="utf8")
