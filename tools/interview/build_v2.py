from pathlib import Path
from html import escape
import re, sys
root=Path(__file__).resolve().parents[2]
docs=root/'docs'
out=docs/'ai-infra-interview-v2.html'
sys.path.insert(0,str(root/'build'/'fieldbook'/'lib'))
from markdown_it import MarkdownIt
md=MarkdownIt('commonmark',{'html':False}).enable('table')
files=[
 ('cpp','C++ 核心','ai-infra-interview-v2-cpp.md'),
 ('embedded','嵌入式系统','ai-infra-interview-v2-embedded.md'),
 ('linux','Linux 与系统','ai-infra-interview-v2-linux.md'),
 ('inference','模型推理与 AI Infra','ai-infra-interview-v2-inference.md')]
nav=[]; body=[]; total=0
def render(s):
 return md.render(s).replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
for key,label,fn in files:
 lines=(docs/fn).read_text(encoding='utf8').splitlines()
 starts=[i for i,x in enumerate(lines) if x.startswith('## ')]
 title=lines[0][2:].strip()
 nav.append('<details open><summary>'+escape(label)+' <small>'+str(len(starts))+' 题</small></summary>')
 body.append('<article id="c-'+key+'"><div class="eyebrow">'+escape(label)+'</div><h2>'+escape(title)+'</h2>')
 for j,start in enumerate(starts,1):
  end=starts[j] if j<len(starts) else len(lines)
  q=lines[start][3:].strip()
  qid=key+'-'+str(j)
  nav.append('<a href="#'+qid+'">'+escape(q)+'</a>')
  body.append('<section id="'+qid+'"><div class="qid">Q '+str(total+1).zfill(2)+'</div><h3>'+escape(q)+'</h3>'+render('\\n'.join(lines[start+1:end]))+'</section>')
  total+=1
 nav.append('</details>'); body.append('</article>')
css='''*{box-sizing:border-box} :root{--ink:#173437;--fg:#30484a;--muted:#607573;--teal:#00695d;--line:#d6e3df;--soft:#eff7f3;--rail:310px} body{margin:0;color:var(--fg);font:16px/1.85 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif} a{color:var(--teal)} #side{position:fixed;inset:0 auto 0 0;width:var(--rail);background:#f5f9f7;border-right:1px solid var(--line);display:flex;flex-direction:column} .brand{padding:24px;color:var(--ink);font-size:19px;font-weight:750;text-decoration:none}.brand small{display:block;color:var(--muted);font-size:13px;font-weight:400} #search{margin:0 16px 15px;padding:9px;border:1px solid var(--line);border-radius:8px} #nav{overflow:auto;padding:0 12px 20px} summary{padding:9px;cursor:pointer;font-weight:700;color:var(--ink)} summary small{float:right;color:var(--muted);font-weight:400} #nav a{display:block;padding:7px 8px 7px 18px;border-left:2px solid var(--line);color:var(--muted);text-decoration:none;font-size:13px;line-height:1.55} #nav a:hover{border-color:var(--teal);background:var(--soft);color:var(--teal)} #reader{margin-left:var(--rail)} .top{position:sticky;top:0;z-index:2;height:54px;background:#fffffff5;border-bottom:1px solid var(--line);display:flex;align-items:center;padding:0 4%;gap:12px}.top a{margin-right:auto;text-decoration:none;color:var(--muted)} button{font:inherit;border:1px solid var(--line);background:white;border-radius:6px;padding:4px 9px} main{max-width:1000px;width:88%;margin:auto}.hero{padding:60px 0 40px}.eyebrow,.qid{font:600 13px/1.5 Consolas,monospace;letter-spacing:.08em;color:var(--teal)} h1{font-size:54px;line-height:1.25;color:var(--ink);margin:10px 0} .hero p{color:var(--muted);font-size:18px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:25px 0}.cards a{padding:14px;border:1px solid var(--line);border-radius:8px;background:var(--soft);text-decoration:none;color:var(--ink)}.cards b{display:block;color:var(--teal);font-size:20px}.cards span{font-size:13px;color:var(--muted)} article{scroll-margin-top:68px;border-top:3px solid var(--ink);padding-top:30px;margin-top:20px} article h2{font-size:30px;color:var(--ink)} section{scroll-margin-top:68px;border-top:1px solid var(--line);padding:28px 0 38px} section h3{font-size:23px;color:var(--ink);line-height:1.45} h4{color:var(--teal);margin:23px 0 6px}.table{overflow:auto;border:1px solid var(--line);border-radius:8px}.table table{border-collapse:collapse;min-width:580px;width:100%;font-size:14px}.table th,.table td{padding:9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}.table th{background:#e5f2ed;color:var(--teal)} blockquote{padding:8px 16px;background:var(--soft);border-left:4px solid var(--teal)} code{background:var(--soft);color:var(--teal);padding:2px 4px;border-radius:3px} pre{background:#142f34;color:#eef8f4;overflow:auto;padding:15px;border-radius:8px;font-size:13px} footer{border-top:2px solid var(--line);padding:30px 0 80px;color:var(--muted)} @media(max-width:900px){#side{transform:translateX(-101%);z-index:5;width:min(88vw,320px)}body.menu #side{transform:none}#reader{margin-left:0}#open{display:block}} @media(min-width:901px){#open{display:none}} @media(max-width:600px){main{width:91%}.hero{padding:35px 0}.cards{grid-template-columns:repeat(2,1fr)}h1{font-size:36px}article h2{font-size:26px}section h3{font-size:20px}} @media print{#side,.top,.cards{display:none}#reader{margin:0}main{width:100%}article{break-before:page}}'''
js='''(()=>{const s=document.querySelector("#search"),sec=[...document.querySelectorAll("section")],links=[...document.querySelectorAll("#nav a")];document.querySelector("#open").onclick=()=>document.body.classList.toggle("menu");document.querySelector("#font").onclick=()=>document.body.classList.toggle("large");document.querySelector("#print").onclick=()=>print();s.oninput=()=>{const q=s.value.toLowerCase().trim().split(/\\s+/).filter(Boolean);sec.forEach(x=>x.hidden=!!q.length&&!q.every(y=>x.textContent.toLowerCase().includes(y)));links.forEach(a=>{const x=document.querySelector(a.getAttribute("href"));a.hidden=x&&x.hidden})};window.addEventListener("load",()=>{const x=location.hash&&document.querySelector(location.hash);if(x)setTimeout(()=>x.scrollIntoView(),50)});document.addEventListener("keydown",e=>{if(e.key==="/"&&!/input|textarea/i.test(e.target.tagName)){e.preventDefault();s.focus()}if(e.key==="Escape"){s.value="";s.oninput()}})})()'''
page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI Infra 岗位面经</title><style>'''+css+'''</style></head><body><aside id="side"><a class="brand" href="#top">AI INFRA<small>岗位面经 · 清晰回答版</small></a><input id="search" placeholder="搜索题目、概念、命令"><div id="nav">'''+''.join(nav)+'''</div></aside><div id="reader"><div class="top"><button id="open">☰ 目录</button><a href="#top">AI Infra 面试手册</a><button id="font">Aa</button><button id="print">打印</button></div><main id="top"><div class="hero"><div class="eyebrow">C++ · EMBEDDED · LINUX · INFERENCE</div><h1>AI Infra 岗位面经</h1><p>把常见八股放回真实推理工程中理解。每题先给清晰答案，再指出代码证据、实验方法和完成边界。</p><div class="cards"><a href="#c-cpp"><b>C++</b><span>对象、并发、性能</span></a><a href="#c-embedded"><b>嵌入式</b><span>ARM、DMA、驱动</span></a><a href="#c-linux"><b>Linux</b><span>进程、内存、网络</span></a><a href="#c-inference"><b>推理</b><span>量化、KV、NPU</span></a></div><p>共 '''+str(total)+''' 道主问题。推荐先读 C++ 和 Linux，再读模型推理。</p></div>'''+''.join(body)+'''<footer>项目数据来自 RK3576 固定环境。换芯片、模型或驱动后应重新测量。</footer></main></div><script>'''+js+'''</script></body></html>'''
out.write_text(page,encoding='utf8')
print('built',out,total,len(page.encode('utf8')))

\n