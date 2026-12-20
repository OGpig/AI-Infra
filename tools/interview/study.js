"use strict";
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const {chapters,qs,bench,policies,primers,practice,links} = JSON.parse($("#content").textContent);
const lookup = new Map(qs.map(t=>[t.id,t]));
const difficulty = ["全部","基础","进阶","深入"];
const collections = [
 ["all","全部题目","Library"],["path","端侧面试串讲","Workflow"],["focus","项目重点","Target"],
 ["saved","我的收藏","Bookmark"],["review","待复习","RotateCcw"]
];
const stages=[
 ["从输入到首个 token","project-1 llm-1 project-3 llm-6 project-4 project-6"],
 ["推导张量形状和访存","ops-2 ops-1 ops-10 ops-12 ops-13 ops-22"],
 ["从 INT8 算到 C++ 实现","quant-2 code-3 quant-12 code-8 quant-13 ops-28"],
 ["诊断 CPU 与 NPU 瓶颈","linux-1 project-8 project-10 project-11 linux-5 project-12"],
 ["解释实测与质量取舍","project-14 project-16 project-17 project-19 project-22 project-23"]
];
const pathSteps = new Map(stages.flatMap(([name,ids],i)=>ids.split(" ").map(id=>[id,`第 ${i+1} 站 · ${name}`])));
const names = new Map([...chapters,...collections,["done","已掌握"]]);
const esc = x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const rich = s=>esc(s).replace(/`([^`]+)`/g,"<code>$1</code>");
const icon = name=>`<svg class="ico" aria-hidden="true"><use href="#i-${name}"></use></svg>`;
const pad = n=>String(n).padStart(2,"0");
const on = active=>active ? 'class="on" aria-pressed="true"' : 'aria-pressed="false"';
const action = (name,txt,attrs="")=>`<button data-do="${name}" ${attrs}>${txt}</button>`;
$$("[data-i]").forEach(el=>el.innerHTML=icon(el.dataset.i));
let stored={}, noticeTimer;
const key="ai-infra-study.v1";
try { stored=JSON.parse(localStorage.getItem(key))||{}; } catch {}
const marks={};
for (const group of ["saved","review","done"]) {
 marks[group]=new Set(Array.isArray(stored[group])?stored[group].filter(id=>lookup.has(id)):[]);
}
let dark=!!stored.dark;
function toast(msg){
 clearTimeout(noticeTimer);
 $("#notify").textContent=msg;
 $("#notify").style.display="block";
 noticeTimer=setTimeout(()=>$("#notify").style.display="",2000);
}
function save(){
 try {
   localStorage.setItem(key,JSON.stringify({dark,...Object.fromEntries(Object.entries(marks).map(([k,v])=>[k,[...v]]))}));
 } catch { toast("浏览器未开放本地存储，本次进度仅在当前页面有效"); }
}
function theme(){
 document.documentElement.dataset.theme=dark?"dark":"light";
 $("#theme").innerHTML=icon(dark?"Sun":"Moon");
}
theme();
let topic="ops", level=0, current, list=[], test=false, revealed=false, answered=false;
function getItems(k){
 if(k==="path")return [...pathSteps.keys()].map(id=>lookup.get(id));
 if(k==="all")return qs;
 if(k==="focus")return qs.filter(t=>t.focus);
 if(marks[k])return qs.filter(t=>marks[k].has(t.id));
 return qs.filter(t=>t.ch===k);
}
function closeDrawer(){delete document.body.dataset.drawer}
function adjust(container,selector){
 const el=container.querySelector(selector);
 if(!el)return;
 const r=el.getBoundingClientRect(),box=container.getBoundingClientRect();
 if(r.bottom>box.bottom||r.top<box.top)container.scrollTop+=r.top-box.top-12;
}
function navigation(){
 const entry=([id,title,i])=>action("topic",icon(i)+title+"<small>"+getItems(id).length+"</small>",`data-key="${id}" ${on(topic===id)}`);
 $("#primary").innerHTML=collections.map(entry).join("");
 $("#chapters").innerHTML=chapters.map(entry).join("");
 $("#total").textContent=chapters.length+" 章";
 $("#progress").innerHTML=action("topic",icon("CircleCheck")+"已掌握<small>"+marks.done.size+" / "+qs.length+"</small>",`data-key="done" ${on(topic==="done")}`)
  +`<div class="track"><div style="width:${100*marks.done.size/qs.length}%"></div></div>`;
 $("#listTitle").textContent=names.get(topic);
 $("#amount").textContent=list.length+" 题";
 $("#levels").innerHTML=difficulty.map((label,i)=>action("level",label,`data-key="${i}" ${on(level===i)}`)).join("");
 $("#outline").innerHTML=list.map((t,i)=>action("select",
  `<span class="n">${marks.done.has(t.id)?icon("CircleCheck"):pad(i+1)}</span><span>${rich(t.q)}</span>`,
  `data-key="${t.id}" title="${esc(t.q)}" ${on(t===current)}`)).join("")||'<div class="blank">暂无匹配的题目</div>';
 adjust($("#outline"),".on");
 const pos=list.indexOf(current)+1;
 $("#crumb").innerHTML=`<span>${names.get(current?.ch||topic)}</span>${icon("ChevronRight")}${pad(pos)} / ${list.length}`;
 $(".shuffle").disabled=$(".print").disabled=!list.length;
 $$(".modes button").forEach((b,i)=>{
   b.classList.toggle("on",test===!!i);
   b.setAttribute("aria-pressed",test===!!i);
 });
}
function show(id,write=true,index=0){
 list=getItems(topic).filter(t=>!level||t.d===level);
 current=list.find(t=>t.id===id)||list[Math.min(index,list.length-1)];
 revealed=answered=false;
 closeDrawer();
 if(write) {
   const hash="#"+(current?.id||topic)+(topic===current?.ch&&!level?"":"/"+topic+"/"+level);
   if(location.hash!==hash)location.hash=hash;
 }
 render();
 window.scrollTo(0,0);
}
function route(){
 const [id,group,d]=location.hash.slice(1).split("/");
 topic=names.has(group)?group:lookup.get(id)?.ch||"ops";
 level=[1,2,3].includes(+d)?+d:0;
 if(current?.id===id&&list.length&&$("#listTitle").textContent===names.get(topic)&&
     $("#levels .on")?.dataset.key===String(level))return;
 show(id,false);
}
window.addEventListener("hashchange",route);
function figure(m=64){
 const one=m===1, r=one?0:2;
 function operand(cls,title,dims,height,width,active){
   const boxes=Array.from({length:height*width},(_,i)=>active(Math.floor(i/width),i%width)?'<s class="hot"></s>':'<s></s>');
   return `<div class="operand"><div aria-hidden="true" class="matrix ${cls} ${height===1?"single":""}" style="grid-template-columns:repeat(${width},1fr)">${boxes.join("")}</div><div>${title}<span class="dims">${dims}</span></div></div>`;
 }
 return `<div class="figureTitle"><b>${icon("Blocks")}QKV 投影</b><div class="switcher">${action("prefill","Prefill",on(!one))}${action("decode","Decode",on(one))}</div></div>
  <div class="mat" title="示意图中 A 的一行与 B 的一列做点积，得到 C 中的一个元素。格子数量仅示意。">
  ${operand("ma","激活 A",m+" × 896",one?1:6,10,i=>i===r)}
  <strong>×</strong>${operand("mb","权重 B","896 × 1152",10,12,(_,j)=>j===7)}
  <strong>=</strong>${operand("mc","输出 C",m+" × 1152",one?1:6,12,(i,j)=>i===r&&j===7)}</div>
  <div class="figureStats"><span>输入行数 <b>${m}</b></span><span>乘加次数 <b>${(m*896*1152).toLocaleString("en-US")}</b></span><span>每个权重参与 <b>${m} 次</b></span></div>`;
}
function calculator(kind){
 const kv=kind==="kv";
 const fields=kv?[["输入 token 数",103],["输出 token 数",24]]:[["输出 token 数",24],["首末 token 间隔 (ms)",1562.664],["同期进程 CPU 时间 (ms)",1106.795]];
 return `<figure><div class="figureTitle"><b>${icon(kv?"MemoryStick":"Timer")}${kv?"FP32 KV 缓存估算":"解码速度与 CPU 占用"}</b></div><div class="calc" data-kind="${kind}">
  ${fields.map(([label,value],i)=>`<label>${label}<input type="number" min="${i===2?0:1}" step="${!kv&&i?"any":"1"}" value="${value}" required></label>`).join("")}
  <output aria-live="polite"></output></div></figure>`;
}
function compute(){
 const out=$(".calc output");
 if(!out)return;
 const fields=$$(".calc input");
 if(fields.some(x=>!x.validity.valid||x.valueAsNumber>1e10)){out.textContent="请检查输入范围和整数位数";return;}
 const [a,b,c]=fields.map(x=>x.valueAsNumber);
 if(c===undefined){
   const count=a+b-1;
   out.textContent=`${count} 个位置 × 24 KiB ≈ ${(count*24/1024).toFixed(2)} MiB${count>32768?"，已超出本例的 32768 个位置":""}`;
 }else out.textContent=a<2?"缺少相邻 token，不能计算 TPOT":`${(b/(a-1)).toFixed(2)} ms/token · ${(1000*(a-1)/b).toFixed(2)} tok/s · ${(c/b).toFixed(3)} 个 CPU 核当量`;
}
function experimentTable(mixed){
 const headings=mixed?["量化配置","中文 PPL","合并 PPL","就绪首词 ms","TPOT ms"]:["部署配置","启动首词 s","就绪首词 ms","TPOT ms","峰值 MiB","解码 CPU 核"];
 const foot=mixed?"共享 HF 输出头。中文 593 个目标，合并 1868 个目标。质量数据来自同一批文本，时延来自混合量化对照。":"峰值为进程 RSS。解码 CPU 按核当量统计。启动从父进程创建子进程前计时。";
 return `<figure class="results"><div class="figureTitle"><b>${icon("ChartNoAxesColumn")}${mixed?"量化策略对照":"推理配置对照"}</b></div><div tabindex="0"><table>
 <thead><tr>${headings.map(h=>"<th>"+h+"</th>").join("")}</tr></thead>
 <tbody>${(mixed?policies:bench).map(r=>"<tr>"+r.map(c=>"<td>"+esc(c)+"</td>").join("")+"</tr>").join("")}</tbody>
 </table></div><figcaption>RK3576 · 103 入 24 出 · 各列耗时取三轮中位数。${foot}</figcaption></figure>`;
}
function media(t){
 if(t.id==="ops-1")return '<figure id="gemm">'+figure()+'</figure>';
 if(t.id==="project-17"||t.id==="project-23")return experimentTable(t.id==="project-23");
 if(t.id==="project-6")return calculator("kv");
 if(t.id==="project-14")return calculator("time");
 if(t.id==="project-16")return action("zoom",'<img src="@timeline.png" alt="RK3576 实测的 CPU 和 NPU 负载时间线">','class="media" title="点击放大"');
 if(t.id==="project-21")return action("zoom",'<img src="@policies.png" alt="24 层投影组的混合 INT8 策略">','class="media" title="点击放大"');
 return "";
}
const repo="https://github.com/OGpig/AI-Infra/blob/31655cf62aca521f766f42fff8b15b993322bdc1/";
const sources={
 ops:[["矩阵乘优化笔记","https://github.com/flame/how-to-optimize-gemm"],["项目后端",repo+"src/cpp/npu/backend.hpp"]],
 llm:[["Qwen2.5 模型配置","https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json"],["FlashAttention 论文","https://arxiv.org/abs/2205.14135"]],
 quant:[["量化实现",repo+"src/cpp/base/quant.hpp"],["GPTQ","https://arxiv.org/abs/2210.17323"],["AWQ","https://arxiv.org/abs/2306.00978"],["SmoothQuant","https://arxiv.org/abs/2211.10438"]],
 gpu:[["CUDA 编程指南","https://docs.nvidia.com/cuda/cuda-c-programming-guide/"],["Triton 教程","https://triton-lang.org/main/getting-started/tutorials/index.html"]],
 compiler:[["ONNX 算子规范","https://onnx.ai/onnx/operators/"],["MLIR 文档","https://mlir.llvm.org/docs/"]],
 cpp:[["C++ Core Guidelines","https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines"],["cppreference","https://en.cppreference.com/w/cpp/"]],
 arch:[["体系结构与性能","https://www.agner.org/optimize/"],["Roofline 模型","https://doi.org/10.1145/1498765.1498785"]],
 os:[["OSTEP 在线教材","https://pages.cs.wisc.edu/~remzi/OSTEP/"],["Linux 手册","https://man7.org/linux/man-pages/"]],
 linux:[["perf 案例","https://www.brendangregg.com/perf.html"],["Linux 追踪文档","https://docs.kernel.org/trace/index.html"]],
 net:[["TCP 规范","https://www.rfc-editor.org/rfc/rfc9293.html"],["NCCL 文档","https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/"]],
 ai:[["动手学深度学习","https://zh.d2l.ai/"],["PyTorch 教程","https://docs.pytorch.org/tutorials/"]],
 serve:[["PagedAttention 论文","https://arxiv.org/abs/2309.06180"],["vLLM 文档","https://docs.vllm.ai/en/latest/"]],
 code:[["C++ 标准库参考","https://en.cppreference.com/w/cpp/"],["Qwen 前向",repo+"src/cpp/model/qwen.hpp"]]
};
function refs(t){
 const links=sources[t.ch]||[
   ["推理复盘",repo+"docs/hf-cpu-to-int8-retrospective.md"],
   ["W8A8 对照实验",repo+"docs/int8-eval-dec14.md"],
   [t.num>=21?"混合量化":"非对称量化",repo+"docs/int8-"+(t.num>=21?"mixed":"affine")+".md"]
 ];
 return '<div class="ref">'+links.map(([name,url])=>`<a target="_blank" rel="noopener noreferrer" href="${url}">${name}${icon("ArrowUpRight")}</a>`).join("")+"</div>";
}
function example(t,print=false){
 if(!practice[t.id])return "";
 const labels=["先看场景","一步步推导","怎样验证"];
 return '<div class="walk">'+practice[t.id].map((x,i)=>`<h3>${labels[i]}</h3><p>${rich(x)}</p>`).join("")+
  (print?"":`<a href="qwen-cpp-scheduling.html#${links[t.id]}">对照 C++ 调度源码 ${icon("ArrowRight")}</a>`)+"</div>";
}
function intro(t){
 const [title,...paragraphs]=primers[t.ch];
 return `<details class="intro"><summary>本章导读　${rich(title)}</summary>${paragraphs.map(x=>"<p>"+rich(x)+"</p>").join("")}</details>`;
}
function body(t){
 if(test&&!revealed)return `<div class="blank">${icon("EyeOff")}<p>先试着用自己的话回答，再对照关键点。</p>${action("reveal","查看参考回答",'class="cta"')}</div>`;
 const code=t.code?`<figure><div class="codeHead">C++17 · 参考实现${action("copy",icon("Copy")+"复制代码")}</div><pre tabindex="0">${esc(t.code)}</pre></figure>`:"";
 return `${intro(t)}<h2>${icon("BookOpen")}参考回答</h2><p>${rich(t.a)}</p>${media(t)}${example(t)}${code}
  <h2>${icon("Lightbulb")}深入理解</h2><p>${rich(t.deep)}</p>
  <div class="follow"><h2>${icon("MessageCircle")}面试官追问</h2><strong>${rich(t.follow)}</strong>
  ${test&&!answered?action("reply","查看追问答案"+icon("ChevronDown")):"<p>"+rich(t.reply)+"</p>"}</div>
  ${refs(t)}`;
}
function render(){
 navigation();
 const t=current;
 document.title=(t?t.q+" · ":"")+"AI Infra 面试手册";
 if(!t){
   $("#article").innerHTML=`<div class="blank">${icon("BookMarked")}<p>${level?"当前难度下没有题目":({review:"在题目下方标记「待复习」，就能在这里集中练习。",saved:"点击题目右上角的书签，即可收藏。",done:"在题目下方点击「已掌握」，记录学习进度。"})[topic]||"暂无题目"}</p>
    ${level?action("level","查看全部难度",'class="cta" data-key="0"'):action("home","开始学习",'class="cta"')}</div>`;
   $("#bottom").innerHTML="";
   return;
 }
 const fav=marks.saved.has(t.id), label=fav?"取消收藏":"收藏";
 $("#article").innerHTML=(topic==="path"?'<div class="stage">'+pathSteps.get(t.id)+'</div>':"")+`<div class="meta"><b>Q${pad(t.num)}</b><span class="f${t.d}">${difficulty[t.d]}</span>
   ${t.focus?'<span class="focus">'+icon("Star")+'项目重点</span>':""}
   ${action("saved",icon("Bookmark"),`class="square ${fav?"starred":""}" aria-pressed="${fav}" title="${label}" aria-label="${label}"`)}</div>
   <h1>${rich(t.q)}</h1>${body(t)}`;
 const pos=list.indexOf(t);
 $("#bottom").innerHTML=action("prev",icon("ArrowLeft")+"上一题",pos===0?"disabled":"")
   +'<div class="ratings">'+action("review",icon("RotateCcw")+"待复习",on(marks.review.has(t.id)))
   +action("done",icon("Check")+"已掌握",on(marks.done.has(t.id)))+"</div>"
   +action("next","下一题"+icon("ArrowRight"),'class="cta"'+(pos+1===list.length?" disabled":""));
 compute();
}
function mark(k){
 const id=current.id,set=marks[k];
 if(set.has(id))set.delete(id);
 else{
   set.add(id);
   if(k==="review")marks.done.delete(id);
   if(k==="done")marks.review.delete(id);
 }
 if(marks[topic]&&!marks[topic].has(id))show(null,true,list.indexOf(current));
 else {
   const matrix=$("#gemm")?.innerHTML,values=$$(".calc input").map(i=>i.value);
   render();
   if(matrix)$("#gemm").innerHTML=matrix;
   $$(".calc input").forEach((e,i)=>e.value=values[i]);
   compute();
 }
 toast((set.has(id)?"已标记为":"已移出")+names.get(k));
 save();
}
const indexData=qs.map(t=>({t,title:t.q.toLowerCase(),text:[names.get(t.ch),t.q,t.a,t.deep,t.follow,t.reply,t.code,...(practice[t.id]||[]),...(t.num===1?primers[t.ch]:[])].join(" ").toLowerCase()}));
let cursor=0;
function results(){
 const terms=$("#query").value.toLowerCase().trim().split(/\s+/);
 const hits=indexData.filter(e=>terms.every(k=>e.text.includes(k))).sort((a,b)=>
  terms.filter(k=>b.title.includes(k)).length-terms.filter(k=>a.title.includes(k)).length);
 cursor=0;
 $("#matches").innerHTML=hits.map(({t},i)=>action("hit",`<small>${names.get(t.ch)} · Q${pad(t.num)} · ${difficulty[t.d]}</small><span>${rich(t.q)}</span>`,`data-key="${t.id}" ${i===0?'class="on"':""}`)).join("")||'<div class="blank">没有匹配项，试试「量化」或「KV」</div>';
 $("#matches").scrollTop=0;
}
$("#query").addEventListener("input",results);
$("#query").addEventListener("keydown",e=>{
 const items=$$("#matches button");
 if(!items.length||e.isComposing)return;
 if(e.key==="Enter"){items[cursor].click();return;}
 if(!["ArrowUp","ArrowDown"].includes(e.key))return;
 e.preventDefault();
 items[cursor].classList.remove("on");
 cursor=(cursor+(e.key==="ArrowDown"?1:-1)+items.length)%items.length;
 items[cursor].classList.add("on");
 adjust($("#matches"),".on");
});
function printList(){
 const entries=list.length?list:qs;
 $("#printout").innerHTML=`<h1>AI Infra 面试手册 · ${list.length?names.get(topic):"全部题目"}</h1>`+entries.map(t=>
   `<section><h2>${names.get(t.ch)} · Q${pad(t.num)} · ${difficulty[t.d]}　${rich(t.q)}</h2><p>${rich(t.a)}</p>${t.code?"<pre>"+esc(t.code)+"</pre>":""}
   ${example(t,true)}<p>${rich(t.deep)}</p><p><b>追问　${rich(t.follow)}</b><br>${rich(t.reply)}</p></section>`).join("");
}
window.addEventListener("beforeprint",printList);
window.addEventListener("afterprint",()=>$("#printout").replaceChildren());
document.addEventListener("input",e=>{if(e.target.closest(".calc"))compute()});
document.addEventListener("keydown",e=>{
 if(e.key==="Escape")closeDrawer();
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){
   e.preventDefault();
   if(!$("dialog[open]"))$("#search").click();
 }
});
window.addEventListener("resize",()=>{if(innerWidth>1100||(innerWidth>840&&document.body.dataset.drawer==="left"))closeDrawer()});
document.addEventListener("click",async e=>{
 const b=e.target.closest("[data-do]");
 if(!b){if(e.target.tagName==="DIALOG")e.target.close();return;}
 e.preventDefault();
 const {do:cmd,key:k}=b.dataset;
 switch(cmd){
 case "home": topic="ops";level=0;test=false;show("ops-1");break;
 case "topic": topic=k;level=0;show();break;
 case "level": level=+k;show(current?.id);break;
 case "select": show(k);break;
 case "prev": case "next": show(list[list.indexOf(current)+(cmd==="prev"?-1:1)].id);break;
 case "reading": case "test": test=cmd==="test";revealed=answered=false;render();break;
 case "reveal": revealed=true;render();break;
 case "reply": answered=true;render();break;
 case "saved":case "done":case "review":mark(cmd);break;
 case "prefill":case "decode":$("#gemm").innerHTML=figure(cmd==="decode"?1:64);break;
 case "random":{
   const pool=list.length===1?list:list.filter(t=>t!==current);
   test=true;
   show(pool[Math.floor(Math.random()*pool.length)].id);
   break;
 }
 case "theme":dark=!dark;theme();save();break;
 case "search":closeDrawer();$("#query").value="";$("#finder").showModal();results();$("#query").focus();break;
 case "hit":$("#finder").close();topic=lookup.get(k).ch;level=0;show(k);break;
 case "print":printList();window.print();break;
 case "menu":document.body.dataset.drawer="left";adjust($("#left"),"button.on");break;
 case "list":
   if(innerWidth<=1100)document.body.dataset.drawer="right";
   adjust($("#outline"),".on");$("#outline .on")?.focus({preventScroll:true});break;
 case "close":closeDrawer();break;
 case "exit":b.closest("dialog").close();break;
 case "zoom":$("#zoom img").src=b.querySelector("img").src;$("#zoom").showModal();break;
 case "copy":
   try{await navigator.clipboard.writeText(current.code);toast("代码已复制");}
   catch{
     const sel=window.getSelection();sel.selectAllChildren($("#article pre"));
     toast("代码已选中，请手动复制");
   }
   break;
 }
});
route();
