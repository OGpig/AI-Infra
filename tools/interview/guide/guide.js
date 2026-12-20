"use strict";
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const {groups,pages,src,trials,prompt:ids}=JSON.parse($("#data").textContent);
const esc=t=>String(t).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const rich=t=>esc(t).replace(/`([^`]+)`/g,"<code>$1</code>");
const pad=i=>String(i).padStart(2,"0");
let page,idx;
const tabs=(labels,k)=>'<div class="tabs">'+labels.map((l,i)=>`<button data-pick="${i}" aria-pressed="${i===k}">${l}</button>`).join("")+"</div>";
const strip=items=>'<div class="strip">'+items.map(([key,value])=>`<div>${key}<strong>${value}</strong></div>`).join("")+'</div>';
function flow(k){
 const [m,start]=[[64,0],[39,64],[1,103]][k],one=m===1;
 const a=one?1:64;
 return `<div class="label">一次前向 · 切换输入块</div>${tabs(["首块 · 64 行","尾块 · 39 行","解码 · 1 行"],k)}
 <div class="pipe">
 <div>输入位置<b>${one?"103":start+" – "+(start+m-1)}</b></div><i>→</i>
 <div>查表与归一化<b>${m} × 896</b></div><i>→</i>
 <div>QKV 有效输出<b>${m} × 1152</b></div><i>→</i>
 <div>每层 KV 长度<b>${start+m} 个位置</b></div>
 </div>
 <div class="sched">
 <b>CPU</b><div class="slot first">归一化</div><div class="slot wait">${one?"两路返回后汇合":"按顺序等待两路返回"}</div><div class="slot last">逐项相乘</div>
 <b>NPU 0</b><div class="slot g ${one?"duo":""}">gate · 两段</div>
 <b>NPU 1</b><div class="slot u ${one?"duo":""}">up · 两段</div>
 </div><small>单层前馈的依赖示意，横向表示先后关系。格子宽度不代表实测时长。</small>
 <p>${["64 行全部有效。每层先提交 gate 的两段，返回后再提交 up 的两段。CPU 注意力把 64 × 14 个查询分给 4 个逻辑分区。","仍用 M64 设备缓冲。CPU 写入并消费 39 行，剩下 25 行不参与后续结果。最后一行经过 24 层后交给词表头，选出 ID 16。","把 ID 16 喂回位置 103。主干使用 M1 的 A 和 C，沿用 M64 的 B。注意力只有一个分区，gate 与 up 可以由两路任务同时提交，等待两路后才计算 SiLU(gate) × up。"][k]}</p>
 <div class="foot">主干设备档位 M${a} · 有效行 ${m} / ${a} · ${["继续处理剩余 39 行","首个输出 ID 16","第二个输出 ID 13"][k]}</div>`;
}
function matrix(k){
 const X=[[2,1,-1],[1,0,2]], W=[[3,4,5],[-2,1,4]],r=k>>1,c=k%2;
 const dot=(i,j)=>X[i].reduce((s,x,d)=>s+x*W[j][d],0);
 const grid=(title,rows,hot)=>`<div>${title}${rows.map((row,i)=>'<div class="row '+(i===hot?"lit":"")+'">'+row.map(n=>"<span>"+n+"</span>").join("")+"</div>").join("")}</div>`;
 return `<div class="label">教学算例 · 点输出格看推导</div>
 <div class="matrix">${grid("输入 X",X,r)}${grid("原权重 W",W,c)}
 <div>输出 Y<div class="cells">${[0,1,2,3].map(i=>`<button data-pick="${i}" aria-pressed="${k===i}">${dot(i>>1,i%2)}</button>`).join("")}</div></div></div>
 <p>X 的第 ${r} 行和 W 的第 ${c} 行做点积。行列从 0 编号。</p>
 <div class="foot">Y[${r},${c}] = ${X[r].map((x,i)=>'('+x+' × '+W[c][i]+')').join(' + ')} = ${dot(r,c)}</div>`;
}
function trace(k){
 const t=trials[0],mark=t.marks[k+2],prev=t.marks[k+1],ms=(mark[1]-prev[1])/1e6;
 return `<div class="label">实测 · 第 1 轮的 24 个输出 ID</div><div class="tokens">${t.ids.map((id,i)=>`<button data-pick="${i}" aria-pressed="${i===k}"><small>${pad(i+1)}</small>${id}</button>`).join("")}</div>
 ${strip([["本次输入",k?"ID "+t.ids[k-1]:"103 个 ID"],["最后位置",102+k],[k?"本次间隔":"就绪首词",ms.toFixed(3)+" ms"],["输出 ID",t.ids[k]]])}
 <p>${k?"单行前向读到位置 "+(102+k):"两次 Prefill 已处理位置 0 到 102"}，有效 KV 共 ${103+k} 行。${k===23?"长度到达上限，停止。":"若继续生成，把 ID "+t.ids[k]+" 放在位置 "+(103+k)+"。"} </p><div class="foot">完整解码结果（截到 24 个 ID）<br>${esc(t.text)}</div>`;
}
function resources(k){
 const t=trials[k],m=t.marks.slice(1),base=m[0][1],end=m.at(-1)[1];
 const x=ns=>((ns-base)*600/(end-base)).toFixed(1);
 const rows=t.samples.filter(s=>s[0]>=base&&s[0]<=end);
 const cpu=m.slice(1).map((v,i)=>[(v[2]-m[i][2])*1e6/(v[1]-m[i][1]),m[i][1],v[1]]);
 const divider=x(m[1][1]);
 const line=(j,origin,scale)=>rows.map(r=>x(r[0])+","+(origin-60*r[j]/scale).toFixed(2)).join(" ");
 const maxMb=Math.ceil(Math.max(...rows.map(r=>r[1]/1024))/100)*100;
 const offset=rows.findIndex(s=>s[0]>=m[1][1]);
 return `<div class="signals" data-run="${k}">
 <b>同一时间轴上的资源读数</b>
 <div class="legend"><span>就绪 → 首个 ID</span><span>首个 ID → 末个 ID</span></div>
 <svg aria-label="就绪到末次输出的 CPU 核当量、NPU 核负载与进程 RSS" viewBox="-104 -4 720 272" role="img">
 <rect width="${divider}" height="244" fill="#e1f2eb"/><rect x="${divider}" width="${600-divider}" height="244" fill="#e6edf8"/>
 <g fill="#435864" font-size="15">
 <text x="-103" y="18">CPU 核</text><text x="-103" y="42">0 – 4</text>
 <text x="-103" y="105">NPU %</text><text x="-103" y="129">0 – 100</text>
 <text x="-103" y="192">RSS MiB</text><text x="-103" y="216">0 – ${maxMb}</text>
 <text x="0" y="264">0</text><text x="${divider}" y="264" text-anchor="middle">${((m[1][1]-base)/1e6).toFixed(0)} ms</text><text x="600" y="264" text-anchor="end">${((end-base)/1e6).toFixed(0)} ms</text></g>
 <path d="M0 76H600M0 160H600M0 244H600" stroke="#a2b6ba"/>
 ${cpu.map(([v,l,r])=>`<rect x="${x(l)}" y="${76-15*v}" width="${Math.max(.2,x(r)-x(l)-1)}" height="${15*v}" fill="#477489"/>`).join("")}
 <g stroke-width="2.5" fill="none"><polyline stroke="#00856a" points="${line(3,160,100)}"/>
 <polyline stroke="#cc6a22" points="${line(4,160,100)}"/>
 <polyline stroke="#516ac1" points="${line(1,244,maxMb*1024)}"/></g>
 <path stroke="#435864" stroke-dasharray="5 4" d="M${divider} 0V244"/>
 <path id="cursor" stroke="#172d34" stroke-width="1.5" d="M${x(rows[offset][0])} 0V244"/></svg>
 <label>拖动查看采样点<input type="range" min="0" max="${rows.length-1}" value="${offset}"></label>
 <output aria-live="polite">${reading(t,rows[offset])}</output>
 <small>蓝灰柱是相邻打点之间的平均 CPU 核当量。绿线和橙线分别是驱动报告的核 0、核 1 整机负载，蓝线为进程 RSS。约每 25 ms 采一次，连线只辅助阅读。驱动窗口可能滞后，无法从单个点反推正在执行哪个算子。</small></div>`;
}
function reading(t,row){
 const m=t.marks,idx=m.findIndex((v,i)=>i>=2&&v[1]>=row[0]);
 const avg=(m[idx][2]-m[idx-1][2])*1e6/(m[idx][1]-m[idx-1][1]);
 return `就绪后 ${((row[0]-m[1][1])/1e6).toFixed(1)} ms · 等待第 ${idx-1} 个 ID<br>区间 CPU ${avg.toFixed(2)} 核　核 0 ${row[3]}%　核 1 ${row[4]}%　RSS ${(row[1]/1024).toFixed(1)} MiB`;
}
document.addEventListener("input",e=>{
 if(!e.target.closest(".signals"))return;
 const t=trials[+$(".signals").dataset.run],start=t.marks[1][1],end=t.marks.at(-1)[1];
 const row=t.samples.filter(s=>s[0]>=start&&s[0]<=end)[+e.target.value];
 $("#cursor").setAttribute("d",`M${600*(row[0]-start)/(end-start)} 0V244`);
 $(".signals output").innerHTML=reading(t,row);
});
function metrics(k){
 const t=trials[k],m=t.marks,first=m[2],last=m.at(-1),dt=(last[1]-first[1])/1e6,dcpu=last[2]-first[2];
 const dur=m.slice(3).map((v,i)=>(v[1]-m[i+2][1])/1e6);
 const bars=dur.map((x,i)=>`<i style="height:${x*100/Math.max(...dur)}%" title="第 ${i+1} 到 ${i+2} 个 ID · ${x.toFixed(2)} ms"></i>`).join("");
 return `<div class="label">实测 · w60 的三次独立运行</div>${tabs(["第 1 轮","第 2 轮","第 3 轮"],k)}
 ${strip([["启动首词",((first[1]-t.launch)/1e9).toFixed(3)+" s"],["就绪首词",((first[1]-m[1][1])/1e6).toFixed(2)+" ms"],["TPOT",(dt/23).toFixed(2)+" ms"],["CPU 核当量",(dcpu/dt).toFixed(3)]])}
 <div class="bars">${bars}</div><small>23 个输出间隔 · 从零起绘 · 最短 ${Math.min(...dur).toFixed(2)} ms，最长 ${Math.max(...dur).toFixed(2)} ms</small>
 <p>墙钟 ${dt.toFixed(3)} ms ÷ 23 ＝ ${(dt/23).toFixed(2)} ms/token。同期 CPU 用时 ${dcpu.toFixed(3)} ms。最后一次打点时，进程峰值 RSS 为 ${(last[3]/1024).toFixed(1)} MiB。</p>
 ${resources(k)}
 <details><summary>查看打点与原始运行日志</summary><pre>${esc(["事件  单调时钟 ns  CPU ms  峰值 RSS KiB",...m.map(v=>v.join("  ")),"",...t.log].join("\n"))}</pre></details>`;
}
function heads(k){
 const n=k<7?0:1;
 return `<div class="label">选一个查询头 · 位置 64</div>${tabs(Array.from({length:14},(_,i)=>"Q"+i),k)}
 ${strip([["查询头",k],["KV 头",n],["可见位置","0 – 64"],["当前 K 起点",64*128+n*64]])}
 <p>取整 ${k} ÷ 7 得到 ${n}。在这一层的 K 数组中，先跨 64 行，每行 128 个元素，再跳过 ${n} × 64 个元素。连续读 64 个数，与 Q${k} 做点积。V 的起点用同一个公式。</p>`;
}
function tiles(k){
 const beg=Math.floor(38*k/4),end=Math.floor(38*(k+1)/4);
 return `<div class="label">词表 · 选一个逻辑任务</div>${tabs(["任务 0","任务 1","任务 2","任务 3"],k)}
 <div class="tiles">${Array.from({length:38},(_,i)=>`<span class="${i>=beg&&i<end?"on":""}">${i}<small>核 ${i%2}</small></span>`).join("")}</div>
 <p>该任务负责块区间 [${beg}, ${end})，合计 ${end-beg} 块。全局 ID 从 ${beg*4096} 到 ${Math.min(151936,end*4096)-1}。每个任务内部逐块提交，偶数块指定核 0，奇数块指定核 1。任务与核没有固定的一对一关系。</p>`;
}
function quant(k){
 const za=[0,0,2][k],zw=[0,-1,-1][k],x=[3,4],w=[5,1],raw=19,cw=6-2*zw,acc=raw-zw*7-za*cw;
 return `<div class="label">教学算例 · 固定整数码，只改变零点</div>${tabs(["对称","仅 W 非对称","两侧非对称"],k)}
 <p>假设 A=[3,4]、W=[5,1]，零点分别为 ${za} 和 ${zw}。NPU 总是先算 3×5+4×1=19。激活和为 7，中心化权重和是 6−2×(${zw})=${cw}。</p>
 <div class="foot">补偿结果 19 − (${zw}) × 7 − ${za} × ${cw} = ${acc}<br>直接验算 ${x.map((v,i)=>"("+ (v-za) +" × "+(w[i]-zw)+")").join(" + ")} = ${acc}</div>
 <p>若两边尺度为 0.1、0.2，恢复值是 ${acc} × 0.1 × 0.2 = ${(acc*.02).toFixed(2)}。本次 w60 用到前两种分支。切换零点改变了这些整数代表的浮点数，这里只验证补偿公式。</p>`;
}
function count(k){
 const n=[1,2,24][k],d=n-1;
 return `<div class="label">按源码推算 · 固定 103 个输入，不计预热</div>${tabs(["输出 1 个","输出 2 个","输出 24 个"],k)}
 ${strip([["主干 run",(2+d)*192],["词表 run",38*n],["合计提交",(2+d)*192+38*n],["日志行次",103*192+d*144]])}
 <p>主干每次前向做 24×8 次调用。先做两个批量块，之后每多一个输出做一次单行前向。词表每次选词都做 38 次。日志按 m 累计主干有效行，单行并行时 gate 的 48 段不记入该计数。</p>`;
}
function argv(){
 return '<div class="label">实测参数 · w60 第 1 轮</div><pre>'+esc(trials[0].argv.join(" ").replace(ids.join(","),"<103 个 ID>").replaceAll(" --","\n  --"))+'</pre><details><summary>展开 103 个输入 ID</summary><p>'+ids.join(" · ")+'</p></details>';
}
const widgets={flow,matrix,trace,metrics,heads,tiles,quant,count,argv};
function help(){
 const terms=[
 ["token 与 ID","分词器把文字拆成片段。一个片段称为 token，ID 是它在词表里的编号。拿编号去查表才能取出 896 个浮点数。"],
 ["张量与形状","[39,896] 表示一张 39 行、每行 896 个数的表。第一个维度是位置数，第二个维度是每个位置的特征数。"],
 ["权重与激活","权重是训练后保存的参数。激活是处理当前输入时算出的中间值。比如线性层里的 X 是激活，W 是权重，两者相乘产生新的激活。"],
 ["Q、K、V 与 KV 缓存","Q 表示当前想查什么，K 用来与 Q 匹配，V 提供要加权取回的内容。每层保存历史的 K 和 V，新位置可以直接查它们。"],
 ["Prefill 与 Decode","先一次或分块处理已经知道的提示词，称为 Prefill。根据当前结果生成新 ID，逐次把新 ID 送回模型，称为自回归解码。"],
 ["gate、up、down","前馈网络的三组投影。up 产生内容，gate 经过 SiLU 后控制各通道保留多少，两路相乘后由 down 把宽度降回 896。"],
 ["CPU、NPU 与上下文","CPU 运行 C++，准备数据并调用设备接口。NPU 执行矩阵乘。本文的设备上下文指一个保存形状和缓冲绑定的句柄，语言模型的上下文则指它可见的历史。"],
 ["W8A8 与 w60","W8A8 指本例线性投影的权重和输入激活使用 8 位整数。w60 指 120 个主干投影组中有 60 组权重使用非对称量化。其他组的权重及所有激活都用对称量化。"],
 ["TTFT、TPOT 与 RSS","TTFT 表示从约定的起点等到首个 ID 的时长。TPOT 取首个 ID 以后相邻输出的平均间隔。RSS 衡量进程当前驻留在内存的页面，无法覆盖全部设备分配。"]
 ];
 const route=[
 ["entry-1","main","读参数，选择后端"],
 ["model-2","step_batch","分批进入 24 层"],
 ["backend-1","matmul_rows","选择 CPU 或 NPU"],
 ["backend-2","gemm","沿 N 或 K 切片"],
 ["backend-8","gemm_once","写 A、执行、读 C"],
 ["workers-2","parallel_ranges","组织单行 gate 和 up"],
 ["workers-5","greedy → topk_head","先粗筛，再精排"],
 ["end-1","main","决定是否再输入一个 ID"]
 ];
 return `<details class="help"><summary>术语速查与函数导航</summary>
 <div class="jump">${route.map(([id,fn,label])=>`<a href="#${id}"><b>${fn}</b>${label}</a>`).join("")}</div>
 <p>沿主干读一次调用，返回后再看并行与选词。每层会反复进入矩阵乘函数。</p>
 <dl>${terms.map(([term,desc])=>`<dt>${term}</dt><dd>${desc}</dd>`).join("")}</dl></details>`;
}

function highlighted(line){
 return line.split(/(\/\/.*$|"(?:[^"\\]|\\.)*"|\b(?:int|auto|double|const|size_t|uint16_t|bool|return|if|for|while|float|void|static|else|struct|class|throw|try|catch|true|false|nullptr)\b|\b\d+\b)/g)
 .map((v,i)=>i%2?'<span class="'+(v.startsWith("//")?"comment":v.startsWith('"')?"literal":"key")+'">'+esc(v)+'</span>':esc(v)).join("");
}
function source(file,lo=1,hi=src[file].length,mark=false){
 return src[file].map((line,i)=>{
  const n=i+1,selected=n>=lo&&n<=hi;
  if(!selected&&!mark)return "";
  return `<div class="line${mark&&selected?" selected":""}" data-num="${n}"><span>${highlighted(line)||" "}</span></div>`;
 }).join("");
}
function parse(ref){
 const [file,range]=ref.split(":"),[a,b]=(range||"1-1").split("-").map(Number);
 return [file,a,b];
}
function block([title,desc,ref],i){
 const [file,start,stop]=parse(ref);
 return `<section><h2><span>${pad(i+1)}</span>${rich(title)}</h2><p>${rich(desc)}</p>
 <details class="snippet" ${i===0?"open":""}><summary>${esc(file)}　L${start}–${stop}</summary>
 <div class="snippetInner"><button data-ref="${esc(ref)}">在完整源码中定位 ↗</button><div tabindex="0">${source(file,start,stop)}</div></div></details></section>`;
}
function reader(ref){
 const [file,a,b]=parse(ref);
 $("#reader select").value=file;
 $("#lines").innerHTML=source(file,a,b,true);
 $("#copy").textContent="复制文件";
 if(!$("#reader").open)$("#reader").showModal();
 const el=$("#lines .selected");
 $("#lines").scrollTo(0,el.offsetTop-80);
}
function draw(){
 document.body.classList.remove("show");
 idx=Math.max(0,pages.findIndex(p=>p.id===location.hash.slice(1)));
 page=pages[idx];
 const {title,lead,group,blocks,quiz,widget}=page;
 document.title=title+" · Qwen C++ 调度详解";
 $("#tocTitle").textContent="阅读目录  /  "+pages.length+" 讲";
 $("nav").innerHTML=Object.entries(groups).map(([g,label],i)=>`<details ${group===g?"open":""}><summary><b>${pad(i+1)}</b> ${label}</summary>${pages.filter(p=>p.group===g).map(p=>`<a href="#${p.id}" ${page===p?'aria-current="page"':""}>${rich(p.title)}</a>`).join("")}</details>`).join("");
 $("main").innerHTML=`<div class="crumb">${groups[group]}　 /　 第 ${idx+1} 讲<div><span style="width:${100*(idx+1)/pages.length}%"></span></div>${idx+1} / ${pages.length}</div>
 <h1>${rich(title)}</h1><p class="lead">${rich(lead)}</p>${help()}
 ${widget?'<figure>'+widgets[widget](page.id==="workers-2"||widget==="count"?2:widget==="heads"?7:0)+'</figure>':""}
 <div class="rowHead"><b>对照源码</b><button id="expand">展开全部代码</button></div>
 ${blocks.map(block).join("")}
 <div class="quiz"><b>停下来想一想</b><p>${rich(quiz[0])}</p><details><summary>查看推导</summary><p>${rich(quiz[1])}</p></details></div>
 <footer>${idx?'<a href="#'+pages[idx-1].id+'">← 上一讲</a>':""}
 ${idx+1<pages.length?'<a href="#'+pages[idx+1].id+'">下一讲　'+rich(pages[idx+1].title)+' →</a>':'<a href="#start-1">回到开头 ↑</a>'}</footer>`;
 window.scrollTo(0,0);
 const active=$("nav [aria-current]");
 if(active.getBoundingClientRect().bottom>innerHeight)$("aside").scrollTop+=active.getBoundingClientRect().top-180;
}
function matches(){
 const term=$("#search input").value.trim().toLowerCase();
 const hits=pages.filter(p=>JSON.stringify(p).toLowerCase().includes(term));
 let html=hits.map(p=>`<a href="#${p.id}"><small>${groups[p.group]}</small>${esc(p.title)}</a>`).join("");
 let count=0;
 if(term)for(const [name,lines] of Object.entries(src)){
   lines.forEach((line,i)=>{
     if(!line.toLowerCase().includes(term)||count++>=120)return;
     html+=`<button data-ref="${name}:${i+1}-${i+1}"><small>${name} · L${i+1}</small>${esc(line)}</button>`;
   });
 }
 $("#matches").innerHTML=(count>120?"<p>列出前 120 处源码匹配，请增加关键词以缩小范围。</p>":"")+(html||"<p>没有匹配的讲解或代码。</p>");
 $("#matches").scrollTop=0;
}
$("#reader select").innerHTML=Object.keys(src).map(f=>"<option>"+f+"</option>").join("");
$("#reader select").onchange=e=>reader(e.target.value);
$("#search input").oninput=matches;
$("#search input").onkeydown=e=>{if(e.key==="Enter"&&!e.isComposing)$("#matches :is(a,button)")?.click()};
document.addEventListener("click",async e=>{
 const el=e.target.closest("a,button,dialog");
 if(!el)return;
 if(el.tagName==="DIALOG"){if(e.target===el)el.close();return}
 if(el.closest("#search"))$("#search").close();
 if(el.tagName==="A"){document.body.classList.remove("show");return}
 if(el.classList.contains("close"))el.closest("dialog").close();
 else if(el.dataset.ref)reader(el.dataset.ref);
 else if(el.dataset.pick!==undefined){
   const k=+el.dataset.pick;
   $("figure").innerHTML=widgets[page.widget](k);
   $("figure [aria-pressed=true]")?.focus({preventScroll:true});
 }
 else if(el.id==="sources")reader(page.blocks[0][2]);
 else if(el.id==="wrap"){
   $("#lines").classList.toggle("nowrap");
   el.textContent=$("#lines").classList.contains("nowrap")?"自动折行":"取消折行";
   $("#lines").scrollTop=$("#lines .selected").offsetTop-80;
 }
 else if(el.id==="copy"){
   try{await navigator.clipboard.writeText(src[$("#reader select").value].join("\n")+"\n");el.textContent="已复制";}
   catch{getSelection().selectAllChildren($("#lines"));el.textContent="已选中";}
 }
 else if(el.id==="menu"||el.id==="shade")document.body.classList.toggle("show");
 else if(el.id==="find"){
   $("#search input").value="";matches();$("#search").showModal();$("#search input").focus();
 }
 else if(el.id==="expand"){
   const snippets=$$(".snippet"),open=snippets.some(d=>!d.open);
   snippets.forEach(d=>d.open=open);el.textContent=open?"收起全部代码":"展开全部代码";
 }
});
document.addEventListener("keydown",e=>{
 if(e.key==="Escape")document.body.classList.remove("show");
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){
   e.preventDefault();$("dialog[open]")?.close();$("#find").click();
 }
});
window.addEventListener("hashchange",draw);
draw();
