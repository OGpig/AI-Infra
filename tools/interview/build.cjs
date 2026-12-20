// From the repository root: npm install --prefix build/infra-handbook lucide@0.468.0
// node tools/interview/build.cjs
const fs = require("node:fs"), path = require("node:path");
const icons = require("../../build/infra-handbook/node_modules/lucide");
const read = file => fs.readFileSync(path.join(__dirname,file),"utf8");
const chapters = [
 ["ops","算子基础与优化","Blocks"], ["project","RK3576 项目实战","Cpu"],
 ["llm","大模型推理","Layers"], ["quant","模型量化","SlidersHorizontal"],
 ["gpu","CUDA 与 GPU","CircuitBoard"], ["compiler","编译与部署","Workflow"],
 ["code","C++ 手写算子","SquareCode"], ["cpp","C++ 与并发","Braces"],
 ["arch","计算机体系结构","MemoryStick"], ["os","操作系统","Monitor"],
 ["linux","Linux 性能分析","Terminal"], ["net","网络与分布式","Network"],
 ["ai","深度学习基础","BrainCircuit"], ["serve","推理服务与调度","Server"]
];
const seen = new Set(), contents = [];
for(const f of ["first","kernels","project","learning","gpu","coding","systems","infra","extra"]) {
 for(const raw of read(f+".txt").split(/\r?\n/).filter(Boolean)){
   const [ch,d,focus,q,a,deep,follow,reply,code,...other]=raw.split("§").map(t=>t.trim());
   if(other.length||![q,a,deep,follow,reply].every(t=>t && t.split("`").length%2===1)||
      !["1","2","3"].includes(d)||!["0","1"].includes(focus)||!chapters.some(x=>x[0]===ch)||
      (ch==="code")!==Boolean(code)||seen.has(q))throw Error("Invalid or duplicate question "+raw);
   seen.add(q);
   contents.push({ch,d:+d,focus:+focus,q,a,deep,follow,reply,code:code?.replaceAll("\\n","\n")});
 }
}
const qs=chapters.flatMap(([name])=>contents.filter(x=>x.ch===name).sort((a,b)=>a.d-b.d)
 .map((x,i)=>({...x,num:i+1,id:name+"-"+(i+1)})));
const iconList=new Set([...chapters.map(c=>c[2]),..."Search Menu X BookOpen BookMarked ListFilter Star Bookmark Check CheckCheck ChevronLeft ChevronRight ChevronDown ArrowRight ArrowLeft Shuffle Sun Moon Target CircleCheck RotateCcw List TreePine Focus Timer Copy Printer BookOpenText Lightbulb MessageCircle QuestionMark CircleHelp PanelRightOpen ExternalLink SquareStack Library Link2 ArrowUpRight ChartNoAxesColumn Eye EyeOff History PanelLeft".split(" ")]);
function xml([type,attrs,kids=[]]) {
 return "<"+type+" "+Object.entries(attrs).map(([key,val])=>key+'="'+val+'"').join(" ")+">"+kids.map(xml).join("")+"</"+type+">";
}
const svg=[...iconList].filter(k=>icons[k]).map(k=>'<symbol id="i-'+k+'" viewBox="0 0 24 24">'+icons[k][2].map(xml).join("")+'</symbol>').join("");
// Take the displayed digits from the experiment reports, keeping separate runs separate.
const rows=(doc,pattern)=>read("../../docs/"+doc+".md").split(/\r?\n/).filter(r=>pattern.test(r))
 .map(line=>line.split("|").slice(1,-1).map(v=>v.trim()));
const performance=rows("int8-eval-dec14",/^\|103\|/);
const mix=rows("int8-mixed",/^\|(全对称|30 组双非对称|60 组仅 W 非对称|120 项动态规划|全部仅 W 非对称|全部仅 A 非对称|全部双非对称|RKLLM W8A8)\|/);
if(performance.length!==8||mix.length!==24)throw Error("Check the experiment report table layout");
const bench=performance.slice(0,4).map(([n,label,start,ready,tpot],i)=>{
 const resources=performance[4+i];
 if(label!==resources[1])throw Error("Resource row mismatch");
 return [label,start,ready,tpot,resources[2],resources[4].split("/")[1].trim()];
});
const policies=mix.slice(0,8).map(([label,,original,zh,,overall],i)=>{
 const timing=mix[8+i];
 if(label!==timing[0])throw Error("Policy row mismatch");
 return [label,zh,overall,timing[2],timing[4]];
});
const primers=JSON.parse(read("guide/primers.json")),practice=JSON.parse(read("guide/practice.json"));
const route=read("study.js").split("const stages=")[1].split("];")[0].match(/[a-z]+-\d+/g);
const guideIds=["start-1","entry-2","pack-1","model-7","model-9","entry-2",
 "backend-1","start-2","backend-2","backend-7","model-2","backend-4",
 "backend-7","backend-7","backend-9","backend-9","backend-3","backend-9",
 "end-3","backend-6","backend-5","workers-2","entry-3","workers-8",
 "end-2","workers-4","end-2","end-1","pack-1","entry-1"];
if(chapters.some(([name])=>primers[name]?.length!==4)||route.length!==guideIds.length||
   route.some((id,i)=>id!==Object.keys(practice)[i]||practice[id]?.length!==3||!qs.some(q=>q.id===id)))
 throw Error("Check the primers and worked examples against the chapter list");
const links=Object.fromEntries(route.map((id,i)=>[id,guideIds[i]]));
let html=read("layout.html").replace("<!--ICONS-->",()=>svg)
 .replace("/*STYLES*/",()=>read("style.css")).replace("/*CODE*/",()=>read("study.js"))
 .replace("/*QUESTIONS*/",()=>JSON.stringify({chapters,qs,bench,policies,practice,primers,links}).replaceAll("<","\\u003c"));
for(const file of ["results/int8-mixed/policies.png","results/int8-dec14/timeline.png"]){
 html=html.replaceAll("@"+path.basename(file),"data:image/png;base64,"+fs.readFileSync(path.join(__dirname,"../..",file)).toString("base64"));
}
html+="\n<!-- Icons from lucide@0.468.0\n"+read("../../build/infra-handbook/node_modules/lucide/LICENSE").replaceAll("--","- -")+"\n-->\n";
fs.writeFileSync(path.join(__dirname,"../../docs/ai-infra-interview.html"),html);
console.log(qs.length,"questions,",qs.filter(t=>t.focus).length,"project questions,",Buffer.byteLength(html),"bytes");
