// node tools/interview/guide/build.cjs
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const read=file=>fs.readFileSync(path.resolve(__dirname,file),"utf8").replaceAll("\r\n","\n");
const json=name=>JSON.parse(read(name+".json"));
const groups={start:"一条请求",pack:"离线量化与打包",entry:"入口与预热",model:"逐层前向",backend:"NPU 矩阵乘",workers:"双核调度与选词",end:"生成与测量"};
const files=["main.cpp","model/qwen.hpp","npu/backend.hpp","npu/pack_format.hpp","quantize.cpp",
 "base/quant.hpp","base/profiling.hpp","base/common.hpp","io/tokenizer.hpp","io/safetensors.hpp","io/json.hpp"];
const src=Object.fromEntries(files.map(f=>[f,read("../../../src/cpp/"+f).trimEnd().split("\n")]));
const pages=Object.keys(groups).flatMap(group=>json(group).map((p,i)=>({...p,group,id:group+"-"+(i+1)})));
const widgets={"workers-2":"flow","workers-6":"tiles","model-5":"heads","backend-9":"quant","backend-10":"count"};
for(const page of pages){
 page.widget ||= widgets[page.id];
 assert.ok(page.title&&page.lead&&page.quiz.length===2&&page.blocks.length>=3,page.title);
 for(const [heading,description,ref] of page.blocks){
   const [,file,lo,hi]=ref.match(/^([^:]+):(\d+)-(\d+)$/)||[];
   assert.ok(heading&&description&&src[file]&&+lo>=1&&+hi>=+lo&&+hi<=src[file].length,ref);
 }
 for(const str of [page.title,page.lead,...page.quiz,...page.blocks.flat()])assert.equal(str.split("`").length%2,1,str);
}
const root="../../../results/int8-mixed/";
const trials=read(root+"bench.jsonl").trim().split("\n").map(JSON.parse).filter(t=>t.name==="w60"&&t.case==="long").sort((a,b)=>a.trial-b.trial);
const prompt=json(root+"cases").long;
const examples=json(root+"mixed-examples");
assert.equal(trials.length,3);
for(const [i,t] of trials.entries()){
 assert.equal(t.trial,i);
 assert.equal(t.n,103);
 assert.equal(t.argv[t.argv.indexOf("--ids")+1],prompt.join(","));
 assert.equal(t.ids.length,24);
 assert.deepEqual(t.marks.map(m=>m[0]),["main","ready",...t.ids.map(id=>"token_"+id)]);
 assert.ok(t.log.some(s=>s.includes("23088 calls")));
 const ex=examples.find(e=>e.name===t.name&&e.case===t.case&&e.trial===i) || examples.find(e=>e.name===t.name&&e.case===t.case&&String(e.ids)===String(t.ids));
 t.text=ex?.text||t.log.at(-1);
}
const data=JSON.stringify({pages,groups,src,trials,prompt}).replaceAll("<","\\u003c");
const page=read("guide.html").replace("/*css*/",()=>read("guide.css")).replace("/*data*/",()=>data).replace("/*js*/",()=>read("guide.js"));
fs.writeFileSync(path.resolve(__dirname,"../../../docs/qwen-cpp-scheduling.html"),page);
console.log(pages.length,"steps",pages.flatMap(p=>p.blocks).length,"source links",files.length,"files",Object.values(src).flat().length,"lines",Buffer.byteLength(page),"bytes");
