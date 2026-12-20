const {chromium}=require("../../../build/infra-handbook/node_modules/playwright-core");
const assert=require("node:assert/strict"),path=require("node:path"),{pathToFileURL}=require("node:url");
const url=pathToFileURL(path.resolve("docs/qwen-cpp-scheduling.html")).href;
async function check(){
 const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||"msedge"});
 try{
 const p=await browser.newPage({offline:true,viewport:{width:1440,height:950}});
 const errors=[];
 p.on("pageerror",e=>{console.error(e);errors.push(e.message)});
 p.setDefaultTimeout(4000);
 const shot=async name=>p.screenshot({path:"build/infra-handbook/guide-"+name+".png"});
 const go=async id=>{await p.goto(url+"#"+id);await p.waitForFunction(id=>page.id===id,id)};
 await p.goto(url);
 await shot("desktop");
 assert.equal(await p.locator("nav a").count(),41);
 await p.click('[data-pick="1"]');
 assert.match(await p.innerText(".foot"),/39 \/ 64/);
 await p.click('[data-pick="2"]');
 assert.equal(await p.locator(".duo").count(),2);
 await p.click("#expand");
 assert.equal(await p.locator(".snippet[open]").count(),4);
 await p.locator("[data-ref]").first().click();
 assert.equal(await p.inputValue("#reader select"),"main.cpp");
 assert.equal(await p.locator(".selected").first().getAttribute("data-num"),"283");
 assert.equal(await p.locator(".selected").count(),18);
 assert.ok(await p.evaluate(()=>$("#lines .selected").getBoundingClientRect().top<innerHeight));
 await shot("reader");
 await p.click("#wrap");await p.keyboard.press("Escape");
 await p.keyboard.press("Control+k");await p.fill("#search input","rknn_matmul_run");
 await p.locator("#matches button").first().click();
 assert.match(await p.innerText(".selected"),/rknn_matmul_run/);
 await p.keyboard.press("Escape");
 await go("end-1");await p.click('[data-pick="23"]');
 assert.match(await p.innerText("figure"),/125/);
 await go("end-2");assert.match(await p.innerText("figure"),/68.73/);
 await p.click('[data-pick="2"]');await shot("metrics");
 await p.locator(".signals input").press("End");
 assert.match(await p.innerText(".signals output"),/等待第 24 个 ID/);
 await p.locator(".signals input").press("Home");
 assert.match(await p.innerText(".signals output"),/等待第 1 个 ID/);
 await p.click(".help summary");await p.click('.jump a[href="#backend-8"]');
 await p.waitForFunction(()=>page.id==="backend-8");
 await go("backend-10");assert.match(await p.innerText("figure"),/5712/);
 await go("workers-6");await p.click('[data-pick="3"]');
 assert.equal(await p.locator(".tiles .on").count(),10);
 await go("start-2");await p.click('[data-pick="1"]');
 assert.match(await p.innerText(".foot"),/= -7/);
 await p.setViewportSize({width:390,height:820});
 await go("start-1");await shot("mobile");
 await p.click("#menu");await p.click('nav a[href="#start-2"]');
 await p.waitForSelector(".matrix");
 for(const width of [320,390,660,950,1440]){
   await p.setViewportSize({width,height:860});
   const issues=await p.evaluate(async()=>{
     const issues=[];
     for(const item of pages){
       history.replaceState(null,"","#"+item.id);
       draw();
       $("#expand").click();
       if($$("section").length!==item.blocks.length||!$(".quiz"))issues.push(item.id);
       for(const [i,[,,ref]] of item.blocks.entries()){
         const [file,lo,hi]=parse(ref);
         const rendered=[...$$(".snippet")[i].querySelectorAll(".line")].map(e=>e.textContent.trimEnd()).join("\n");
         if(src[file].slice(lo-1,hi).map(s=>s.trimEnd()).join("\n")!==rendered)issues.push(ref);
       }
       if(document.documentElement.scrollWidth>innerWidth)issues.push(item.id+" overflow");
       if(item.widget)for(const b of $$("figure button")){
         const k=Number(b.dataset.pick);
         $("figure").innerHTML=widgets[item.widget](k);
         if(document.documentElement.scrollWidth>innerWidth)issues.push(item.id+" widget "+k);
       }
     }
     return issues;
   });
   assert.deepEqual(issues,[],width+"px "+issues.join(" "));
 }
 const ids=await p.evaluate(()=>pages.map(q=>q.id));
 await p.goto(url.replace("qwen-cpp-scheduling.html","ai-infra-interview.html"));
 await p.click(".intro summary");
 assert.ok(await p.locator(".intro p").first().isVisible());
 const targets=await p.evaluate(()=>Object.values(links));
 assert.ok(targets.length===30&&targets.every(t=>ids.includes(t)));
 await p.click(".walk a");
 await p.waitForSelector(".matrix");
 assert.deepEqual(errors,[]);
 console.log("41 lessons, 178 snippets, widgets, reader, search and cross-links passed offline.");
 }finally{await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1});
