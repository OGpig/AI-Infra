// Run from repository root after build.cjs with playwright-core installed in build/infra-handbook.
const {chromium} = require("../../build/infra-handbook/node_modules/playwright-core");
const path = require("node:path"), {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");
const url=pathToFileURL(path.resolve("docs/ai-infra-interview.html")).href;
async function test(){
 const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||"msedge",headless:true});
 try {
 const page=await browser.newPage({viewport:{width:1440,height:950},offline:true});
 const errors=[];
 page.on("pageerror",err=>{errors.push(err.message);console.error(err.message)});
 const shot=async name=>page.screenshot({path:"build/infra-handbook/"+name+".png"});
 const click=async cmd=>page.locator('[data-do="'+cmd+'"]').click();
 const read=async css=>page.locator(css).innerText();
 page.setDefaultTimeout(4000);
 await page.goto(url);
 await shot("desktop");
 assert.match(await read("h1"),/Prefill/);
 assert.equal(await page.locator("#chapters button").count(),14);
 await page.click('#primary [data-key="path"]');
 assert.equal(await page.locator("#outline button").count(),30);
 assert.match(await read(".stage"),/第 1 站/);
 await page.click('#outline [data-key="project-17"]');
 assert.match(await read(".stage"),/第 5 站/);
 assert.match(await read(".results table"),/1214/);
 await page.click('#outline [data-key="project-23"]');
 assert.equal(await page.locator(".results tbody tr").count(),8);
 assert.match(await read(".results table"),/44.035/);
 await shot("comparison");
 await click("home");
 const n=await page.evaluate(()=>qs.length);
 assert.ok(n>250);
 assert.match(await read(".figureStats"),/66,060,288/);
 await click("decode");
 assert.match(await read(".figureStats"),/1,032,192/);
 await click("saved");await click("done");await click("theme");await page.reload();
 assert.equal(await page.locator(".starred").count(),1);
 assert.equal(await page.locator("#bottom .on").innerText(),"已掌握");
 assert.equal(await page.locator("html").getAttribute("data-theme"),"dark");
 await click("review");
 assert.equal(await page.locator("#bottom .on").innerText(),"待复习");
 await page.click('#primary [data-key="review"]');await click("done");
 assert.equal(await page.locator(".blank").count(),2);
 await page.click("#progress button");
 assert.match(await read("h1"),/Prefill/);
 await click("theme");
 await page.keyboard.press("Control+k");await page.fill("#query","KV 内存");
 assert.ok(await page.locator("#matches button").count()>1);
 await page.keyboard.press("ArrowDown");
 const q=await read("#matches .on span");
 await page.keyboard.press("Enter");assert.equal(await read("h1"),q);
 await page.click('#chapters [data-key="project"]');
 await page.click('#levels [data-key="3"]');
 assert.equal(await page.locator("#outline button").count(),8);
 await click("random");assert.equal(await page.locator("#article p").count(),1);
 await click("reveal");await click("reply");
 assert.ok((await read(".follow p")).length>0);
 await click("reading");
 await page.click('#levels [data-key="0"]');
 await page.click('#outline [data-key="project-6"]');assert.match(await read("output"),/2.95/);
 await page.locator(".calc input").first().fill("1");
 assert.match(await read("output"),/0.56/);
 await page.click('#outline [data-key="project-14"]');assert.match(await read("output"),/67.94/);
 await page.locator(".calc input").first().fill("1");assert.match(await read("output"),/不能/);
 await click("next");await page.goBack();await page.waitForSelector(".calc");
 for(const id of [16,21]){
   await page.click('#outline [data-key="project-'+id+'"]');await click("zoom");
   await page.waitForFunction(()=>document.querySelector("#zoom img").naturalWidth>100);
   await page.keyboard.press("Escape");
 }
 await page.click('#chapters [data-key="code"]');await click("copy");
 await page.waitForSelector("#notify");
 await page.evaluate(()=>window.print=()=>{window.printCalled=true;});
 await click("print");assert.equal(await page.locator("#printout section").count(),13);
 assert.ok(await page.evaluate(()=>window.printCalled));
 await page.evaluate(()=>window.dispatchEvent(new Event("afterprint")));
 await page.setViewportSize({width:390,height:844});await click("home");
 await page.waitForSelector("#notify",{state:"hidden"});await shot("mobile");
 await click("menu");await page.click('#chapters [data-key="llm"]');
 await page.click(".listTrigger");await page.click('#outline [data-key="llm-3"]');
 assert.match(await read("h1"),/注意力/);
 await click("theme");await shot("light");
 for(const width of [320,390,842,1110,1440]){
   await page.setViewportSize({width,height:844});
   const bad=await page.evaluate(full=>{
     const issues=[];
     for(const t of qs){
       if(!full&&t.num!==1&&t.ch!=="project"&&t.ch!=="code")continue;
       topic=t.ch;level=0;show(t.id,false);
       if(!$("#article p")||!$(".follow p")||$("h1").textContent!==t.q.replaceAll("\x60",""))issues.push(t.id+" text");
       if(document.documentElement.scrollWidth>innerWidth)issues.push(t.id+" overflow");
       for(const el of $$("use"))if(!$(el.getAttribute("href")))issues.push(el.getAttribute("href"));
     }
     return [...new Set(issues)];
   },width===320||width===1440);
   assert.deepEqual(bad,[],"layout at "+width+" px "+bad.join());
 }
 await page.goto(url+"#project-17");
 await page.reload();
 assert.match(await read("h1"),/怎样公平比较/);
 await page.click('#primary [data-key="all"]');
 await page.evaluate(()=>window.dispatchEvent(new Event("beforeprint")));
 assert.equal(await page.locator("#printout section").count(),n);
 await page.emulateMedia({media:"print"});
 assert.ok(await page.locator("#printout").isVisible());
 assert.ok((await page.pdf({format:"A4",pageRanges:"1-2"})).length>4000);
 assert.deepEqual(errors,[]);
 console.log("Offline UI, navigation, figures, print list, mobile, storage and render checks passed for",n,"questions.");
 } finally { await browser.close(); }
}
test().catch(err=>{console.error(err);process.exitCode=1});
