// Run from the repository root with playwright-core and Microsoft Edge.
const {chromium} = require('playwright-core');
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const fs = require('node:fs');
const out = 'build/fieldbook';
fs.mkdirSync(out, {recursive:true});
const url = pathToFileURL(path.resolve('docs/rk3576-lab.html')).href;
(async()=>{
  const browser = await chromium.launch({channel:'msedge',headless:true});
  try {
    for (const width of [1366,375]) {
      const page = await browser.newPage({viewport:{width,height:900},offline:true});
      const errors=[];
      page.setDefaultTimeout(5000);
      page.on('pageerror',e=>errors.push(e.message));
      page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
      await page.goto(url);
      assert.equal(await page.locator('article section').count(),41);
      assert.equal(await page.locator('pre').count(),await page.locator('.cap button').count());
      await page.screenshot({path:out+'/home'+width+'.png'});
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
      await page.keyboard.press('/');
      await page.fill('#search','futex 9423');
      await page.click('#hits a[href="#q08-04"]');
      assert.ok(page.url().endsWith('#q08-04'));
      assert.ok(await page.locator('#q08-04').evaluate(e=>Math.abs(e.getBoundingClientRect().top-66)<3));
      await page.keyboard.press('Escape');
      await page.locator('#q08-04 .cap button').first().click();
      await page.waitForFunction(()=>document.querySelector('#q08-04 .cap button').textContent!=='复制');
      if(width<945)await page.click('#show');
      await page.click('.base a[href="#timeline"]');
      await page.screenshot({path:out+'/timeline'+width+'.png'});
      for(const [run,ms,n] of [['pass1','65.90',29],['pass2','63.44',27],['rk8','71.01',30]]) {
        await page.click('[data-run="'+run+'"]');
        for(const view of ['full','decode']){
          await page.click('[data-view="'+view+'"]');
          assert.ok((await page.innerText('#tl-summary')).includes(ms));
          if(view==='decode')assert.equal(await page.getAttribute('#tl-plot','aria-valuemax'),String(n));
          const before=await page.innerText('#tl-read');
          await page.locator('#tl-plot').press('ArrowLeft');
          assert.notEqual(await page.innerText('#tl-read'),before);
        }
      }
      await page.goto(url+'#kvw');
      await page.screenshot({path:out+'/kv'+width+'.png'});
      for(const i of [1,26,27,28,96]){
        await page.click('[data-kvw="'+i+'"]');
        assert.equal(await page.inputValue('#kvw-step'),String(i));
      }
      await page.click('#font');
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
      await page.goto(url+'#q03-03');
      await page.reload();
      await page.waitForFunction(()=>Math.abs(document.querySelector('#q03-03').getBoundingClientRect().top-66)<3);
      assert.deepEqual(errors,[]);
      console.log(width,'offline OK',await page.title());
      await page.close();
    }
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
