// From the repository root, with playwright-core installed and Edge available.
const { chromium } = require('playwright-core');
const path = require('path');
const { pathToFileURL } = require('url');
const fs = require('fs');
(async () => {
    const browser = await chromium.launch({channel:'msedge', headless:true});
    try {
        const page = await browser.newPage();
        await page.goto(pathToFileURL(path.resolve('docs/operator-handbook.html')).href);
        await page.emulateMedia({media:'print'});
        await page.evaluate(() => {
            const repo = 'https://github.com/OGpig/AI-Infra/blob/codex/operator-handbook/';
            document.querySelectorAll('a[href]').forEach(a => {
                const href = a.getAttribute('href');
                if (href.startsWith('#') || href.startsWith('https://')) return;
                a.href = new URL(href,repo+'docs/').href;
            });
            document.querySelectorAll('details').forEach(d => d.open = true);
            document.querySelectorAll('select').forEach(s => s.replaceWith(' '+s.value+' '));
            const lead = document.querySelectorAll('main > .lead')[1];
            lead.innerHTML = lead.innerHTML.split('正文与交互')[0] +
                '本版展示默认算例。<a href="'+repo+'docs/operator-handbook.html">交互版</a>可切换长度和保存进度。';
        });
        fs.mkdirSync('output/pdf',{recursive:true});
        await page.pdf({
            path:'output/pdf/operator-handbook.pdf',format:'A4',printBackground:true,
            preferCSSPageSize:true,outline:true,tagged:true,displayHeaderFooter:true,
            headerTemplate:'<span></span>',
            footerTemplate:'<div style="width:100%;margin:0 15mm;font:9px Arial;color:#41645d;display:flex;justify-content:space-between"><span>AI INFRA　 /　 RK3576　　 ·　　 QWEN2.5-0.5B</span><span><span class="pageNumber"></span>　/　<span class="totalPages"></span></span></div>'
        });
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exit(1); });
