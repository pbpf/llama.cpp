const { chromium } = require('/usr/lib/chatgpt/resources/cua_node/lib/node_modules/playwright-core');
const fs=require('node:fs')
const model='Qwen4-35B-A3B-text-think', url='http://127.0.0.1:8081/';
async function run(fn){
 const browser=await chromium.launch({executablePath:'/usr/bin/chromium',headless:true,args:['--disable-gpu','--disable-background-networking','--no-proxy-server','--disable-sync','--disable-extensions','--disable-default-apps','--disable-dev-shm-usage','--lang=zh-CN']})
 try {
 const context=await browser.newContext({locale:'zh-CN',colorScheme:'light',timezoneId:'Asia/Shanghai',viewport:{width:1000,height:660},deviceScaleFactor:1,serviceWorkers:'block'})
 await context.route('**/*',r=>r.request().url().startsWith(url)?r.continue():r.abort())
 const page=await context.newPage();
 page.setDefaultTimeout(6000)
 await page.goto(url,{waitUntil:"domcontentloaded"})
 await page.waitForTimeout(1200)
 await fn(page,context)
 } finally {await browser.close()}
}
async function snap(page,id) {
 await page.screenshot({path:id+'.png'})
 console.log((await page.locator('body').innerText()).slice(0,360));
 console.log((await page.locator('button,textarea,[contenteditable=true],input,select').evaluateAll(els=>els.filter(e=>e.offsetWidth>0).map(e=>[e.tagName,e.title,e.ariaLabel,e.innerText?.slice(0,45),e.placeholder].filter(x=>x).join('/')))).slice(-18))
}
module.exports={run,snap,model,url}
