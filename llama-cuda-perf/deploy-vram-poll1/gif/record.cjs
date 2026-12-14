const {run,model,url}=require('./page.cjs')
const fs=require('node:fs'),path=require('node:path')
const id=process.argv[2]
const message='请用“读题”和“答题”解释 PP 和 TG，再举一个 30 token/s 的例子。限 120 字。'
const wait=t=>new Promise(done=>setTimeout(done,t))
const get=async path=>(await fetch(url+path)).json()
run(async (p,context)=>{
 const target=(await get('v1/models')).data.find(m=>m.id===model)
 if(!target || target.status.value!=='loaded')throw new Error("Model not loaded")
 if((await get('slots?model='+model)).some(s=>s.is_processing)) throw new Error("Busy")
 await p.locator('button').filter({hasText:'Qwen4'}).first().waitFor()
 fs.mkdirSync(id)
 let stop=false,frames=[],events=[],started=false,finished=false
 const t0=performance.now()
 const event=name=>{const t=Math.round(performance.now()-t0);events.push([t,name]);console.log(t,name)}
 p.on('request',req=>{if(req.method()==='POST'&&/\/(chat\/completions|responses|completion)(\?|$)/.test(req.url())){started=true;const data=req.postDataJSON();event('prompt '+data.model+' '+(data.reasoning_effort||'default'));}})
 p.on('requestfinished',req=>{if(req.method()==='POST'&&/\/(chat\/completions|responses|completion)(\?|$)/.test(req.url())){finished=true;event('done')}})
 const save=(async()=>{
   let i=0
   while(!stop){
     const start=performance.now()
     const file=String(i++).padStart(5,'0')+'.png'
     const data=await p.screenshot({type:'png',timeout:5000})
     fs.writeFileSync(path.join(id,file),data)
     frames.push([Math.round(performance.now()-t0),file])
     await wait(Math.max(0,100-(performance.now()-start)))
   }
 })()
 try{
   await wait(700); event('select');await p.mouse.click(818,403);await wait(1100)
   await p.locator('button').filter({hasText:'Reasoning'}).last().click()
   await wait(650)
   await p.getByText('Off',{exact:true}).last().click()
   await wait(500)
   if(await p.getByPlaceholder('Search models...').isVisible()) await p.keyboard.press('Escape')
   await wait(400)
   const box=p.locator('[contenteditable="true"]').first()
   await box.click(); event('type')
   for(const s of ['请用“读题”','和“答题”','解释 PP 和 TG，','再举一个 ','30 token/s ','的例子。','限 120 字。']){await p.keyboard.insertText(s);await wait(185)}
   if(!(await box.innerText()).includes(message))throw new Error("Input mismatch")
   await wait(650)
   if((await get('slots?model='+model)).some(s=>s.is_processing)) throw new Error("Busy")
   event('send');await p.keyboard.press('Enter')
   await wait(1200)
   if(!started)throw new Error('No chat request received')
   for(let i=0;i<150&&!finished;i++)await wait(400)
   if(!finished)throw new Error('No completion within timeout')
   await wait(950)
   const usage=p.locator('button').filter({hasText:/t\/s|tok\/s|tokens\/s/}).last()
   if(await usage.isVisible()){event('usage');await usage.hover();await wait(1800)}
   await wait(2300)
 }finally{
   stop=true;await save
   fs.writeFileSync(path.join(id,'timing.json'),JSON.stringify({events,frames},null,1))
   await p.screenshot({path:id+'-end.png'})
   console.log(frames.length+' frames')
 }
})
