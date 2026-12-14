const fs=require('node:fs')
const read=async(page,save)=> {
 const status=await page.evaluate(()=>{
  const edit=document.querySelector('.public-DraftEditor-content[contenteditable=true]')
  const body=edit?.innerText||''
  const doms=[...document.querySelectorAll('[role="dialog"],.Modal,.Modal-content,.Popover-content,.Notification')].filter(e=>e.offsetWidth>0).map(e=>e.innerText.slice(0,230)).filter(Boolean)
  return {url:location.origin+location.pathname,title:document.querySelector('textarea[placeholder*=标题]')?.value||'', length:body.length,blocks:edit?.querySelectorAll('[data-block=true]').length,tables:edit?.querySelectorAll('table').length,figures:edit?.querySelectorAll('figure').length,img:edit?.querySelectorAll('img').length,marker:body.includes('QWEN4GIFPLACEHOLDER1660TI'),saved:document.body.innerText.split('\n').filter(s=>s.length<40&&/草稿|导入|保存|已上传|已同步|处理中|正在解析|上传失败|请重试/.test(s)).slice(0,15),windows:doms.slice(-3),html:edit?.innerHTML||''}
 })
 if(save&&status.html)fs.writeFileSync(save+'.json',JSON.stringify(status),{mode:0o600})
 delete status.html
 return status
}
module.exports={read}
