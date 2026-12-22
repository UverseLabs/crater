// Opens every page of the sitemap in Safari's engine at three phone sizes and
// reports what does not fit: a page that scrolls sideways, a control or text
// cut off, a control too small to touch, a script error. Needs a served build
// (dist) and Playwright's own WebKit.
//
//   npx playwright install webkit   (once)
//   node scripts/check-mobile.mjs [url] [part parts]
import * as pw from 'playwright-core';
import fs from 'node:fs';
const [U, part, parts] = [process.argv[2] ?? 'http://127.0.0.1:6854', +(process.argv[3] ?? 0), +(process.argv[4] ?? 1)];
let failed = 0;
const urls=[...fs.readFileSync(new URL('../dist/sitemap.xml', import.meta.url),'utf8').matchAll(/<loc>([^<]+)<\/loc>/g)].map(m=>new URL(m[1]).pathname).filter((_,i)=>i%parts===part);
const b=await pw.webkit.launch();let n=0;
for(const [name,o] of [['320',{...pw.devices['iPhone SE'],viewport:{width:320,height:568}}],['393',pw.devices['iPhone 15 Pro']],['land',pw.devices['iPhone 15 Pro landscape']]]){
 const c=await b.newContext(o);const p=await c.newPage();let cur='';p.on('pageerror',e=>{failed++;console.log('ERR',name,cur,e.message.slice(0,150))});p.on('response',r=>r.status()>=400&&(failed++,console.log('HTTP',r.status(),cur,r.url())));
 for(const u of urls){cur=u;await p.goto(U+u,{waitUntil:'load'});await p.waitForTimeout(350);
  const r=await p.evaluate(()=>{const W=document.documentElement.clientWidth,out=[];const over=document.documentElement.scrollWidth-W;
   const vis=e=>{const s=getComputedStyle(e);const q=e.getBoundingClientRect();return q.width>1&&q.height>1&&s.visibility!=='hidden'&&s.opacity!=='0'};
   const clipped=e=>{for(let x=e.parentElement;x&&x!==document.body;x=x.parentElement){const s=getComputedStyle(x);if(/auto|scroll|hidden|clip/.test(s.overflowX))return true}return false};
   for(const e of document.querySelectorAll('body *')){if(!vis(e))continue;const q=e.getBoundingClientRect();
    if((q.right>W+1||q.left<-1)&&!clipped(e)&&!e.closest('svg'))out.push('off '+e.tagName+'.'+(e.className?.baseVal??e.className)+' '+Math.round(q.left)+'..'+Math.round(q.right));
    if(e.matches('input,select,textarea')&&parseFloat(getComputedStyle(e).fontSize)<16&&!/range|checkbox|radio|file|color/.test(e.type))out.push('zoom '+e.tagName+'.'+e.className+' '+getComputedStyle(e).fontSize);
    if(e.matches('button,[role=button],summary,.button')&&!e.closest('.compass')&&(q.height<20||q.width<18))out.push('small '+e.tagName+'.'+e.className+' '+Math.round(q.width)+'x'+Math.round(q.height)+' "'+e.textContent.trim().slice(0,20)+'"')}
   const hid=e=>{for(let x=e.parentElement;x&&x!==document.documentElement;x=x.parentElement){const s=getComputedStyle(x);if(/auto|scroll/.test(s.overflowX))return false;if(/hidden|clip/.test(s.overflowX)){const r=x.getBoundingClientRect(),q=e.getBoundingClientRect();if(q.right>r.right+2||q.left<r.left-2)return true}}return false};
   for(const e of document.querySelectorAll('button,a,select,input:not([type=range]):not([type=file]),h1,h2,h3,p,time,.tool-time'))if(vis(e)&&hid(e)&&!e.closest('[aria-hidden=true],[hidden]'))out.unshift('HIDDEN '+e.tagName+'.'+e.className+' "'+e.textContent.trim().slice(0,30)+'"');
   if(over>0)out.unshift('PAGE SCROLLS SIDEWAYS '+over);return [...new Set(out)].slice(0,8)});
  n++;for(const x of r){failed++;console.log(name,u,x)}}await c.close()}
console.log('checked',n);await b.close();process.exitCode = failed ? 1 : 0;
