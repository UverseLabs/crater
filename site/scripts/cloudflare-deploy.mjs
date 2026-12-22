// Cloudflare Workers Builds supplies its deployment token in the environment.
// Direct static-assets API upload avoids rebuilding or changing Vite settings.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'node:child_process';
const repo=fileURLToPath(new URL('../../',import.meta.url));
const root=path.join(repo,'site/dist');
const account='fb3321f992efd28a9c8ebd4183b8cd72';
const worker='crater';
const token=process.env.CLOUDFLARE_API_TOKEN;
if(!token)throw Error('CLOUDFLARE_API_TOKEN is required');
if(process.env.WORKERS_CI_BRANCH!=='main')throw Error('Only main may deploy production');
const head=execFileSync('git',['rev-parse','HEAD'],{cwd:repo,encoding:'utf8'}).trim();
const proof=JSON.parse(fs.readFileSync(path.join(root,'deployment.json'),'utf8'));
const digest=b=>crypto.createHash('sha256').update(b).digest('hex');
if(proof.source_commit!==head || proof.wasm_sha256!==digest(fs.readFileSync(path.join(root,'live/pkg/crater_wasm_bg.wasm'))))throw Error('Build source/wasm mismatch');
const manifest={},content=new Map();
const mime={html:'text/html',js:'application/javascript',css:'text/css',json:'application/json',wasm:'application/wasm',svg:'image/svg+xml',png:'image/png',jpg:'image/jpeg',webp:'image/webp',woff2:'font/woff2',woff:'font/woff',txt:'text/plain; charset=utf-8',md:'text/markdown; charset=utf-8',xml:'application/xml'};
function walk(dir){for(const e of fs.readdirSync(dir,{withFileTypes:true})){
 const full=path.join(dir,e.name); if(e.isSymbolicLink())throw Error('Symlink in dist');
 if(e.isDirectory()){walk(full);continue;} if(!e.isFile())throw Error('Non-file in dist');
 const bytes=fs.readFileSync(full),ext=path.extname(full).slice(1),base64=bytes.toString('base64');
 const hash=digest(base64+ext).slice(0,32),url='/'+path.relative(root,full).split(path.sep).join('/');
 manifest[url]={hash,size:bytes.length};content.set(hash,{base64,type:mime[ext]||'application/octet-stream'});
}}
walk(root);
async function api(route,body,bearer=token){
 const form=body instanceof FormData;
 const response=await fetch(`https://api.cloudflare.com/client/v4/accounts/${account}${route}`,{method:route.endsWith('/crater')?'PUT':'POST',headers:{Authorization:`Bearer ${bearer}`,...(form?{}:{'Content-Type':'application/json'})},body:form?body:JSON.stringify(body),signal:AbortSignal.timeout(120000)});
 const value=await response.json();if(!response.ok||!value.success)throw Error(`Cloudflare ${response.status}: ${JSON.stringify(value.errors)}`);return value.result;
}
const session=await api(`/workers/scripts/${worker}/assets-upload-session`,{manifest});
let completion=session.jwt;
for(const bucket of session.buckets){const form=new FormData();for(const hash of bucket){const file=content.get(hash);if(!file)throw Error('Unknown upload hash');form.append(hash,new Blob([file.base64],{type:file.type}),hash);}const result=await api('/workers/assets/upload?base64=true',form,session.jwt);if(result.jwt)completion=result.jwt;}
const form=new FormData();
form.append('metadata',new Blob([JSON.stringify({compatibility_date:'2026-11-15',assets:{jwt:completion,config:{html_handling:'auto-trailing-slash',not_found_handling:'404-page'}},annotations:{'workers/message':`Crater source ${head}`,'workers/tag':head.slice(0,12)}})],{type:'application/json'}));
const deployed=await api(`/workers/scripts/${worker}`,form);
console.log(JSON.stringify({worker,source_commit:head,wasm_sha256:proof.wasm_sha256,files:Object.keys(manifest).length,deployment_id:deployed.deployment_id,url:'https://crater.uverse.dev'}));

// Tell search engines (IndexNow: Bing, Yandex, Seznam, Naver) which pages exist.
// The key is public by design: it only proves the site is ours. A failure here
// never fails the deployment.
try{
 const key='b6bffff554c196161f8196b31ad57936',host='crater.uverse.dev';
 const urlList=[...fs.readFileSync(path.join(root,'sitemap.xml'),'utf8').matchAll(/<loc>([^<]+)<\/loc>/g)].map(m=>m[1]);
 const ping=await fetch('https://api.indexnow.org/indexnow',{method:'POST',headers:{'Content-Type':'application/json; charset=utf-8'},body:JSON.stringify({host,key,keyLocation:`https://${host}/${key}.txt`,urlList}),signal:AbortSignal.timeout(30000)});
 console.log(`IndexNow: ${urlList.length} URLs, HTTP ${ping.status}`);
}catch(error){console.log(`IndexNow skipped: ${error.message}`);}
