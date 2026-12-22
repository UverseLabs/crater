// Development-only, serial, full-output-checked screen. Never promotes matrix rows.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync, spawnSync } from 'node:child_process';

const [executable, output, ...requested] = process.argv.slice(2);
if (!executable || !output) throw Error('usage: node run-gpu-adjacency-screen.mjs EXE OUTPUT [small medium huge giant]; GPU_ADJACENCY_SCREEN_COPIES=1|10');
const copies = Number(process.env.GPU_ADJACENCY_SCREEN_COPIES ?? '1');
if (![1,10].includes(copies)) throw Error('screen requires 1 or 10 independent meshes');
const scales = requested.length ? requested : ['small', 'medium', 'huge', 'giant'];
if (new Set(scales).size !== scales.length || scales.some(s => !['small','medium','huge','giant'].includes(s))) throw Error('invalid or repeated scale');
const exe = path.resolve(executable), out = path.resolve(output);
const hash = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const git = args => execFileSync('git', args, {encoding:'utf8'}).trim();
const sourceState = git(['status','--porcelain','--untracked-files=all','--','Cargo.toml','Cargo.lock','crates']);
if (sourceState) throw Error('commit runtime sources before the release build and screen');
fs.mkdirSync(out, {recursive:false});
const write = (name, value) => fs.writeFileSync(path.join(out,name), value, {flag:'wx'});
write('audit.json', JSON.stringify({development_only:true, started_at:new Date().toISOString(),
  revision:git(['rev-parse','HEAD']), executable:exe, executable_sha256:hash(exe), scales,
  samples:101, warmups:20, rayon_threads:16, build_requirement:'main must build this executable in release from the recorded clean source revision before invocation',
  copies,
  output_validation:'every invocation fully compared with independent source BTreeMap oracle outside timer',
  cache_hits:0, note:'instrumented development screen; not certified competitor or Boolean evidence'},null,2)+'\n');
for (const scale of scales) {
  console.log(`${new Date().toISOString()} starting ${scale}`);
  const env={...process.env, RAYON_NUM_THREADS:'16', GPU_ADJACENCY_ARGS:`${scale} 101 20 ${copies}`};
  const result=spawnSync(exe,['--ignored','--nocapture','--test-threads=1'],{env,encoding:'utf8',windowsHide:true,maxBuffer:64*1024*1024});
  write(`${scale}.stdout`,result.stdout??''); write(`${scale}.stderr`,result.stderr??'');
  if(result.status!==0) throw Error(`${scale} failed: ${result.status} ${result.error??''} ${result.stderr??''}`);
  const rows=(result.stdout??'').split(/\r?\n/).filter(l=>l.includes('{"development_only":')).map(l=>JSON.parse(l.slice(l.indexOf('{"development_only":'))));
  const preparation=rows.filter(r=>r.preparation_per_copy_ms);
  const first=rows.filter(r=>r.prepared_one_shot_ms!==undefined);
  const warm=rows.filter(r=>r.samples_ms);
  if(rows.length!==13 || preparation.length!==1 || first.length!==4 || warm.length!==8
    || preparation[0].preparation_per_copy_ms.length!==copies
    || warm.some(r=>r.samples_ms.length!==101)
    || new Set(first.map(r=>r.lane)).size!==4
    || new Set(warm.map(r=>`${r.round}/${r.lane}`)).size!==8
    || warm.some(r=>![0,1].includes(r.round))
    || rows.some(r=>r.copies!==copies)) throw Error('incomplete observations');
  write(`${scale}.json`,JSON.stringify({development_only:true,rows},null,2)+'\n');
  console.log(`${new Date().toISOString()} completed ${scale}`);
}
write('completed.json',JSON.stringify({completed_at:new Date().toISOString(),scales})+'\n');
