import { chromium } from 'playwright-core';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

// node site/scripts/qa-construction-release.mjs https://crater.uverse.dev FULL_SITE_COMMIT
const [origin, expectedCommit] = process.argv.slice(2);
assert.match(expectedCommit ?? '', /^[0-9a-f]{40}$/);
async function deploymentWasm() {
  const url = new URL('/deployment.json', origin);
  url.searchParams.set('verify', Date.now());
  const response = await fetch(url, {cache:'no-store'});
  assert.equal(response.status, 200);
  const deployment = await response.json();
  assert.equal(deployment.source_commit, expectedCommit);
  assert.match(deployment.wasm_sha256, /^[0-9a-f]{64}$/);
  return deployment.wasm_sha256;
}
const expectedWasm = await deploymentWasm();
const proof = JSON.parse(await readFile(new URL('../../benchmarks/reports/runs/2026-11-18-windows-w17-construction-after-seed/site.json', import.meta.url)));
const assetPattern = /^\/(?:assets\/crater\.worker-[^/]+\.js|live\/pkg\/crater_wasm(?:\.js|_bg\.wasm))$/;
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const browser = await chromium.launch({
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? {executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE}
    : {channel:'chrome'}),
  headless:true,
  args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-webgpu'],
});
const errors = [], warnings = [], viewports = [];
try {
  for (const [width,height,isMobile] of [[1340,900,false],[390,844,true]]) {
    const ctx = await browser.newContext({viewport:{width,height},deviceScaleFactor:1,isMobile,hasTouch:isMobile});
    const page = await ctx.newPage();
    const assets = new Map(), bodies = [];
    ctx.on('response', res => {
      const path = new URL(res.url()).pathname;
      if (!assetPattern.test(path) || res.request().method() !== 'GET') return;
      bodies.push(res.body().then(bytes => {
        assert.equal(res.status(), 200, path);
        const sha = digest(bytes);
        assert.equal(assets.get(path) ?? sha, sha, path);
        assets.set(path, sha);
      }).catch(error => errors.push(error.message)));
    });
    page.on('pageerror',err=>errors.push(err.message));
    page.on('console',msg=>{if(msg.type()==='error') errors.push(msg.text()); if(msg.type()==='warning') warnings.push(msg.text());});
    await page.goto(origin+'/docs/construction/',{waitUntil:'domcontentloaded'});
    await page.getByRole('heading',{name:'Construction',exact:true}).waitFor();
    assert.equal(await page.getByRole('heading',{name:'Earlier cylinder and plane measurements'}).count(),1);
    const table=page.locator('table').filter({has:page.getByRole('rowheader',{name:'Grid plane, Giant',exact:true})});
    assert.deepEqual(await table.locator('thead th').allTextContents(),['Case','Crater CPU','GPU','GPU → CPU','Fastest competitor']);
    const historical=await table.locator('tbody tr').allTextContents();
    assert.equal(historical.length,8);
    assert.ok(historical.every(row=>row.includes('n/an/a') && row.includes('Trueform')));
    assert.ok((await page.locator('body').innerText()).includes('One indexed, centred cube per call'));
    if(isMobile) {
      await page.getByRole('button',{name:'Show 3D preview',exact:true}).click();
      await page.locator('[data-preview-frame]').evaluate(el=>el.scrollIntoView({block:'center'}));
      await page.locator('[data-viewer-status] .live-figures').filter({hasText:/ms · .+ fps/}).waitFor();
    }
    const cylinder=page.getByRole('radio',{name:'Cylinder',exact:true});
    const grid=page.getByRole('radio',{name:'Grid plane',exact:true});
    const caps=page.getByRole('switch',{name:'Caps',exact:true});
    const segments=page.getByRole('slider',{name:'Segments',exact:true});
    const activate = control => isMobile ? control.tap() : control.click();
    const states={};
    async function status(key,needle) {
      await page.locator('[data-preview-frame]').evaluate(el=>el.scrollIntoView({block:'center'}));
      if (!isMobile) await page.locator('[data-preview-frame]').hover({position:{x:20,y:20}});
      try {
        await page.waitForFunction(n=>document.querySelector('.live-readout')?.textContent.includes(n),needle,{timeout:15000});
      } catch(e) {
        const observed=await page.evaluate(()=>({
          readout:document.querySelector('.live-readout')?.innerText,
          mode:document.querySelector('[data-viewer-modes] [aria-pressed="true"]')?.getAttribute('aria-label'),
          options:[...document.querySelectorAll('.control')].map(row=>[row.querySelector('label')?.innerText,row.querySelector('output')?.innerText]),
        }));
        throw Error(JSON.stringify({key,expected:needle,width,observed,states,errors,warnings}));
      }
      states[key]=await page.locator('.live-readout .live-context').textContent();
    }
    async function count(n) {
      await page.locator('[data-preview-frame]').evaluate(el=>el.scrollIntoView({block:'center'}));
      if (!isMobile) await page.locator('[data-preview-frame]').hover({position:{x:20,y:20}});
      await page.waitForFunction(()=>[...document.querySelectorAll('[data-auto]')].some(el=>Number(el.dataset.auto)===0),null,{timeout:8000});
      await segments.focus();
      await segments.press('Home');
      for(let x=6;x<n;x++) await segments.press('ArrowRight');
      assert.equal(Number(await segments.inputValue()),n);
    }
    await activate(cylinder);
    await count(12);
    if(await caps.getAttribute('aria-checked')!=='true') await activate(caps);
    await status('capped','cylinder · 26 vertices · 48 triangles · closed');
    await activate(caps);
    await count(12);
    await status('uncapped','cylinder · 24 vertices · 24 triangles · 24 boundary edges');
    await activate(grid);
    await status('grid12','grid plane · 91 vertices · 144 triangles · 36 boundary edges');
    await count(10);
    await status('grid10','grid plane · 66 vertices · 100 triangles · 30 boundary edges');
    await page.locator('.live-readout').scrollIntoViewIfNeeded();
    const readoutOverflow = await page.locator('.live-readout .live-context').evaluate(el => el.scrollWidth - el.clientWidth);
    assert.ok(readoutOverflow <= 1);
    const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
    assert.ok(overflow<=1);
    const play = await page.locator('.live-play').boundingBox();
    const readout = await page.locator('.live-readout').boundingBox();
    if (play) assert.ok(play.x + play.width <= readout.x || play.y + play.height <= readout.y, 'pause button clears the readout');
    await Promise.all(bodies);
    assert.equal(assets.size, 3, JSON.stringify([...assets.keys()]));
    assert.equal(assets.get('/live/pkg/crater_wasm_bg.wasm'), expectedWasm);
    for (const [path, sha] of assets) {
      const url = new URL(path, origin);
      url.searchParams.set('verify', expectedCommit);
      const response = await fetch(url, {cache:'no-store'});
      assert.equal(response.status, 200, path);
      assert.equal(digest(Buffer.from(await response.arrayBuffer())), sha, path);
    }
    const geometry = await page.evaluate(async () => {
      const mod = await import('/live/pkg/crater_wasm.js');
      await mod.default({module_or_path:'/live/pkg/crater_wasm_bg.wasm'});
      async function describe(mesh) {
        async function sha(bytes) {
          return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), v => v.toString(16).padStart(2, '0')).join('');
        }
        return {
          vertices: mesh.positions.length / 3,
          faces: mesh.indices.length / 3,
          positions: await sha(mesh.positions), indices: await sha(mesh.indices),
        };
      }
      const cylinders = [];
      for (const capped of [false, true]) {
        cylinders.push({capped, ...await describe(mod.generateCylinder(0.75, 2, 7, 2, capped))});
      }
      return {cylinders, grid: await describe(mod.generatePlane(2, 1, 4, 2))};
    });
    assert.deepEqual(geometry, proof.direct_geometry);
    await Promise.all(bodies);
    viewports.push({width,height,states,historical,assets:Object.fromEntries(assets),geometry,overflow,readoutOverflow});
    await ctx.close();
  }
  assert.deepEqual(errors,[]);
  assert.equal(await deploymentWasm(), expectedWasm, 'deployment still current');
  console.log(JSON.stringify({origin, source_commit:expectedCommit, wasm_sha256:expectedWasm, viewports, errors, warnings}, null, 2));
} finally {
  await browser.close();
}
