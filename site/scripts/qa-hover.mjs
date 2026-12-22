// Hover-to-play QA for the home cards:
//   MODE=gpu|nowebgpu TILE=geodesic node scripts/qa-hover.mjs OUT_DIR [base URL]
// Idle frames (should be identical, no compute), a hover captured every 100 ms
// (the motion should accelerate), then a leave captured every 100 ms (it
// should decelerate and hold). Prints mean frame differences and worker calls.
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5195'] = process.argv.slice(2);
const mode = process.env.MODE ?? 'gpu';
const tile = process.env.TILE ?? 'geodesic';
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist'];
if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
else args.push('--disable-features=WebGPU,Vulkan');
if (process.env.SOFT) args.splice(0, args.length, '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
await context.addInitScript(() => {
  if (!globalThis.__calls) globalThis.__calls = 0;
  const post = Worker.prototype.postMessage;
  Worker.prototype.postMessage = function (...a) {
    if (a[0]?.req && !['init', 'mesh'].includes(a[0].req.op)) globalThis.__calls++;
    return post.apply(this, a);
  };
  if (new URLSearchParams(location.search).get('nogpu')) delete Navigator.prototype.gpu;
});
if (mode !== 'gpu') {
  await context.addInitScript(() => { delete Navigator.prototype.gpu; });
  await context.route(/crater\.worker/, async (route) => {
    const r = await route.fetch();
    await route.fulfill({ response: r, body: `delete WorkerNavigator.prototype.gpu;\n${await r.text()}` });
  });
}
const page = await context.newPage();
const logs = [];
page.on('console', (m) => /Crater|error/i.test(m.text()) && logs.push(m.text().slice(0, 140)));
const differ = await browser.newPage();
const diff = (a, b) =>
  differ.evaluate(
    async ([a, b]) => {
      const load = async (s) => createImageBitmap(await (await fetch(`data:image/png;base64,${s}`)).blob());
      const [x, y] = await Promise.all([load(a), load(b)]);
      const c = new OffscreenCanvas(x.width, x.height).getContext('2d');
      c.drawImage(x, 0, 0);
      const p = c.getImageData(0, 0, x.width, x.height).data;
      c.clearRect(0, 0, x.width, x.height);
      c.drawImage(y, 0, 0);
      const q = c.getImageData(0, 0, x.width, x.height).data;
      let s = 0;
      for (let i = 0; i < p.length; i += 4) s += Math.abs(p[i] - q[i]) + Math.abs(p[i + 1] - q[i + 1]) + Math.abs(p[i + 2] - q[i + 2]);
      return s / ((p.length / 4) * 3);
    },
    [a.toString('base64'), b.toString('base64')],
  );
await page.goto(`${base}/`, { waitUntil: 'networkidle' });
const host = await page.$(`figure.tile[data-live="${tile}"]`);
await host.scrollIntoViewIfNeeded();
await page.mouse.move(2, 2);
await page.waitForTimeout(6000);
const calls = () => page.evaluate(() => globalThis.__calls);
const readout = () => host.$eval('.live-readout', (e) => e.textContent.trim()).catch(() => '');
const shots = [];
const box0 = await host.boundingBox();
const stamps = [];
const rates = [];
const start = Date.now();
const snap = async (name) => {
  const b = await page.screenshot({ clip: box0, type: 'jpeg', quality: 55 });
  stamps.push(Date.now() - start);
  rates.push(Number(await host.evaluate((e) => e.querySelector('.plate-frame')?.dataset.rate ?? 0)));
  writeFileSync(join(out, `${mode}-${tile}-${name}.jpg`), b);
  return b;
};
const idle = [];
const c0 = await calls();
for (let i = 0; i < 5; i++) { idle.push(await snap(`idle${i}`)); await page.waitForTimeout(300); }
const c1 = await calls();
const idleDiffs = [];
for (let i = 1; i < idle.length; i++) idleDiffs.push(Number((await diff(idle[i - 1], idle[i])).toFixed(2)));
const idleReadout = await readout();
const box = await host.boundingBox();
// Hover: enter the card at its edge, then keep the pointer still (no steering yet).
const t0 = Date.now();
await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.97, { steps: 2 });
const up = [];
for (let i = 0; i < 14; i++) { up.push(await snap(`up${String(i).padStart(2, '0')}`)); await page.waitForTimeout(100); }
const upDiffs = [];
for (let i = 1; i < up.length; i++) upDiffs.push(Number((await diff(up[i - 1], up[i])).toFixed(2)));
const playReadout = await readout();
const c2 = await calls();
await page.mouse.move(2, 2);
const down = [];
for (let i = 0; i < 14; i++) { down.push(await snap(`down${String(i).padStart(2, '0')}`)); await page.waitForTimeout(100); }
await page.waitForTimeout(800);
const held = await snap('held');
const downDiffs = [];
for (let i = 1; i < down.length; i++) downDiffs.push(Number((await diff(down[i - 1], down[i])).toFixed(2)));
downDiffs.push(Number((await diff(down[down.length - 1], held)).toFixed(2)));
const c3 = await calls();
await page.waitForTimeout(1000);
const held2 = await snap('held2');
const c4 = await calls();
console.log(JSON.stringify({ stamps: stamps.slice(5, 19), rates: rates.slice(5),  tile, mode, idleDiffs, idleCalls: c1 - c0, idleReadout, upDiffs, playReadout, downDiffs, heldDiff: Number((await diff(held, held2)).toFixed(2)), callsWhileHeld: c4 - c3, logs: logs.slice(-6) }));
await browser.close();
