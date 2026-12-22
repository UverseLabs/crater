// Stills of the hero's core cutaway: at rest, a fresh cut under the pointer,
// a six-frame sequence while the held tool grows and sinks, and the cut held
// down to the core.
//   node scripts/qa-hero-core.mjs OUT_DIR [base URL]
// Env: MODE gpu|nowebgpu (default nowebgpu), LANE resident|gpu|cpu (a lane
// button to press first), SIZES "1440x900@1,1440x900@2,390x844@3",
// SOFT=1 for software rendering (no shared GPU). Prints console errors and
// the hero's Boolean stats; exits 1 on a console error.
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5245'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const mode = process.env.MODE ?? 'nowebgpu';
const lane = process.env.LANE ?? '';
const sizes = (process.env.SIZES ?? '1440x900@1,1440x900@2,390x844@3').split(',');
const seq = !process.env.NOSEQ;

const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'];
if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
else args.push('--disable-features=WebGPU,Vulkan');
if (process.env.SOFT) args.splice(0, args.length, '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-features=WebGPU,Vulkan');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
let failed = false;
for (const size of sizes) {
  const [, w, h, dpr] = size.match(/(\d+)x(\d+)@(\d+)/).map(Number);
  const phone = w < 600;
  const context = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: dpr, isMobile: phone, hasTouch: phone });
  if (mode !== 'gpu') {
    await context.addInitScript(() => {
      delete Navigator.prototype.gpu;
    });
    await context.route(/\.worker/, async (route) => {
      const response = await route.fetch();
      const body = await response.text();
      await route.fulfill({ response, body: `delete WorkerNavigator.prototype.gpu;\n${body}` });
    });
  }
  const page = await context.newPage();
  const logs = [];
  // (The dev server's 403s for fonts outside its allow list are the worktree's
  // shared node_modules, not the page.)
  page.on('console', (m) => ['error', 'warning'].includes(m.type()) && !/status of 403|GPU stall due to ReadPixels/.test(m.text()) && logs.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
  await page.goto(base + '/', { waitUntil: 'load' });
  await wait(6500);
  if (lane) {
    const b = await page.$(`[data-hero-lanes] button[data-lane="${lane}"]`);
    if (b && await b.isEnabled()) await b.click();
    await wait(1500);
  }
  const tag = `${mode}${lane ? '-' + lane : ''}-${w}x${h}@${dpr}`;
  const shot = (name) => page.screenshot({ path: join(out, `${tag}-${name}.png`) });
  // The body's centre: the canvas's middle, shifted as the hero frames it.
  // A little up and left of the body's centre, where the sun lights the cut.
  const aim = phone ? [w * (Number(process.env.PX) || 0.46), h * (Number(process.env.PY) || 0.3)] : [w * 0.745, h * 0.46];
  const [cx, cy] = aim;
  await shot('rest');
  if (phone) {
    // A long press: the tool appears under the finger and grows.
    const cdp = await context.newCDPSession(page);
    const touch = (type) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x: aim[0], y: aim[1] }] });
    await touch('touchStart');
    await wait(350);
    await shot('fresh');
    for (let i = 0; i < (seq ? 6 : 0); i++) {
      await wait(350);
      await shot(`seq-${i}`);
    }
    await wait(2500);
    await shot('deep');
    await touch('touchEnd');
  } else {
    await page.mouse.move(cx + 200, cy + 300);
    await page.mouse.move(...aim, { steps: 8 });
    await wait(1400);
    await shot('fresh');
    await page.mouse.down();
    for (let i = 0; i < (seq ? 6 : 0); i++) {
      await wait(400);
      await shot(`seq-${i}`);
    }
    await wait(2600);
    await shot('deep');
    await page.mouse.up();
  }
  await wait(1200);
  const stats = await page.evaluate(() => {
    const s = window.__heroStats;
    return s ? JSON.stringify({ lane: s.lane, booleanMs: s.booleanMs, frameMs: s.frameMs, triangles: s.triangles, level: s.level }) : null;
  });
  const fig = await page.evaluate(() => document.querySelector('[data-hero-figures]')?.textContent ?? '');
  console.log(tag, 'stats', stats, '| readout', fig.replace(/\s+/g, ' ').slice(0, 160));
  const errors = logs.filter((l) => l.startsWith('[error]') || l.startsWith('[pageerror]'));
  if (errors.length) failed = true;
  for (const l of logs) console.log(' ', l);
  await context.close();
}
await browser.close();
process.exit(failed ? 1 : 0);
