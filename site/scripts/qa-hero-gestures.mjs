// QA of the home hero's gestures on a real GPU:
//   node scripts/qa-hero-gestures.mjs OUT_DIR [base URL]
// PART=desktop (default): the tool following the cursor, a held press
// growing it, eleven placed visitors (the oldest eases out), and a drag
// across the headline (nothing may be selected). MODE=gpu|nowebgpu.
// PART=phone: a 390 x 844 touch phone on the GPU lane; the canvas size,
// a tap and a long press. Hold the GPU lock while it runs.
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const mode = process.env.MODE ?? 'gpu';
const part = process.env.PART ?? 'desktop';

const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'];
if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
else args.push('--disable-features=WebGPU,Vulkan');
if (process.env.SOFT) args.splice(0, args.length, '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
const phone = part === 'phone';
const context = await browser.newContext(
  phone ? { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true } : { viewport: { width: 1440, height: 1000 } },
);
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
page.on('console', (m) => ['error', 'warning'].includes(m.type()) && logs.push(`[${m.type()}] ${m.text()}`));
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
await page.goto(base + '/', { waitUntil: 'load' });
await wait(5500);
const state = () =>
  page.evaluate(() => {
    const lanes = document.querySelector('[data-hero-lanes]');
    const gpu = document.querySelector('.hero-canvas--gpu');
    const r = gpu?.getBoundingClientRect();
    return {
      lanes: lanes?.hidden ? 'hidden' : [...(lanes?.querySelectorAll('button') ?? [])].map((b) => `${b.textContent}${b.getAttribute('aria-pressed') === 'true' ? '*' : ''}`).join(' | '),
      figures: document.querySelector('[data-hero-figures]')?.textContent ?? '',
      gpuCanvas: gpu ? { hidden: gpu.hidden, css: r ? `${Math.round(r.width)}x${Math.round(r.height)}` : null } : null,
      cpuCanvas: (() => {
        const c = document.querySelector('#hero-canvas');
        return c ? `${c.width}x${c.height} hidden=${c.hidden}` : null;
      })(),
    };
  });
const hero = await page.$('.hero');
const box = await hero.boundingBox();
const at = (fx, fy) => [box.x + box.width * fx, box.y + box.height * fy];
const shot = (name) => (phone ? page.screenshot({ path: join(out, `${mode}-${part}-${name}.png`) }) : hero.screenshot({ path: join(out, `${mode}-${part}-${name}.png`) }));
const result = { mode, part, start: await state() };

if (!phone) {
  // 1. The tool follows the cursor.
  for (const [i, [fx, fy]] of [
    [0.7, 0.45],
    [0.84, 0.6],
  ].entries()) {
    await page.mouse.move(...at(fx, fy), { steps: 6 });
    await wait(450);
    await shot(`cursor${i + 1}`);
  }
  // 2. A held press grows (and morphs) the tool.
  await page.mouse.move(...at(0.76, 0.5), { steps: 4 });
  await wait(300);
  await page.mouse.down();
  for (const ms of [300, 900, 1700]) {
    await wait(ms - (ms === 300 ? 0 : ms === 900 ? 300 : 900));
    await shot(`hold${ms}`);
  }
  await page.mouse.up();
  await wait(1200);
  await shot('hold-released');
  // 3. Eleven quick clicks place eleven visitors; the oldest eases out.
  const spots = [];
  for (let i = 0; i < 11; i++) spots.push([0.68 + 0.17 * ((i * 0.37) % 1), 0.36 + 0.34 * ((i * 0.61) % 1)]);
  for (let i = 0; i < 11; i++) {
    await page.mouse.click(...at(...spots[i]));
    await wait(i === 9 ? 900 : 380);
    if (i === 9) await shot('placed10');
  }
  await wait(150);
  await shot('placed11-0');
  await wait(1500);
  await shot('placed11-1500');
  // 4. A drag across the headline selects nothing.
  const h1 = await (await page.$('#hero-title')).boundingBox();
  await page.mouse.move(h1.x + 4, h1.y + h1.height * 0.3);
  await page.mouse.down();
  await page.mouse.move(h1.x + h1.width - 4, h1.y + h1.height * 0.7, { steps: 12 });
  await page.mouse.up();
  result.headlineSelection = await page.evaluate(() => window.getSelection()?.toString() ?? '');
  // A drag from outside the hero into the headline (the usual way text is selected).
  await page.mouse.move(h1.x + h1.width / 2, Math.max(2, box.y - 30));
  await page.mouse.down();
  await page.mouse.move(h1.x + h1.width - 4, h1.y + h1.height * 0.7, { steps: 12 });
  await page.mouse.up();
  result.headlineSelectionFromAbove = await page.evaluate(() => window.getSelection()?.toString() ?? '');
  await shot('after-drag');
} else {
  await shot('start');
  const cdp = await context.newCDPSession(page);
  const touch = async (type, x, y) =>
    cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y, id: 1, radiusX: 4, radiusY: 4, force: 1 }] });
  // A long press grows the tool.
  const [lx, ly] = [170, 300];
  await touch('touchStart', lx, ly);
  await wait(500);
  await shot('press500');
  await wait(900);
  await shot('press1400');
  await touch('touchEnd');
  await wait(1200);
  await shot('press-released');
  // A tap places a visitor.
  const [tx, ty] = [240, 215]; // the body sits above the headline on a phone
  await page.touchscreen.tap(tx, ty);
  await wait(900);
  await shot('tap');
  result.selection = await page.evaluate(() => window.getSelection()?.toString() ?? '');
}
await wait(400);
result.end = await state();
result.logs = logs.filter((l) => !/X3595|GPU stall due to ReadPixels/.test(l)).slice(0, 12);
console.log(JSON.stringify(result));
await browser.close();
