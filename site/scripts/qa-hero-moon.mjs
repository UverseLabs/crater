// Stills of the home hero's Moon, at rest and while it turns:
//   node scripts/qa-hero-moon.mjs OUT_DIR [base URL] [tag]
// Saves the hero at 1440x900 (DPR 1 and 2) and 390x844 (DPR 3) with motion
// reduced (the body at rest, near side to the viewer), then frames while a
// drag turns the body and it eases back. MODE=gpu|nowebgpu (default
// nowebgpu); software rendering unless REAL=1 (hold the GPU lock then).
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5230', tag = 'after'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const mode = process.env.MODE ?? 'nowebgpu';
const real = !!process.env.REAL;
const only = process.env.ONLY ?? 'rest,turn';

const args = real
  ? ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu-rasterization']
  : ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
else args.push('--disable-features=WebGPU,Vulkan');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
const logs = [];

async function open(width, height, dpr, reduce) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: dpr, reducedMotion: reduce ? 'reduce' : 'no-preference' });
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
  page.on('console', (m) => ['error', 'warning'].includes(m.type()) && logs.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
  await page.goto(base + '/', { waitUntil: 'load' });
  return { context, page };
}

const lanes = (page) =>
  page.evaluate(() => [...(document.querySelectorAll('[data-hero-lanes] button[aria-disabled="false"]') ?? [])].map((b) => `${b.getAttribute('aria-label')}${b.getAttribute('aria-pressed') === 'true' ? '*' : ''}`).join(' '));

if (only.includes('rest')) {
  for (const [w, h, dpr] of [
    [1440, 900, 1],
    [1440, 900, 2],
    [390, 844, 3],
  ]) {
    const { context, page } = await open(w, h, dpr, true);
    await wait(real ? 5000 : 9000);
    await page.locator('.hero').screenshot({ path: join(out, `${tag}-${mode}-rest-${w}x${h}@${dpr}.png`) });
    console.log(`${w}x${h}@${dpr}`, await lanes(page));
    await context.close();
  }
}

if (only.includes('turn')) {
  const { context, page } = await open(1440, 900, 1, false);
  await wait(real ? 5000 : 9000);
  const hero = await page.$('.hero');
  const box = await hero.boundingBox();
  // Drag the body a quarter turn west, let go, and watch it come back.
  const x = box.x + box.width * 0.72, y = box.y + box.height * 0.5;
  await page.mouse.move(x, y);
  await page.mouse.down({ button: 'right' });
  for (let i = 1; i <= 12; i++) await page.mouse.move(x + i * 18, y + i * 3);
  await page.mouse.up({ button: 'right' });
  await page.mouse.move(box.x + 10, box.y + box.height - 10);
  for (let i = 0; i < 6; i++) {
    await page.locator('.hero').screenshot({ path: join(out, `${tag}-${mode}-turn-${i}.png`) });
    await wait(real ? 1500 : 2500);
  }
  await context.close();
}
await browser.close();
console.log(logs.length ? logs.join('\n') : 'console: clean');
