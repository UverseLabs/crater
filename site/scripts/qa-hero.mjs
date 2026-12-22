// Quick QA of the home hero's lanes and impactor shapes on a real GPU:
//   node scripts/qa-hero.mjs OUT_DIR [base URL]
// Runs twice, with WebGPU and without (navigator.gpu removed from the page
// and its workers). Prints the lane buttons, the readout and the console,
// and saves the hero after each of four clicks on the body (each click
// drops the next impactor shape). Hold the GPU lock while it runs.
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

for (const mode of (process.env.MODES ?? 'gpu,nowebgpu').split(',')) {
  const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'];
  if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
  else args.push('--disable-features=WebGPU,Vulkan');
  // SOFT=1: software rendering, for iterating without the shared GPU.
  if (process.env.SOFT) args.splice(0, args.length, '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader');
  const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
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
  page.on('console', (m) => ['error', 'warning', 'info'].includes(m.type()) && logs.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
  await page.goto(base + '/', { waitUntil: 'load' });
  await wait(5000);
  const state = () =>
    page.evaluate(() => {
      const lanes = document.querySelector('[data-hero-lanes]');
      return {
        lanesHidden: lanes?.hidden ?? null,
        lanes: [...(lanes?.querySelectorAll('button') ?? [])].map((b) => `${b.textContent}${b.getAttribute('aria-pressed') === 'true' ? '*' : ''}`),
        figures: document.querySelector('[data-hero-figures]')?.textContent ?? '',
        context: document.querySelector('[data-hero-context]')?.textContent ?? '',
      };
    });
  const hero = await page.$('.hero');
  const box = await hero.boundingBox();
  const before = await state();
  await hero.screenshot({ path: join(out, `${mode}-hero-0.png`) });
  // The body sits right of centre; click around its middle, a little apart.
  const spots = [
    [0.76, 0.5],
    [0.82, 0.42],
    [0.72, 0.58],
    [0.8, 0.62],
  ];
  for (let i = 0; i < spots.length; i++) {
    const [fx, fy] = spots[i];
    await page.mouse.move(box.x + box.width * fx, box.y + box.height * fy);
    await wait(500);
    await hero.screenshot({ path: join(out, `${mode}-hero-hover${i + 1}.png`) });
    await page.mouse.click(box.x + box.width * fx, box.y + box.height * fy);
    await wait(1400);
    await hero.screenshot({ path: join(out, `${mode}-hero-${i + 1}.png`) });
  }
  const after = await state();
  console.log(JSON.stringify({ mode, before, after, logs: logs.slice(0, 12) }));
  await browser.close();
}
