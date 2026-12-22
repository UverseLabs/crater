// Smoke test for live plates: node scripts/check-live.mjs OUT_DIR [base URL]
// Headless Chromium on SwiftShader has no WebGPU, so this checks the CPU
// modes and the baked fallback (the Boolean needs WebGPU). Real-GPU checks
// happen in a browser with WebGPU.
import { chromium } from 'playwright-core';
import { readdirSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const browser = await chromium.launch({
  executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
page.on('console', (m) => ['error', 'warning', 'info'].includes(m.type()) && console.log(`[${m.type()}] ${m.text()}`));
page.on('pageerror', (e) => console.log(`[pageerror] ${e.message}`));

const readouts = () => page.$$eval('.live-readout', (els) => els.map((e) => e.textContent));

const ids = (process.env.PAGES ?? 'overview,modes,exactness,booleans,segmentation,geodesic,slice,cleanup,orientation,distance,minkowski,levelset,crease,components,adjacency,sampling,rays,icp,collision,offset').split(',');
for (const id of ids) {
  await page.goto(`${base}/docs/#${id}`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(Number(process.env.WAIT ?? 6000));
  const box = await page.$eval('[data-preview-frame]', (e) => {
    const r = e.getBoundingClientRect();
    return { x: r.x, y: r.y, w: r.width, h: r.height };
  });
  console.log(`docs ${id} autoplay:`, JSON.stringify(await readouts()));
  await page.mouse.move(box.x + box.w * 0.7, box.y + box.h * 0.3);
  await page.waitForTimeout(1200);
  console.log(`docs ${id} steered:`, JSON.stringify(await readouts()));
  if (out) await page.screenshot({ path: join(out, `live-docs-${id}.png`) });
}

await page.goto(`${base}/#plates`, { waitUntil: 'networkidle' });
for (const tile of await page.$$('figure.tile[data-live]')) {
  await tile.scrollIntoViewIfNeeded();
  await page.waitForTimeout(Number(process.env.WAIT ?? 6000));
  const id = await tile.getAttribute('data-live');
  console.log(`home ${id}:`, JSON.stringify(await tile.$eval('.live-readout', (e) => e.textContent).catch(() => '(no readout)')));
}
if (out) await page.screenshot({ path: join(out, 'live-home.png') });
await browser.close();
