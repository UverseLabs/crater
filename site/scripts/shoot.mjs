// Screenshot helper: node scripts/shoot.mjs URL OUT.png [width] [height] [full|clip:y] [wait ms]
// Uses the locally installed Playwright Chromium (headless). WebGL runs on
// the software rasterizer there, which keeps these checks off the shared GPU.
import { chromium } from 'playwright-core';
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [url, out, width = '1440', height = '900', mode = 'viewport', wait = '2500'] = process.argv.slice(2);

function findChromium() {
  if (process.env.CHROMIUM_PATH) return process.env.CHROMIUM_PATH;
  const root = join(process.env.LOCALAPPDATA ?? '', 'ms-playwright');
  const dirs = existsSync(root) ? readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse() : [];
  for (const d of dirs) {
    const exe = join(root, d, 'chrome-win64', 'chrome.exe');
    if (existsSync(exe)) return exe;
  }
  throw new Error('No Playwright Chromium found; set CHROMIUM_PATH');
}

const browser = await chromium.launch({
  executablePath: findChromium(),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
const scale = Number(process.env.DPR ?? 1);
const page = await browser.newPage({
  viewport: { width: Number(width), height: Number(height) },
  deviceScaleFactor: scale,
  isMobile: Number(width) < 600,
  hasTouch: Number(width) < 600,
});
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && console.log(`[${m.type()}] ${m.text()}`));
page.on('pageerror', (e) => console.log(`[pageerror] ${e.message}`));
await page.goto(url, { waitUntil: 'networkidle' });
if (mode.startsWith('scroll:')) {
  const y = Number(mode.slice(7));
  await page.evaluate((y) => window.scrollTo(0, y), y);
} else if (mode.startsWith('el:')) {
  await page.locator(mode.slice(3)).first().scrollIntoViewIfNeeded();
}
await page.waitForTimeout(Number(wait));
if (mode === 'full') {
  // Scroll through so lazy plates initialise, then capture the whole page.
  const total = await page.evaluate(() => document.documentElement.scrollHeight);
  for (let y = 0; y < total; y += 600) {
    await page.evaluate((y) => window.scrollTo(0, y), y);
    await page.waitForTimeout(350);
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(Number(wait));
  await page.screenshot({ path: out, fullPage: true });
} else if (mode.startsWith('el:')) {
  await page.locator(mode.slice(3)).first().screenshot({ path: out });
} else {
  await page.screenshot({ path: out });
}
await browser.close();
console.log(`saved ${out}`);
