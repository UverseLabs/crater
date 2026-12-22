// Site screenshots and the rendered brand images, from a running site:
//   node scripts/screenshots.mjs [base URL]          → screenshots/*.png
//   node scripts/screenshots.mjs --brand [base URL]  → public/apple-touch-icon.png
// The sharing card (public/og.jpg) has its own generator: `npm run cover`.
// Headless Chromium on SwiftShader: WebGL plates render and CPU live modes
// run; the Boolean shows its replay (no WebGPU headless).
import { chromium } from 'playwright-core';
import { mkdirSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const brand = args.includes('--brand');
const base = args.find((a) => !a.startsWith('--')) ?? 'http://127.0.0.1:5180';

const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const browser = await chromium.launch({
  executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});

async function shot(name, url, viewport, { full = false, wait = 4000, scrollTo = null, prepare = null, out = 'screenshots' } = {}) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  await page.goto(`${base}${url}`, { waitUntil: 'networkidle' });
  if (scrollTo) await page.locator(scrollTo).first().scrollIntoViewIfNeeded();
  if (prepare) await page.evaluate(prepare);
  await page.waitForTimeout(wait);
  mkdirSync(join(site, out), { recursive: true });
  const path = join(site, out, name);
  await page.screenshot({ path, fullPage: full });
  await page.close();
  console.log(path);
}

if (brand) {
  // Touch icon: the mark, white on black, with the iOS safe margin.
  const mark = readFileSync(join(site, 'public/brand/crater-mark-white.svg'), 'utf8');
  const page = await browser.newPage({ viewport: { width: 180, height: 180 } });
  await page.setContent(
    `<body style="margin:0;width:180px;height:180px;background:#000;display:grid;place-items:center">` +
      `<div style="width:112px;height:112px">${mark.replace(/width="64" height="64"/, 'width="112" height="112"')}</div></body>`,
  );
  await page.screenshot({ path: join(site, 'public/apple-touch-icon.png') });
  console.log(join(site, 'public/apple-touch-icon.png'));
} else {
  const desktop = { width: 1440, height: 900 };
  const phone = { width: 390, height: 844 };
  await shot('home-hero-desktop.png', '/', desktop);
  await shot('home-full-desktop.png', '/', desktop, { full: true, wait: 6000 });
  await shot('home-modes-desktop.png', '/', desktop, { scrollTo: '#modes' });
  await shot('home-plates-desktop.png', '/', desktop, { scrollTo: '#plates', wait: 6000 });
  await shot('home-compare-desktop.png', '/', desktop, { scrollTo: '#compare' });
  await shot('home-hero-phone.png', '/', phone);
  await shot('home-full-phone.png', '/', phone, { full: true, wait: 6000 });
  await shot('docs-booleans-desktop.png', '/docs/#booleans', desktop);
  await shot('docs-adjacency-desktop.png', '/docs/#adjacency', desktop);
  await shot('docs-cleanup-desktop.png', '/docs/#cleanup', desktop, { wait: 5000 });
  await shot('docs-adjacency-phone.png', '/docs/#adjacency', phone);
  await shot('brand-desktop.png', '/brand/', desktop, { full: true });
  await shot('brand-phone.png', '/brand/', phone);
}
await browser.close();
