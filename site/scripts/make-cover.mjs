// The sharing card: public/og.jpg (1200 x 630, JPEG: the moon is too detailed for a small PNG), from the composition page
// scripts/cover/index.html, which uses the site's own fonts, logo and hero
// moon and prints the proof lines `cover.lines` of crater.json.
//
//   npm run cover                 start a dev server, render, write the files
//   node scripts/make-cover.mjs http://127.0.0.1:5180    use a running dev server
//
// Writes public/og.jpg and data/cover.json (the lines baked into the image).
// `npm run build` compares data/cover.json with crater.json and refuses a
// card whose figures are out of date; rerun this after `npm run data`.
// Headless Chromium on SwiftShader: the moon is carved on the CPU lane.
import { chromium } from 'playwright-core';
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const IMAGE = 'public/og.jpg';
const QUALITY = 90;
const WIDTH = 1200;
const HEIGHT = 630;
const MAX_BYTES = 300 * 1024;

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

// A running dev server, or one of our own on a free port.
let base = process.argv[2];
let server;
if (!base) {
  const { createServer } = await import('vite');
  server = await createServer({ root: site, logLevel: 'error', server: { host: '127.0.0.1', port: 5289, strictPort: false } });
  await server.listen();
  base = server.resolvedUrls.local[0].replace(/\/$/, '');
}

const browser = await chromium.launch({
  executablePath: findChromium(),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
try {
  const page = await browser.newPage({ viewport: { width: WIDTH, height: HEIGHT }, deviceScaleFactor: 1 });
  const problems = [];
  page.on('pageerror', (e) => problems.push(e.message));
  // The finer body at full render quality: this is one frame, not a live page.
  await page.goto(`${base}/scripts/cover/?quality=high&heroLevel=6`, { waitUntil: 'networkidle' });
  await page.waitForSelector('[data-cover].is-lit', { timeout: 60_000 });
  if (await page.evaluate(() => document.querySelector('[data-cover]').classList.contains('is-still'))) {
    throw new Error('the moon was not carved: build the wasm package first (`npm run wasm`), see UPDATING.md');
  }
  await page.evaluate(() => document.fonts.ready);
  // Let the albedo map arrive and a field of craters land.
  await page.waitForTimeout(Number(process.env.COVER_WAIT ?? 14_000));
  if (problems.length) throw new Error(`the cover page reported: ${problems.join(' | ')}`);

  const lines = await page.$$eval('[data-cover-line]', (els) => els.map((e) => e.textContent.trim()));
  const expected = JSON.parse(readFileSync(join(site, 'src/data/crater.json'), 'utf8')).cover.lines;
  if (JSON.stringify(lines) !== JSON.stringify(expected)) {
    throw new Error(`the page printed ${JSON.stringify(lines)}, crater.json has ${JSON.stringify(expected)}: run \`npm run data\` first`);
  }

  await page.screenshot({ path: join(site, IMAGE), type: 'jpeg', quality: QUALITY, clip: { x: 0, y: 0, width: WIDTH, height: HEIGHT } });
  const bytes = statSync(join(site, IMAGE)).size;
  if (bytes > MAX_BYTES) throw new Error(`${IMAGE} is ${(bytes / 1024).toFixed(0)} KB, over the ${MAX_BYTES / 1024} KB budget for a sharing card`);
  writeFileSync(join(site, 'data/cover.json'), JSON.stringify({ image: IMAGE, width: WIDTH, height: HEIGHT, lines }, null, 2) + '\n');
  console.log(`make-cover: ${IMAGE} (${WIDTH} x ${HEIGHT}, ${(bytes / 1024).toFixed(0)} KB) with ${JSON.stringify(lines)}; wrote data/cover.json.`);
} finally {
  await browser.close();
  await server?.close();
}
