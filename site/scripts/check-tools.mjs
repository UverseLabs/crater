// Opens every tool page in Chrome with its sample and with a file, and reports
// what the page says. Fails on an error, an empty result or a console error.
//
//   CHROMIUM_PATH=/path/to/chrome node scripts/check-tools.mjs [url] [slug …]
//
// The url is a running `npm run dev` (the default) or a served build.
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const [base = 'http://127.0.0.1:5180', ...only] = process.argv.slice(2);
const { createServer } = await import('vite');
const loader = await createServer({ configFile: false, root: site, logLevel: 'error', optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true, watch: null, ws: false, hmr: false }, appType: 'custom' });
const { tools } = await loader.ssrLoadModule('/src/tools/catalog.ts');
await loader.close();

const shots = process.env.SHOTS;
if (shots) mkdirSync(shots, { recursive: true });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
let failed = 0;
const check = async (tool) => {
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 }, acceptDownloads: true });
  const errors = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(`${base}/tools/${tool.slug}/`);
  const settled = () => page.waitForSelector('.tool[data-state]:not(.is-busy)', { timeout: 15_000 }).catch(() => errors.push('never ready'));
  await settled();
  await page.waitForTimeout(700);
  if (tool.id === 'align') {
    await page.click('.tool-run');
    await page.waitForFunction(() => document.querySelector('.tool-status').textContent.startsWith('Fitted'), undefined, { timeout: 10_000 }).catch(() => errors.push('Align gave no result'));
  }
  const read = () => page.evaluate(() => ({ status: document.querySelector('.tool-status').textContent, time: document.querySelector('.tool-time').textContent, rows: document.querySelector('.tool-rows').innerText.replace(/\s+/g, ' ') }));
  const result = await read();
  if (tool.id === 'units') {
    // Type a width, then drag the origin along X.
    const fields = page.locator('.tool-settings .fields input');
    const read = () => fields.evaluateAll((all) => all.map((i) => Number(i.value)));
    const before = await read();
    await fields.nth(0).fill(String(before[0] * 3));
    await fields.nth(0).press('Enter');
    await page.waitForTimeout(200);
    const larger = await read();
    if (Math.abs(larger[3] - 3) > 0.001 || Math.abs(larger[2] / before[2] - 3) > 0.001) errors.push(`size: ${before} → ${larger}`);
    await fields.nth(4).fill('5');
    await fields.nth(4).press('Enter');
    await page.waitForTimeout(200);
    const text = await page.textContent('.tool-rows');
    if (!text.includes('Lowest corner') || (await page.getAttribute('[data-v="custom"]', 'aria-checked')) !== 'true') errors.push(`origin: ${text}`);
    if (!/^Grid \d+ (mm|cm|m)$/.test(await page.textContent('.grid-size'))) errors.push('no grid size');
  }
  let file = '';
  if (tool.id !== 'check') {
    const [download] = await Promise.all([page.waitForEvent('download', { timeout: 8000 }).catch(() => undefined), page.click('.tool-save .button--dark', { timeout: 5000 }).catch((e) => errors.push(e.message))]);
    file = download?.suggestedFilename() ?? '';
    if (!file) errors.push('nothing saved');
  }
  if (!result.time && !['convert', 'align', 'units'].includes(tool.id)) errors.push('no result');
  if (shots) await page.screenshot({ path: join(shots, `${tool.slug}.png`) });
  console.log(`${errors.length ? 'FAIL' : 'ok  '} ${tool.slug.padEnd(17)} ${result.time.padEnd(8)} ${file.padEnd(38)} ${result.status} ${result.rows}`);
  for (const e of errors) console.log(`       ${e.slice(0, 200)}`);
  if (errors.length) failed++;
  await page.close();
};
const list = tools.filter((t) => !only.length || only.includes(t.slug));
// Four at a time: one graphics card.
for (let i = 0; i < list.length; i += 4) await Promise.all(list.slice(i, i + 4).map(check));
await browser.close();
if (failed) process.exitCode = 1;
