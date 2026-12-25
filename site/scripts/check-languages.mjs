// Opens the tools in every language in Chrome, uses them, and fails when a
// text is still English, nothing is saved, or the page reports an error.
//
//   CHROMIUM_PATH=/path/to/chrome node scripts/check-languages.mjs [url]
//
// The url is a running `npm run dev` (the default) or a served build. With
// SHOTS=<folder> it also takes a picture of each page.
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const [base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
const loader = await createServer({ configFile: false, root: site, logLevel: 'error', optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true, watch: null, ws: false, hmr: false }, appType: 'custom' });
const { locales, languageGroups, LOCAL_TOOLS } = await loader.ssrLoadModule('/src/tools/locales.ts');
await loader.close();
const shots = process.env.SHOTS;
if (shots) mkdirSync(shots, { recursive: true });

// Common words of the tools' English that none of the other languages has.
const ENGLISH = /\b(the|and|with|your|this|open|save|model|cut|join|before|file|triangles?|holes?|closed|turned|removed|move|rotate|scale|parts?|sample|loading|working|shading|solid|close|size|keep|what|sphere|cube|fit)\b/i;
const ALLOWED = /^(Make an STL watertight|STL|Crater|Editor)$/;
// A cube with one side missing: Repair has a hole to close, Boolean must refuse it.
const corners = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]];
const faces = [[1, 4, 3, 2], [1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8]];
const openCube = { name: 'my open part.obj', mimeType: 'text/plain', buffer: Buffer.from([...corners.map((c) => `v ${c.join(' ')}`), ...faces.map((f) => `f ${f.join(' ')}`)].join('\n')) };

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
let failed = 0;
async function check(l, path, id) {
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 }, acceptDownloads: true });
  const errors = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(e.message));
  const response = await page.goto(`${base}${path}`);
  if (response.status() !== 200) errors.push(`status ${response.status()}`);
  const settled = async () => {
    await page.waitForSelector('.tool[data-state]:not(.is-busy)', { timeout: 15_000 }).catch(() => errors.push('never ready'));
    await page.waitForTimeout(700);
  };
  const english = async (when) => {
    if (l.code === 'en') return;
    const found = await page.evaluate(() => {
      const out = [];
      const root = document.querySelector('.tool');
      const walk = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
      for (let n = root; n; n = walk.nextNode()) {
        if ((n.nodeType === 1 ? n : n.parentElement).closest('[translate="no"]')) continue;
        if (n.nodeType === 3) out.push(n.nodeValue.trim());
        else for (const a of ['data-tip', 'aria-label', 'title', 'aria-valuetext']) if (n.hasAttribute(a)) out.push(n.getAttribute(a));
      }
      return out.filter(Boolean);
    });
    for (const text of new Set(found)) if (ENGLISH.test(text.replace(/Crater|Solid|“[^”]*”|«[^»]*»|„[^“]*“|「[^」]*」/g, '')) && !ALLOWED.test(text)) errors.push(`English ${when}: ${text}`);
  };
  let status = '';
  if (id) {
    await settled();
    await english('with the sample');
    if (shots) await page.screenshot({ path: join(shots, `${l.code}-${id}.png`), fullPage: true });
    const saved = page.waitForEvent('download', { timeout: 8000 }).catch(() => errors.push('nothing saved'));
    await page.click('.tool-save .button--dark', { timeout: 5000 }).catch((e) => errors.push(e.message));
    await saved;
    await page.waitForTimeout(100);
    await english('after saving');
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.click('.tool-slot button')]);
    await chooser.setFiles(openCube);
    await page.waitForTimeout(600);
    await settled();
    await english('with a file');
    if ((await page.textContent('.tool-slot b')) !== 'my open part') errors.push('the file name changed');
    status = await page.textContent('.tool-status');
    if (id !== 'convert' && !status) errors.push('no word about the open model');
    if (shots) await page.screenshot({ path: join(shots, `${l.code}-${id}-file.png`) });
  } else if (shots) await page.screenshot({ path: join(shots, `${l.code}-${path.split('/').filter(Boolean).pop()}.png`), fullPage: true });
  const head = await page.evaluate(() => ({ lang: document.documentElement.lang, canonical: document.querySelector('link[rel=canonical]').href, alternates: [...document.querySelectorAll('link[hreflang]')].map((a) => `${a.hreflang} ${new URL(a.href).pathname}`), wide: document.documentElement.scrollWidth > innerWidth }));
  const group = languageGroups.find((g) => g.some((p) => p.path === path));
  if (head.lang !== l.code) errors.push(`lang is ${head.lang}`);
  if (new URL(head.canonical).pathname !== path) errors.push(`canonical is ${head.canonical}`);
  if (head.alternates.join() !== [...group.map((p) => `${p.lang} ${p.path}`), `x-default ${group[0].path}`].join()) errors.push(`alternates: ${head.alternates.join()}`);
  if (head.wide) errors.push('wider than the window');
  // Narrow, as on a phone.
  await page.setViewportSize({ width: 375, height: 800 });
  await page.waitForTimeout(150);
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) errors.push('wider than a phone');
  const links = await page.$$eval('main a[href], header a[href], footer a[href]', (all) => all.map((a) => a.href));
  for (const link of new Set(links.filter((h) => h.startsWith(base)))) seen.add(link.split('#')[0]);
  console.log(`${errors.length ? 'FAIL' : 'ok  '} ${path.padEnd(26)} ${status}`);
  for (const e of errors) console.log(`       ${e.slice(0, 240)}`);
  if (errors.length) failed++;
  await page.close();
}
const seen = new Set();
const list = [
  ...locales.flatMap((l) => [[l, `/${l.code}/`], [l, `/${l.code}/${l.editor.slug}/`], ...LOCAL_TOOLS.map((id) => [l, `/${l.code}/${l.tools[id].slug}/`, id])]),
  ...languageGroups.map((g) => [{ code: 'en' }, g[0].path]),
];
// Four at a time: one graphics card.
for (let i = 0; i < list.length; i += 4) await Promise.all(list.slice(i, i + 4).map((c) => check(...c)));
await browser.close();
for (const link of seen) {
  const { status } = await fetch(link);
  if (status !== 200) failed++, console.log(`FAIL ${link}: ${status}`);
}
console.log(`${list.length} pages, ${seen.size} links`);
if (failed) process.exitCode = 1;
