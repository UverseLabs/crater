// Before | after contact sheets of qa-edges.mjs captures, one PNG per
// feature: a row per size (desktop DPR 1, DPR 2, phone DPR 3, and the
// phone's live preview as m3live when captured with RUNLIVE=1), each pair
// shown whole and as a 2x crop of the centre, where the model sits.
//
//   node scripts/qa-edge-sheets.mjs BEFORE_DIR AFTER_DIR OUT_DIR [ids]
import { chromium } from 'playwright-core';
import { existsSync, mkdirSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const [before, after, out, only] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args: ['--disable-gpu'] });
const page = await browser.newPage({ viewport: { width: 1640, height: 400 } });

const SIZES = ['d1', 'd2', 'm3', 'm3live'];
const ids = only
  ? only.split(',')
  : [...new Set(readdirSync(after).filter((f) => /-(d1|d2|m3)\.png$/.test(f) && !f.startsWith('seq-')).map((f) => f.replace(/-(d1|d2|m3)\.png$/, '')))].sort();
const img = (path) => (existsSync(path) ? `data:image/png;base64,${readFileSync(path).toString('base64')}` : '');
for (const id of ids) {
  const rows = SIZES.filter((size) => existsSync(join(after, `${id}-${size}.png`)) || existsSync(join(before, `${id}-${size}.png`))).map((size) => {
    const cell = (label, src, zoom) =>
      `<figure><div class="frame${zoom ? ' zoom' : ''}">${src ? `<img src="${src}">` : '<span>none</span>'}</div><figcaption>${label}</figcaption></figure>`;
    const b = img(join(before, `${id}-${size}.png`));
    const a = img(join(after, `${id}-${size}.png`));
    return `<section>${cell(`before ${size}`, b)}${cell(`after ${size}`, a)}${cell(`before ${size} · centre 2x`, b, true)}${cell(`after ${size} · centre 2x`, a, true)}</section>`;
  }).join('');
  await page.setContent(`<style>body{margin:0;background:#fff;font:13px monospace;color:#222}
    section{display:flex;gap:8px;padding:8px 8px 0}figure{margin:0}
    .frame{width:396px;height:396px;background:#eee;overflow:hidden;position:relative;display:flex;align-items:center;justify-content:center}
    .frame img{width:100%;height:100%;object-fit:contain}
    .frame.zoom img{position:absolute;width:200%;height:200%;left:-50%;top:-50%;object-fit:contain}
    figcaption{padding:2px 0 0}h1{font-size:14px;margin:0;padding:8px}</style><h1>${id}</h1>${rows}<div style="height:8px"></div>`);
  await page.locator('body').screenshot({ path: join(out, `${id}.png`) });
}
await browser.close();
console.log(`${ids.length} sheets`);
