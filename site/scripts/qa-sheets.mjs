// Contact sheets of the live-preview QA frames, one JPEG per preview:
// frames 0 and 3 of the idle sequence, the pointer moved, a drag and a
// click, side by side. Rendered by Chromium without the GPU.
//
//   node scripts/qa-sheets.mjs FRAMES_DIR OUT_DIR
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const [frames, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args: ['--disable-gpu'] });
const page = await browser.newPage({ viewport: { width: 1200, height: 300 } });

const STEPS = ['a0', 'a3', 'pB', 'drag', 'click'];
const names = new Set(readdirSync(frames).filter((f) => f.endsWith('-a0.png')).map((f) => f.slice(0, -'-a0.png'.length)));
for (const name of [...names].sort()) {
  const cells = STEPS.map((s) => {
    try {
      const data = readFileSync(join(frames, `${name}-${s}.png`)).toString('base64');
      return `<figure><img src="data:image/png;base64,${data}"><figcaption>${s}</figcaption></figure>`;
    } catch {
      return `<figure><div class="none">no ${s}</div><figcaption>${s}</figcaption></figure>`;
    }
  }).join('');
  await page.setContent(`<style>body{margin:0;background:#fff;font:12px monospace}main{display:flex;gap:6px;padding:6px}
    figure{margin:0;width:232px}img,.none{width:232px;height:232px;object-fit:contain;background:#eee;display:block}
    figcaption{padding-top:2px}</style><main>${cells}</main><div style="padding:0 6px 6px">${name}</div>`);
  await page.locator('body').screenshot({ path: join(out, `${name}.jpg`), type: 'jpeg', quality: 72 });
}
await browser.close();
console.log(`${names.size} sheets`);
