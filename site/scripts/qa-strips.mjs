// Contact strip of the hover-to-play frames: node scripts/qa-strips.mjs FRAMES_DIR OUT_DIR
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
const [frames, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args: ['--disable-gpu'] });
const page = await browser.newPage({ viewport: { width: 1600, height: 560 } });
const STEPS = ['idle0', 'up00', 'up01', 'up02', 'up03', 'up05', 'up09', 'down00', 'down01', 'down02', 'down03', 'held'];
const names = new Set(readdirSync(frames).filter((f) => f.endsWith('-idle0.jpg')).map((f) => f.slice(0, -'-idle0.jpg'.length)));
for (const name of [...names]) {
  const cells = STEPS.map((s) => `<figure><img src="data:image/jpeg;base64,${readFileSync(join(frames, `${name}-${s}.jpg`)).toString('base64')}"><figcaption>${s}</figcaption></figure>`).join('');
  await page.setContent(`<style>body{margin:0;background:#fff;font:11px monospace}main{display:grid;grid-template-columns:repeat(6,1fr);gap:4px;padding:4px}figure{margin:0}img{width:100%;display:block}</style><main>${cells}</main><div style="padding:0 4px">${name}</div>`);
  await page.screenshot({ path: join(out, `${name}-hover.jpg`), type: 'jpeg', quality: 80, fullPage: true });
}
await browser.close();
console.log([...names].join(' '));
