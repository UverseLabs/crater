// Layout-shift and paint check: node scripts/check-perf.mjs [base URL]
// Loads each page in headless Chromium (desktop and phone), scrolls to the
// bottom and back, and prints CLS, LCP and the transferred bytes. Point it at
// `npm run preview` (port 5182) for production byte counts.
import { chromium } from 'playwright-core';
import { readdirSync } from 'node:fs';
import { join } from 'node:path';

const base = process.argv[2] ?? 'http://127.0.0.1:5180';
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const browser = await chromium.launch({
  executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});

for (const [label, viewport] of [['desktop', { width: 1440, height: 900 }], ['phone', { width: 390, height: 844 }]]) {
  for (const path of ['/', '/docs/#segmentation', '/brand/']) {
    const page = await browser.newPage({ viewport });
    let bytes = 0;
    page.on('response', async (r) => {
      const length = Number(r.headers()['content-length'] ?? 0);
      bytes += length;
    });
    await page.addInitScript(() => {
      window.__cls = 0;
      window.__lcp = 0;
      new PerformanceObserver((list) => {
        for (const e of list.getEntries()) if (!e.hadRecentInput) window.__cls += e.value;
      }).observe({ type: 'layout-shift', buffered: true });
      new PerformanceObserver((list) => {
        const last = list.getEntries().at(-1);
        if (last) window.__lcp = last.startTime;
      }).observe({ type: 'largest-contentful-paint', buffered: true });
    });
    await page.goto(`${base}${path}`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1500);
    const lcp = await page.evaluate(() => window.__lcp);
    await page.evaluate(async () => {
      for (let y = 0; y < document.body.scrollHeight; y += innerHeight * 0.8) {
        scrollTo(0, y);
        await new Promise((r) => setTimeout(r, 120));
      }
      scrollTo(0, 0);
    });
    await page.waitForTimeout(800);
    const cls = await page.evaluate(() => window.__cls);
    console.log(`${label.padEnd(7)} ${path.padEnd(20)} CLS ${cls.toFixed(3)}  LCP ${Math.round(lcp)} ms  ${Math.round(bytes / 1024)} KB`);
    await page.close();
  }
}
await browser.close();
