// The picture of the editor on the Free tools page: public/tools/editor.webp.
// Needs a running `npm run dev`; rerun it when the editor looks different.
//
//   CHROMIUM_PATH=/path/to/chrome node scripts/editor-picture.mjs [url]
import { chromium } from 'playwright-core';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const out = join(dirname(fileURLToPath(import.meta.url)), '../public/tools');
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1.25 });
await page.goto(`${process.argv[2] ?? 'http://127.0.0.1:5180'}/editor/`);
await page.waitForFunction(() => window.editor?.scene.objects.length === 1, undefined, { timeout: 15_000 });
await page.click('.editor-tools [aria-label="Move"]');
await page.mouse.move(600, 700);
await page.waitForTimeout(1500);
const png = (await page.screenshot()).toString('base64');
const webp = await page.evaluate(async (data) => {
  const image = new Image();
  image.src = `data:image/png;base64,${data}`;
  await image.decode();
  const canvas = document.createElement('canvas');
  [canvas.width, canvas.height] = [image.width, image.height];
  canvas.getContext('2d').drawImage(image, 0, 0);
  return canvas.toDataURL('image/webp', 0.86).split(',')[1];
}, png);
writeFileSync(join(out, 'editor.webp'), Buffer.from(webp, 'base64'));
await browser.close();
