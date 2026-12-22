// The banner of the README: ../.github/assets/banner.webp, the sharing card's
// composition in a wide, rounded frame, with the moon being cut meanwhile.
//
//   CHROMIUM_PATH=… node scripts/make-banner.mjs http://127.0.0.1:5180
//
// Needs a running dev server (`npm run dev`), a Chromium with a GPU, and
// img2webp (from libwebp). The end fades into the beginning, so it loops.
import { chromium } from 'playwright-core';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const out = fileURLToPath(new URL('../../.github/assets/banner.webp', import.meta.url));
const base = process.argv[2] ?? 'http://127.0.0.1:5180';
const [WIDTH, HEIGHT, SCALE] = [1280, 440, 1.25];
const FRAMES = 84;
const FADE = 12;
const EVERY = 80; // milliseconds a frame is shown

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal', '--enable-unsafe-webgpu', '--enable-features=WebGPU'] });
const folder = mkdtempSync(join(tmpdir(), 'crater-banner-'));
try {
  const page = await browser.newPage({ viewport: { width: WIDTH, height: HEIGHT }, deviceScaleFactor: SCALE });
  await page.goto(`${base}/scripts/cover/?quality=high&heroLevel=6`);
  await page.addStyleTag({ content: `
    html, body { background: transparent !important; }
    .cover { width: ${WIDTH}px; height: ${HEIGHT}px; border-radius: 22px; }
    .cover::after { content: ''; position: absolute; inset: 0; border-radius: inherit; box-shadow: inset 0 0 0 1px #ffffff24; }
    .cover canvas { left: 110px; top: -125px; width: 1170px; height: 690px; }
    .cover-copy { padding: 52px 60px 54px; }
    .cover .logo { height: 62px; }
    .cover h1 { font-size: 62px; }
    .cover-proof { margin-top: 20px; font-size: 23px; }` });
  await page.waitForSelector('[data-cover].is-lit', { timeout: 60_000 });
  // What Crater is, instead of the card's figures: nothing here can go out of date.
  await page.evaluate(() => {
    const [first, second] = document.querySelectorAll('[data-cover-line]');
    first.textContent = 'A mesh geometry engine in Rust.';
    second.textContent = 'On the CPU, the GPU and in the browser.';
  });
  await page.evaluate(() => (dispatchEvent(new Event('resize')), document.fonts.ready));
  await page.waitForTimeout(4000);
  const shots = [];
  for (let i = 0; i < FRAMES + FADE; i++) {
    // A slow, closed stroke over the face, with a few clicks that leave craters.
    const a = (i / FRAMES) * Math.PI * 2;
    const [x, y] = [945 + 125 * Math.sin(a), 215 + 105 * Math.sin(a * 2)];
    await page.mouse.move(x, y);
    if (i % 17 === 9) await page.mouse.click(x, y);
    shots.push((await page.screenshot({ omitBackground: true })).toString('base64'));
  }
  console.log('recorded');
  // The last frames blend into the ones before the first, for a loop without a jump.
  const blend = await browser.newPage();
  const files = [];
  for (let i = 0; i < FRAMES; i++) {
    const k = i - (FRAMES - FADE);
    let data = shots[i + FADE];
    if (k >= 0) {
      data = await blend.evaluate(async ([from, to, share]) => {
        const load = async (b) => createImageBitmap(await (await fetch(`data:image/png;base64,${b}`)).blob());
        const [a, b] = await Promise.all([load(from), load(to)]);
        const c = new OffscreenCanvas(a.width, a.height);
        const g = c.getContext('2d');
        g.drawImage(a, 0, 0);
        g.globalCompositeOperation = 'source-atop';
        g.globalAlpha = share;
        g.drawImage(b, 0, 0);
        const bytes = new Uint8Array(await (await c.convertToBlob()).arrayBuffer());
        let s = '';
        for (const v of bytes) s += String.fromCharCode(v);
        return btoa(s);
      }, [data, shots[k], (k + 1) / (FADE + 1)]);
    }
    const file = join(folder, `${String(i).padStart(3, '0')}.png`);
    writeFileSync(file, Buffer.from(data, 'base64'));
    files.push(file);
  }
  execFileSync('img2webp', ['-loop', '0', '-min_size', '-d', String(EVERY), '-lossy', '-q', '72', '-m', '6', ...files, '-o', out]);
  if (process.env.KEEP) execFileSync('cp', [files[40], process.env.KEEP]);
  console.log(`${out}: ${(statSync(out).size / 1e6).toFixed(1)} MB`);
} finally {
  await browser.close();
  rmSync(folder, { recursive: true });
}
