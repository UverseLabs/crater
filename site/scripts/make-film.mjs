// The launch film (scripts/film/), rendered frame by frame into an MP4.
//
//   CHROMIUM_PATH=… node scripts/make-film.mjs http://127.0.0.1:5180 out.mp4 1920x1080
//
// ASSETS: a folder with the 4k glTF downloads of the models from polyhaven.com
// (CC0): lion_head/lion_head.gltf and so on, with their textures.
// Needs a running dev server, a Chromium with a GPU, and ffmpeg. ONLY=lion:1.2,3
// writes single pictures next to the film instead. PAGE=three.html makes the
// version for three.js.
import { chromium } from 'playwright-core';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [base = 'http://127.0.0.1:5180', out = 'film.mp4', size = '1920x1080'] = process.argv.slice(2);
const [width, height] = size.split('x').map(Number);
const FPS = 30;
const SAMPLES = 64;
const ORDER = ['lion', 'bull', 'simple', 'shark', 'cat', 'horse', 'more', 'lamp'];

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal'] });
const folder = mkdtempSync(join(tmpdir(), 'crater-film-'));
try {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('pageerror', (e) => console.log('ERROR', e.message));
  await page.route('**/film-assets/**', (route) => route.fulfill({ path: join(process.env.ASSETS, new URL(route.request().url()).pathname.replace('/film-assets/', '')) }));
  await page.goto(`${base}/scripts/film/${process.env.PAGE ?? ''}`);
  await page.waitForFunction(() => window.film && window.shots);
  await page.evaluate(() => document.fonts.load('500 40px "Geologica Variable"'));
  const frame = (name, t) => page.evaluate(async ([name, t, n, fps]) => {
    const { ease } = window.film, shot = window.shots[name], end = shot.seconds;
    await shot.frame(t, n, 0.5 / fps);
    const last = name === 'lamp';
    const dark = (name === 'lion' ? 1 : ease(0, 0.35, t)) * (last ? 1 : 1 - ease(end - 0.35, end - 0.02, t));
    document.querySelector('canvas').style.opacity = dark;
    window.race(name, t, end);
    for (const w of document.querySelectorAll('.words')) w.style.opacity = w.dataset.w !== name ? 0 : last ? ease(3.2, 4.2, t) * dark : ease(0.35, 1, t) * (1 - ease(end - 0.8, end - 0.3, t));
  }, [name, t, SAMPLES, FPS]);
  if (process.env.ONLY) {
    for (const part of process.env.ONLY.split(' ')) {
      const [name, times] = part.split(':');
      await page.evaluate((n) => window.shots[n].init(), name);
      for (const t of times.split(',')) { await frame(name, +t); await page.screenshot({ path: `${out}-${name}-${t}.png` }); }
      await page.evaluate((n) => window.shots[n].end(), name);
    }
  } else {
    let i = 0;
    for (const name of ORDER) {
      const from = Date.now();
      const frames = await page.evaluate(async ([n, fps]) => (await window.shots[n].init(), Math.round(window.shots[n].seconds * fps)), [name, FPS]);
      for (let k = 0; k < frames; k++) {
        await frame(name, k / FPS);
        await page.screenshot({ path: join(folder, `${String(i++).padStart(5, '0')}.jpg`), type: 'jpeg', quality: 96 });
      }
      await page.evaluate((n) => window.shots[n].end(), name);
      console.log(`${name}: ${frames} frames in ${Math.round((Date.now() - from) / 1000)} s`);
    }
    execFileSync('ffmpeg', ['-loglevel', 'error', '-y', '-framerate', String(FPS), '-i', join(folder, '%05d.jpg'), '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-vf', 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709', '-x264-params', 'colorprim=bt709:transfer=bt709:colormatrix=bt709', '-movflags', '+faststart', out]);
    console.log(out);
  }
} finally {
  await browser.close();
  rmSync(folder, { recursive: true });
}
