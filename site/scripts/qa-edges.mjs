// Line legibility QA: the docs preview of every line-drawing feature at three
// sizes (desktop DPR 1, desktop DPR 2, phone DPR 3), rendered by Chromium
// without the GPU (SwiftShader) unless GPU=1 (hold the GPU lock then).
//
//   node scripts/qa-edges.mjs OUT_DIR [base URL]
//   IDS=crease,boolean  only these previews
//   SIZES=d1,d2,m3      only these sizes
//   SEQ=6               also six frames 0.5 s apart per preview (seq-*.png)
//   PERF=5              also the frame interval over 5 s (JSON lines)
//   CARDS=1             also the home page cards at each size
//   QUERY=?quality=low  a query string for the docs page (pin a quality tier)
//   RUNLIVE=1           press "Run live" where a phone shows the baked replay
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });

export const LINE_FEATURES = [
  // Ink segments (kit LiveLines / LiveWire, slice contour).
  'crease', 'adjacency', 'segmentation', 'angledefects', 'boolean', 'collision', 'offset', 'minkowski',
  'hull', 'simplify', 'subdivision', 'remesh', 'repair', 'measure', 'normals', 'knn', 'closest',
  'exactgeodesic', 'slice',
  // Shader isolines and contours.
  'geodesic', 'curvature', 'levelset', 'distance',
  // Ink points.
  'rays', 'signed', 'sampling',
];
const ids = (process.env.IDS ?? LINE_FEATURES.join(',')).split(',').filter(Boolean);
// Docs pages whose id differs from the live preview's.
const ANCHOR = { boolean: 'booleans', remesh: 'overview' };
const SIZES = {
  d1: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 },
  d2: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 },
  m3: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true },
};
const sizes = (process.env.SIZES ?? 'd1,d2,m3').split(',').filter(Boolean);

const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const args = process.env.GPU
  ? ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU']
  : ['--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });

for (const size of sizes) {
  const context = await browser.newContext(SIZES[size]);
  const page = await context.newPage();
  const logs = [];
  page.on('console', (m) => m.type() === 'error' && logs.push(m.text()));
  page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));
  if (process.env.CARDS === '1') {
    await page.goto(`${base}/`, { waitUntil: 'networkidle' });
    const tile = await page.$('figure.tile[data-live]');
    await tile?.scrollIntoViewIfNeeded({ timeout: 3000 }).catch(() => {});
    await page.waitForTimeout(3000);
    await page.screenshot({ path: join(out, `home-${size}.png`) });
  }
  for (const id of ids) {
    logs.length = 0;
    await page.goto('about:blank');
    await page.goto(`${base}/docs/${process.env.QUERY ?? ''}#${ANCHOR[id] ?? id}`, { waitUntil: 'networkidle' });
    const host = await page.$('[data-preview-frame]');
    if (!host) {
      console.log(JSON.stringify({ size, id, error: 'no preview frame' }));
      continue;
    }
    // Phones keep the preview behind a "Show 3D preview" button.
    if (!(await host.boundingBox())?.height) await page.getByRole('button', { name: /3D preview/i }).first().click().catch(() => {});
    await host.scrollIntoViewIfNeeded({ timeout: 5000 }).catch(() => {});
    // RUNLIVE=1: phones open on the baked replay; start the live preview.
    if (process.env.RUNLIVE === '1') {
      await page.waitForTimeout(1500);
      await (await page.$('[data-viewer-status] button:has-text("Run live")'))?.click().catch(() => {});
    }
    await page.mouse.move(2, 2);
    await page.waitForTimeout(Number(process.env.WAIT ?? 4500));
    await host.screenshot({ path: join(out, `${id}-${size}.png`) });
    if (process.env.SEQ) {
      for (let i = 0; i < Number(process.env.SEQ); i++) {
        await page.waitForTimeout(500);
        await host.screenshot({ path: join(out, `seq-${id}-${size}-${i}.png`) });
      }
    }
    let perf;
    if (process.env.PERF) {
      perf = await page.evaluate(async (seconds) => {
        const times = [];
        let last = performance.now();
        const end = last + seconds * 1000;
        await new Promise((resolve) => {
          const tick = (t) => {
            times.push(t - last);
            last = t;
            if (t < end) requestAnimationFrame(tick);
            else resolve();
          };
          requestAnimationFrame(tick);
        });
        times.shift();
        times.sort((a, b) => a - b);
        const mean = times.reduce((s, x) => s + x, 0) / times.length;
        return { frames: times.length, meanMs: +mean.toFixed(2), medianMs: +times[times.length >> 1].toFixed(2), p90Ms: +times[Math.floor(times.length * 0.9)].toFixed(2), fps: +(1000 / mean).toFixed(1) };
      }, Number(process.env.PERF));
    }
    const readout = await page.$eval('[data-viewer-status] .live-readout', (e) => e.textContent.trim()).catch(() => '');
    console.log(JSON.stringify({ size, id, readout, perf, errors: logs.slice(0, 4) }));
  }
  await context.close();
}
await browser.close();
writeFileSync(join(out, 'done.txt'), new Date().toISOString());
