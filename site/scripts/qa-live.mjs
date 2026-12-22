// Visual QA of the live previews on a real GPU:
//   MODE=gpu|nowebgpu PAGES=docs:booleans,home:boolean,... node scripts/qa-live.mjs OUT_DIR [base URL]
//
// For every preview: six frames over three seconds (does it animate?), then
// pointer enter at two spots, a drag and a click (does it respond?), with the
// readout read before and after. Frames are saved as PNG and summarized as
// JSON lines on stdout. MODE=nowebgpu disables WebGPU (the Mac / Safari-like
// case: WebGL on a real GPU, no WebGPU). Hold the GPU lock while it runs.
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
const mode = process.env.MODE ?? 'gpu';
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'];
if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
else args.push('--disable-features=WebGPU,Vulkan');
// SOFT=1: software rendering, for iterating without touching the shared GPU.
if (process.env.SOFT) args.splice(0, args.length, '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
if (mode !== 'gpu') {
  // A browser without WebGPU (Safari before 26, Firefox on macOS): remove
  // navigator.gpu from the page and from the module worker's source.
  await context.addInitScript(() => {
    delete Navigator.prototype.gpu;
  });
  await context.route(/crater\.worker/, async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    await route.fulfill({ response, body: `delete WorkerNavigator.prototype.gpu;
${body}` });
  });
}
const page = await context.newPage();
const logs = [];
page.on('console', (m) => ['error', 'warning', 'info'].includes(m.type()) && logs.push(`[${m.type()}] ${m.text()}`));
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
let differ = await browser.newPage();

/** Mean absolute RGB difference of two PNGs, 0..255. */
async function diff(a, b) {
  try {
    return await diffOnce(a, b);
  } catch {
    differ = await browser.newPage();
    return -1;
  }
}
async function diffOnce(a, b) {
  return differ.evaluate(
    async ([a, b]) => {
      const load = async (s) => createImageBitmap(await (await fetch(`data:image/png;base64,${s}`)).blob());
      const [x, y] = await Promise.all([load(a), load(b)]);
      const w = Math.min(x.width, y.width);
      const h = Math.min(x.height, y.height);
      const c = new OffscreenCanvas(w, h).getContext('2d');
      c.drawImage(x, 0, 0);
      const p = c.getImageData(0, 0, w, h).data;
      c.clearRect(0, 0, w, h);
      c.drawImage(y, 0, 0);
      const q = c.getImageData(0, 0, w, h).data;
      let s = 0;
      for (let i = 0; i < p.length; i += 4) s += Math.abs(p[i] - q[i]) + Math.abs(p[i + 1] - q[i + 1]) + Math.abs(p[i + 2] - q[i + 2]);
      return s / ((p.length / 4) * 3);
    },
    [a.toString('base64'), b.toString('base64')],
  );
}

await page.goto(`${base}/docs/`, { waitUntil: 'networkidle' });
const env = await page.evaluate(async () => {
  const gl = document.createElement('canvas').getContext('webgl2');
  const info = gl?.getExtension('WEBGL_debug_renderer_info');
  let adapter = null;
  try {
    const a = await navigator.gpu?.requestAdapter();
    adapter = a ? (a.info?.description || a.info?.vendor || 'adapter') : null;
  } catch (e) {
    adapter = `error: ${e.message}`;
  }
  return { webgpu: !!navigator.gpu, adapter, webgl: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : null };
});
console.log(JSON.stringify({ env: { mode, ...env } }));

const targets = (process.env.PAGES ?? '').split(',').filter(Boolean);
for (const target of targets) {
  const [where, id] = target.split(':');
  logs.length = 0;
  let host;
  if (where === 'docs') {
    await page.goto(`${base}/docs/#${id}`, { waitUntil: 'networkidle' });
    host = await page.$('[data-preview-frame]');
  } else {
    await page.goto(`${base}/`, { waitUntil: 'networkidle' });
    host = id === 'hero' ? await page.$('.hero') : await page.$(`figure.tile[data-live="${id}"]`);
    await host.scrollIntoViewIfNeeded();
  }
  await page.mouse.move(2, 2);
  if (where === 'home' && id !== 'hero' && !process.env.IDLE) {
    // Home cards sit still until hovered: rest the pointer on the card's lower edge to play it.
    await page.waitForTimeout(1500);
    const b = await host.boundingBox();
    await page.mouse.move(b.x + b.width * 0.5, b.y + b.height * 0.97, { steps: 3 });
  }
  await page.waitForTimeout(Number(process.env.WAIT ?? 2500));
  const readout = async () => {
    const scope = where === 'docs' ? page : host;
    const selector = id === 'hero' ? '[data-hero-readout]' : '.live-readout';
    const text = await scope.$eval(selector, el => {
      const line = el.querySelector('.live-figures, [data-hero-figures]');
      const detail = el.querySelector('.live-context, [data-hero-context]');
      return [line?.innerText, detail?.innerText].filter(Boolean).join(' · ');
    }).catch(() => '(no readout)');
    // Clouds have samples, and a recorded fallback has no live timing.
    const cloud = ['knn', 'voxels', 'duplicates', 'outliers', 'radius'].includes(id);
    if (!cloud && text.includes(' fps') && !text.includes('rejected') && !/\d (?:hull )?triangles?\b/.test(text)) {
      throw new Error(`${target} has timing without a triangle count: ${text}`);
    }
    return text;
  };
  const shot = async (name) => {
    const buf = await host.screenshot();
    if (name) await import('node:fs').then((fs) => fs.writeFileSync(join(out, `${mode}-${where}-${id}-${name}.png`), buf));
    return buf;
  };
  const r0 = await readout();
  const frames = [];
  for (let i = 0; i < 6; i++) {
    frames.push(await shot(`a${i}`));
    await page.waitForTimeout(500);
  }
  const r1 = await readout();
  const anim = [];
  for (let i = 1; i < frames.length; i++) anim.push(Number((await diff(frames[i - 1], frames[i])).toFixed(2)));

  const box = await host.boundingBox();
  const at = (fx, fy) => [box.x + box.width * fx, box.y + box.height * fy];
  await page.mouse.move(...at(0.3, 0.4), { steps: 4 });
  await page.waitForTimeout(700);
  const pA = await shot('pA');
  await page.waitForTimeout(400);
  const pA2 = await shot();
  await page.mouse.move(...at(0.75, 0.65), { steps: 6 });
  await page.waitForTimeout(700);
  const pB = await shot('pB');
  const rB = await readout();
  await page.mouse.move(...at(0.5, 0.5), { steps: 3 });
  await page.mouse.down();
  await page.mouse.move(...at(0.8, 0.5), { steps: 10 });
  await page.mouse.up();
  await page.waitForTimeout(600);
  const pD = await shot('drag');
  await page.mouse.click(...at(0.5, 0.5));
  await page.waitForTimeout(900);
  const pC = await shot('click');
  const rC = await readout();
  const result = {
    target,
    readouts: [r0, r1, rB, rC],
    animDiffs: anim,
    hold: Number((await diff(pA, pA2)).toFixed(2)),
    move: Number((await diff(pA, pB)).toFixed(2)),
    drag: Number((await diff(pB, pD)).toFixed(2)),
    click: Number((await diff(pD, pC)).toFixed(2)),
    logs: logs.filter((l) => !l.includes('preload')).slice(0, 6),
  };
  console.log(JSON.stringify(result));
}
await browser.close();
