// QA for the option controls under the docs preview: for each page, that the
// options animate on their own, that hovering the preview hands them over
// (values hold), that a manual change recomputes, that the animation resumes
// after the pointer leaves, and (MOBILE=1) that a tap takes and returns them.
// Writes frame sequences and one JSON line per page.
//   node scripts/qa-controls.mjs OUT_DIR [base]
//   MODE=gpu|nowebgpu (SOFT=1: SwiftShader, no GPU lock needed)
//   PAGES=crease,segmentation (default: every page with a live preview)
//   MOBILE=1: a 390-px touch viewport
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
if (!out) throw new Error('usage: qa-controls.mjs OUT_DIR [base]');
mkdirSync(out, { recursive: true });
const mode = process.env.MODE ?? 'gpu';
const mobile = !!process.env.MOBILE;
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist'];
if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
else args.push('--disable-features=WebGPU,Vulkan');
if (process.env.SOFT) args.splice(0, args.length, '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-features=WebGPU');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
const context = await browser.newContext(
  mobile ? { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 } : { viewport: { width: 1440, height: 1000 } },
);
if (mode !== 'gpu') {
  // As qa-live: no WebGPU on the page or in the module worker (the flags
  // alone leave navigator.gpu in place on some Chromium builds).
  await context.addInitScript(() => {
    delete Navigator.prototype.gpu;
  });
  await context.route(/crater\.worker/, async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    await route.fulfill({ response, body: `delete WorkerNavigator.prototype.gpu;\n${body}` });
  });
}
const page = await context.newPage();
const logs = [];
page.on('console', (m) => {
  if (m.type() === 'error' || m.type() === 'warning') logs.push(`[${m.type()}] ${m.text()}`.slice(0, 200));
});
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`.slice(0, 200)));
const wait = (ms) => page.waitForTimeout(ms);

let pages = (process.env.PAGES ?? '').split(',').filter(Boolean);
await page.goto(`${base}/docs/`, { waitUntil: 'networkidle' });
if (!pages.length) {
  pages = await page.$$eval('.docs-nav a', (as) => as.filter((a) => a.hasAttribute('data-live-page')).map((a) => a.getAttribute('href').slice(1)));
}

const values = () => page.$$eval('.live-controls .control-value', (els) => els.map((e) => e.textContent));
const state = () =>
  page.evaluate(() => ({
    readout: document.querySelector('[data-viewer-status] .live-readout')?.textContent ?? '',
    mesh: document.querySelector('[data-viewer-status] .live-context')?.textContent ?? '',
    auto: document.querySelector('[data-preview-frame]')?.dataset.auto ?? null,
    manual: document.querySelector('[data-preview-frame]')?.classList.contains('is-manual') ?? null,
    mode: document.querySelector('[data-viewer-modes] [aria-pressed="true"]')?.getAttribute('aria-label') ?? '',
  }));

for (const id of pages) {
  logs.length = 0;
  // A fresh document per page: the hash router reuses the frame otherwise.
  await page.goto('about:blank');
  await page.goto(`${base}/docs/#${id}`, { waitUntil: 'networkidle' });
  if (mobile) {
    const toggle = await page.$('[data-preview-toggle]');
    if (toggle && (await toggle.isVisible())) await toggle.click();
  }
  const frame = await page.$('[data-preview-frame]');
  if (!frame) {
    console.log(JSON.stringify({ id, error: 'no preview frame' }));
    continue;
  }
  await frame.scrollIntoViewIfNeeded();
  await page.mouse.move(2, 2);
  await wait(3500);
  const shot = async (name) => {
    const box = await page.evaluate(() => {
      const a = document.querySelector('[data-preview-frame]').getBoundingClientRect();
      const b = document.querySelector('[data-preview-controls]');
      const bb = b && !b.hidden ? b.getBoundingClientRect() : a;
      return { x: a.left, y: a.top, width: a.width, height: Math.max(a.bottom, bb.bottom) - a.top };
    });
    await page.screenshot({ path: join(out, `${mode}${mobile ? '-m' : ''}-${id}-${name}.png`), clip: box });
  };
  // 1. Animating on their own.
  const auto = [];
  for (let i = 0; i < 3; i++) {
    auto.push({ v: await values(), ...(await state()) });
    await shot(`auto${i}`);
    await wait(900);
  }
  // 2. Hover (or tap): the animation eases to a stop.
  const fb = await frame.boundingBox();
  if (mobile) await frame.tap();
  else await page.mouse.move(fb.x + fb.width * 0.5, fb.y + fb.height * 0.5, { steps: 4 });
  await wait(1200);
  const held = [];
  for (let i = 0; i < 2; i++) {
    held.push({ v: await values(), ...(await state()) });
    await wait(700);
  }
  await shot('held');
  // 3. A manual change: the first range to the far side of its held value
  // (15 % or 85 %, so the new value never lands on the held one), else the
  // first button control.
  let changed = null;
  const range = await page.$('.live-controls .range');
  if (id === 'components') {
    // Width is inactive on an intact mesh. Only Explode should animate.
    const width = page.locator('input[id^="opt-gap-"]');
    if (!(await width.isDisabled()) || auto.some(({ v, mesh }) => v[0] !== '0' || v[1] !== auto[0].v[1] || !mesh || mesh !== auto[0].mesh)) {
      throw new Error('Connected components changed its cuts during playback');
    }
    const more = page.locator('.live-controls .stepper-btn[data-d="1"]');
    if (mobile) await more.tap();
    else await more.click();
    if (!(await width.isEnabled())) throw new Error('Cut width is unavailable after making a cut');
  } else if (range) {
    const rb = await range.boundingBox();
    const u = await range.evaluate((el) => Number(getComputedStyle(el).getPropertyValue('--u')) || 0);
    const to = u < 0.5 ? 0.85 : 0.15;
    if (mobile) await page.touchscreen.tap(rb.x + rb.width * to, rb.y + rb.height / 2);
    else {
      await page.mouse.move(rb.x + rb.width * 0.5, rb.y + rb.height / 2, { steps: 3 });
      await page.mouse.down();
      await page.mouse.move(rb.x + rb.width * to, rb.y + rb.height / 2, { steps: 6 });
      await page.mouse.up();
    }
  } else {
    const b = await page.$('.live-controls .segmented button[aria-checked="false"], .live-controls .toggle, .live-controls .stepper-btn');
    if (b) await b.click();
  }
  await wait(1200);
  changed = { v: await values(), ...(await state()) };
  await shot('manual');
  // 4. Leave (or tap again): the animation resumes from there.
  if (mobile) await frame.tap();
  else await page.mouse.move(2, 2, { steps: 4 });
  await wait(2500);
  const resumed = [];
  for (let i = 0; i < 2; i++) {
    resumed.push({ v: await values(), ...(await state()) });
    await shot(`resume${i}`);
    await wait(900);
  }
  if (id === 'components' && resumed.some(({ v, mesh }) => v[0] !== '1' || v[1] !== changed.v[1] || mesh !== changed.mesh)) {
    throw new Error('Playback changed the selected cut or its result');
  }
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const verdict = {
    panel: await page.evaluate(() => { const p = document.querySelector('[data-preview-controls]'); return !!p && !p.hidden; }),
    animates: !same(auto[0].v, auto[2].v),
    holds: same(held[0].v, held[1].v) && held[1].manual === true,
    manualChanged: !same(held[1].v, changed.v),
    recomputed: changed.readout !== held[1].readout,
    resumes: !same(resumed[0].v, resumed[1].v) && resumed[1].manual === false,
  };
  console.log(JSON.stringify({ id, mode, mobile, verdict, auto: auto.map((a) => a.v), held: held.map((h) => h.v), changed: changed.v, resumed: resumed.map((r) => r.v), readout: changed.readout, logs }));
}
await browser.close();
