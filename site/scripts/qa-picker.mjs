// QA for the model picker under the docs preview: for each page, the role
// dropdowns list only compatible models (checked against the facts in
// data/models.json and the role's needs, read from the page), switching to a
// few of them recomputes live without errors, the credit line follows, and
// (read-only pages) the Material switch shows only for textured models and
// draws the texture. Writes a screenshot per switch and one JSON line per page.
//   node scripts/qa-picker.mjs OUT_DIR [base]
//   MODE=gpu|nowebgpu (SOFT=1: SwiftShader, no GPU lock needed)
//   PAGES=booleans,rays (default: every page with a model picker)
//   PICKS=3: models tried per role (spread over the list)
//   MOBILE=1: a 390-px touch viewport
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5180'] = process.argv.slice(2);
if (!out) throw new Error('usage: qa-picker.mjs OUT_DIR [base]');
mkdirSync(out, { recursive: true });
const mode = process.env.MODE ?? 'gpu';
const mobile = !!process.env.MOBILE;
const picks = Number(process.env.PICKS ?? 3);
const facts = new Map(JSON.parse(readFileSync(new URL('../data/models.json', import.meta.url), 'utf8')).models.map((m) => [`model:${m.feature}`, m]));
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
  if (m.type() === 'error' || m.type() === 'warning') logs.push(`[${m.type()}] ${m.text()}`.slice(0, 220));
});
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`.slice(0, 220)));
const wait = (ms) => page.waitForTimeout(ms);

let pages = (process.env.PAGES ?? '').split(',').filter(Boolean);
await page.goto(`${base}/docs/`, { waitUntil: 'networkidle' });
if (!pages.length) {
  pages = await page.$$eval('.docs-nav a', (as) => as.filter((a) => a.hasAttribute('data-live-page')).map((a) => a.getAttribute('href').slice(1)));
}

const readout = () => page.evaluate(() => document.querySelector('[data-viewer-status] .live-readout')?.textContent ?? '');
const shot = async (name) => {
  const box = await page.evaluate(() => {
    const a = document.querySelector('[data-preview-frame]').getBoundingClientRect();
    const c = document.querySelector('[data-preview-credit]');
    const b = c && !c.hidden ? c.getBoundingClientRect() : document.querySelector('[data-preview-controls]').getBoundingClientRect();
    return { x: a.left, y: a.top, width: a.width, height: Math.max(a.bottom, b.bottom) - a.top };
  });
  if (box.height > 0) await page.screenshot({ path: join(out, `${mode}${mobile ? '-m' : ''}-${name}.png`), clip: box });
};

/** Every listed model must meet the facts we can check from models.json. */
function incompatible(names, needs) {
  const bad = [];
  for (const n of names) {
    const f = facts.get(n);
    if (!f || !needs) continue;
    if (needs.closed && !f.closed) bad.push(`${n}: open`);
    if (needs.connected && f.components !== 1) bad.push(`${n}: ${f.components} pieces`);
    if (needs.minComponents && f.components < needs.minComponents) bad.push(`${n}: ${f.components} pieces`);
    if (needs.maxTriangles && f.triangles > needs.maxTriangles) bad.push(`${n}: ${f.triangles} triangles`);
    if (needs.minTriangles && f.triangles < needs.minTriangles) bad.push(`${n}: ${f.triangles} triangles`);
    if (needs.convex) bad.push(`${n}: scan listed as convex`);
  }
  return bad;
}

for (const id of pages) {
  logs.length = 0;
  await page.goto('about:blank');
  await page.goto(`${base}/docs/#${id}`, { waitUntil: 'networkidle' });
  if (mobile) {
    const toggle = await page.$('[data-preview-toggle]');
    if (toggle && (await toggle.isVisible())) await toggle.click();
  }
  await wait(3000);
  const roles = await page.$$eval('.live-models .control--model', (rows) =>
    rows.map((r) => ({
      label: r.querySelector('.control-label').textContent,
      values: [...r.querySelectorAll('option')].map((o) => o.value),
      needs: JSON.parse(r.querySelector('select').dataset.needs || '{}'),
      first: r.querySelector('option')?.textContent ?? '',
    })),
  );
  if (!roles.length) {
    console.log(JSON.stringify({ id, roles: 0, logs }));
    continue;
  }
  const result = { id, mode, mobile, roles: [], material: null, logs: [] };
  await shot(`${id}-default`);
  for (let r = 0; r < roles.length; r++) {
    const role = roles[r];
    const tried = [];
    const n = role.values.length;
    const sample = [...new Set(Array.from({ length: Math.min(picks, n - 1) }, (_, i) => 1 + Math.floor(((i + 0.5) * (n - 1)) / Math.min(picks, n - 1))))];
    for (const i of sample) {
      const value = role.values[i];
      const before = await readout();
      await page.selectOption(`.live-models .control--model:nth-of-type(${r + 1}) select`, value);
      await wait(3500);
      // Leave the panel so the animation resumes.
      await page.mouse.move(2, 2);
      await wait(1500);
      const after = await readout();
      const credit = await page.evaluate(() => document.querySelector('[data-preview-credit]')?.textContent ?? '');
      const auto = await page.evaluate(() => document.querySelector('[data-preview-frame]')?.dataset.auto ?? null);
      tried.push({ value, live: /live in your browser/.test(after), changed: after !== before, replay: /replay/.test(after), auto, credit: credit.slice(0, 120) });
      await shot(`${id}-${r}-${value.replace(/[^a-z0-9]+/gi, '_')}`);
    }
    // Back to the default.
    await page.selectOption(`.live-models .control--model:nth-of-type(${r + 1}) select`, role.values[0]);
    await wait(1500);
    result.roles.push({ label: role.label, count: n, first: role.first, incompatible: incompatible(role.values.slice(1), role.needs), listed: role.values, tried });
  }
  // Material: shown only when the model has a texture.
  const mat = await page.$('.control--material');
  if (mat) {
    const visible = await mat.isVisible();
    const info = { visible };
    if (visible) {
      await page.click('.control--material .toggle');
      await wait(3500);
      info.drawn = await page.evaluate(() => !!document.querySelector('[data-preview-frame]') && performance.getEntriesByType('resource').some((r) => /\.webp/.test(r.name)));
      await page.mouse.move(2, 2);
      await wait(1200);
      await shot(`${id}-material`);
      await page.click('.control--material .toggle');
      await wait(800);
    }
    result.material = info;
  }
  result.logs = [...logs];
  console.log(JSON.stringify(result));
}
await browser.close();
