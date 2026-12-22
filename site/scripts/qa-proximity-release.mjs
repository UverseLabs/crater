// node site/scripts/qa-proximity-release.mjs https://crater.uverse.dev <full-source-commit>
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright-core';

const [origin, expectedCommit] = process.argv.slice(2);
assert.match(expectedCommit ?? '', /^[0-9a-f]{40}$/);
const root = new URL(origin);
const url = (path) => new URL(path, root).href;
const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');
const oracle = JSON.parse(await readFile(new URL('../../benchmarks/reports/runs/2026-11-18-windows-exact-proximity-release/wasm-full-face-oracle.json', import.meta.url)));
async function deployment() {
  const response = await fetch(url('/deployment.json?verify=' + Date.now()), { cache: 'no-store' });
  assert.equal(response.status, 200);
  const data = await response.json();
  assert.equal(data.source_commit, expectedCommit, 'published revision');
  assert.match(data.wasm_sha256, /^[0-9a-f]{64}$/);
  return data.wasm_sha256;
}
const expectedWasm = await deployment();
const browser = await chromium.launch({
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE } : { channel: 'chrome' }),
  args: ['--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu'],
});
try {
  const context = await browser.newContext({ viewport: { width: 1500, height: 1080 }, serviceWorkers: 'block' });
  const assets = new Map(), errors = [], states = [];
  const assetPattern = /\/(?:assets\/crater\.worker-[^/?]+\.js|live\/pkg\/crater_wasm(?:\.js|_bg\.wasm))(?:\?.*)?$/;
  await context.route(assetPattern, async (route) => {
    if (route.request().method() !== 'GET') return route.continue();
    const response = await route.fetch();
    assert.equal(response.status(), 200);
    const body = await response.body();
    const key = new URL(route.request().url()).pathname;
    const sha = digest(body);
    assert.equal(assets.get(key) ?? sha, sha);
    assets.set(key, sha);
    await route.fulfill({ response, body });
  });
  const page = await context.newPage();
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto(url('/docs/proximity/'), { waitUntil: 'domcontentloaded' });
  const frame = page.locator('[data-preview-frame]');
  const readout = page.locator('[data-viewer-status] .live-readout');
  await frame.scrollIntoViewIfNeeded();
  assert.equal(await page.getByRole('heading', { name: 'Mesh proximity', exact: true }).count(), 1);
  assert.equal(await page.locator('.lane-table--case tbody tr').count(), 8);
  assert.equal(await page.locator('.lane-table--case').getByText('n/a', { exact: true }).count(), 16);
  const adapter = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    return a && { vendor: a.info.vendor, architecture: a.info.architecture, fallback: a.info.isFallbackAdapter };
  });
  assert.ok(adapter && !adapter.fallback && !/swiftshader/i.test(adapter.architecture));
  async function choose(label) {
    const button = page.getByRole('radio', { name: label, exact: true });
    await button.hover();
    await page.waitForSelector('[data-auto="0.00"]');
    await button.click();
    assert.equal(await button.getAttribute('aria-checked'), 'true');
  }
  async function slider(label, n) {
    await page.getByLabel(label, { exact: true }).evaluate((el, value) => {
      el.focus(); el.value = String(value); el.dispatchEvent(new Event('input', { bubbles: true }));
    }, n);
  }
  async function state(query, offset, tolerance, text) {
    await choose(query);
    await slider('Center offset', offset);
    await slider('Contact tolerance', tolerance);
    await page.waitForFunction((snippet) => document.querySelector('[data-viewer-status] .live-readout')?.textContent.includes(snippet), text, { timeout: 20000 });
    states.push({ query, offset, tolerance, readout: await readout.innerText() });
  }
  await state('Minimum distance', 1, 0, 'gap 0.250 · separated');
  await state('Minimum distance', 1, .25, 'gap 0.250 · within tolerance');
  await state('Exact minimum', 1, 0, 'gap 0.25 · separated · faces 6 / 0');
  await state('Exact minimum', 1, .25, 'gap 0.25 · within tolerance · faces 6 / 0');
  await state('Exact minimum', .75, 0, 'gap 0 · surface contact · faces');
  await state('Signed separation', 1, 0, 'signed 0.250 · exterior');
  await state('Signed separation', 1, .25, 'signed 0.000 · within tolerance');
  await state('Signed separation', .75, 0, 'signed 0.000 · surface contact');
  await state('Signed separation', .1, 0, 'signed -0.150 · nested or overlapping');

  // The page's worker must consume each shipped resource before the independent direct numerical check.
  assert.equal(assets.size, 3, JSON.stringify([...assets.keys()]));
  assert.equal(assets.get('/live/pkg/crater_wasm_bg.wasm'), expectedWasm);
  for (const [path, browserHash] of assets) {
    const fetched = await fetch(url(path + '?verify=' + expectedCommit), { cache: 'no-store' });
    assert.equal(fetched.status, 200);
    assert.equal(digest(Buffer.from(await fetched.arrayBuffer())), browserHash, path);
  }
  const reports = await page.evaluate(async ({ cases, glue, wasm }) => {
    const mod = await import(glue);
    await mod.default({ module_or_path: wasm });
    const word = (x) => new BigUint64Array(new Float64Array([x]).buffer)[0].toString(16).padStart(16, '0');
    return cases.flatMap((c) => {
      const mesh = new mod.SiteMesh(Float32Array.from(c.positions), Uint32Array.from({ length: c.positions.length / 3 }, (_, i) => i));
      try {
        return c.checks.map(([cut]) => {
          const r = mesh.exactMinimumToInstance(Float32Array.from(c.pose), cut);
          return { id: c.case, cut, within: r.within, ids: [...r.triangles], words: [r.gap, r.squaredGap, ...r.witnesses, ...r.barycentric].map(word) };
        });
      } finally { mesh.free(); }
    });
  }, { cases: oracle, glue: url('/live/pkg/crater_wasm.js'), wasm: url('/live/pkg/crater_wasm_bg.wasm') });
  const expected = oracle.flatMap((c) => c.checks.map(([cut, within]) => ({ id: c.case, cut, within, ids: c.ids, words: c.words })));
  assert.equal(reports.length, 56);
  assert.deepEqual(reports, expected);

  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Show 3D preview', exact: true }).click();
  await frame.scrollIntoViewIfNeeded();
  await page.locator('[data-viewer-modes] [data-lane="cpu"][aria-pressed="true"]').waitFor();
  await readout.filter({ hasText: /ms · .+ fps/ }).waitFor();
  await state('Exact minimum', 1, 0, 'gap 0.25 · separated · faces 6 / 0');
  for (const label of ['Minimum distance', 'Exact minimum', 'Signed separation']) {
    assert(await page.getByRole('radio', { name: label, exact: true }).evaluate((b) => b.scrollWidth <= b.clientWidth + 1 && b.scrollHeight <= b.clientHeight + 1));
  }
  assert.equal(await frame.locator('.live-ui').count(), 1);
  assert.equal(await page.locator('[data-preview-controls] .live-controls').count(), 1);
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  await page.getByRole('button', { name: 'Hide 3D preview', exact: true }).click();
  assert.equal(await frame.locator('.live-ui').count(), 0);
  for (const [path, n] of [['/', 2], ['/docs/proximity/', 1], ['/brand/', 1]]) {
    await page.goto(url(path), { waitUntil: 'domcontentloaded' });
    const links = await page.getByRole('link', { name: 'Uverse', exact: true }).evaluateAll((items) => items.map((a) => [a.href, a.target, a.relList.contains('noopener')]));
    assert.deepEqual(links, Array.from({ length: n }, () => ['https://uverse.dev/', '_blank', true]), path);
  }
  assert.deepEqual(errors, []);
  assert.equal(await deployment(), expectedWasm, 'same deployed package after verification');
  console.log(JSON.stringify({ source_commit: expectedCommit, origin: root.origin, wasm_sha256: expectedWasm, browser_and_http_assets: Object.fromEntries(assets), adapter, full_field_exact_reports: reports.length, states, mobile: true, uverse_links: 4, errors }, null, 2));
} finally {
  await browser.close();
}

