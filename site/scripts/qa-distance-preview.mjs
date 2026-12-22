// Pass a published site origin and its expected Git commit, or a local origin and packaged WASM SHA256.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { chromium } from 'playwright-core';

const origin = process.argv[2] ?? 'http://127.0.0.1:5182';
const expected = process.argv[3]?.toLowerCase();
const local = ['localhost', '127.0.0.1', '[::1]'].includes(new URL(origin).hostname);
let deployment;
let expectedWasm;
if (expected && /^[0-9a-f]{40}$/.test(expected)) {
  const metadata = new URL('/deployment.json', origin);
  metadata.searchParams.set('verify', String(Date.now()));
  const response = await fetch(metadata, { cache: 'no-store' });
  assert.equal(response.ok, true, 'deployment manifest is available');
  deployment = await response.json();
  assert.equal(deployment.source_commit, expected, 'deployed Git revision');
  assert.match(deployment.wasm_sha256, /^[0-9a-f]{64}$/i, 'deployed WASM SHA256');
  expectedWasm = deployment.wasm_sha256.toLowerCase();
} else {
  assert.ok(local, 'pass the expected full Git commit when checking a published origin');
  if (expected) assert.match(expected, /^[0-9a-f]{64}$/);
  expectedWasm = expected;
}
const browser = await chromium.launch({
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : { channel: 'chrome' }),
  args: ['--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu'],
});

try {
  const page = await browser.newPage({ viewport: { width: 1500, height: 1080 } });
  const errors = [];
  const wasm = new Set();
  page.on('pageerror', (error) => errors.push(error.message));
  await page.context().route('**/crater_wasm_bg.wasm', async (route) => {
    const response = await route.fetch();
    assert.equal(response.ok(), true);
    const body = await response.body();
    wasm.add(createHash('sha256').update(body).digest('hex'));
    await route.fulfill({ response, body });
  });
  await page.goto(new URL('/docs/distance/', origin).href, { waitUntil: 'domcontentloaded' });
  assert.match(await page.title(), /Distance fields/i);
  assert.equal(await page.getByRole('heading', { name: 'Distance fields', exact: true }).count(), 1);
  const response = await page.request.get(new URL('/docs/measurements.json', origin).href);
  assert.equal(response.ok(), true, 'distance measurements are available');
  const { features, sizes } = await response.json();
  const distance = features.find(feature => feature.id === 'distance');
  const rows = page.locator('table.lane-table tbody tr');
  assert.equal(await rows.count(), sizes.length);
  for (const [index, size] of sizes.entries()) {
    const row = rows.nth(index);
    assert.equal(await row.locator('th').evaluate(th => th.firstChild.textContent.trim()), size);
    const cpu = distance.rows[size].cpu;
    const cell = row.locator('td[data-label="CPU"]');
    assert.equal(await cell.locator('[title="CPU timing pending"]').count(), cpu === null ? 1 : 0, size);
    if (cpu === null) {
      assert.equal(await cell.innerText(), 'pending');
    } else {
      assert.ok(Number.isFinite(cpu) && cpu > 0, size);
      const digits = cpu >= 100 ? 0 : cpu >= 10 ? 1 : cpu >= 1 ? 2 : 3;
      const expectedMs = cpu.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
      assert.equal(await cell.evaluate(td => td.firstChild.textContent.trim()), expectedMs, size);
    }
  }

  const adapter = await page.evaluate(async () => {
    const found = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    return found && { vendor: found.info.vendor, architecture: found.info.architecture, fallback: found.info.isFallbackAdapter };
  });
  assert.ok(adapter && !adapter.fallback && !/swiftshader/i.test(adapter.architecture), 'physical WebGPU adapter required');
  const frame = page.locator('[data-preview-frame]');
  await frame.scrollIntoViewIfNeeded();
  const readout = page.locator('[data-viewer-status] .live-readout');
  const results = [];
  for (const [lane, label] of [['cpu', 'CPU'], ['emit', 'GPU → CPU']]) {
    await page.locator('[data-viewer-modes] button[data-lane=' + lane + ']').click();
    for (const axis of ['X', 'Y', 'Z']) {
      const pick = page.getByRole('radio', { name: axis, exact: true });
      await pick.hover();
      await page.waitForSelector('[data-auto="0.00"]');
      await pick.click();
      await page.waitForFunction(({ axis, label }) => {
        const text = document.querySelector('[data-viewer-status] .live-readout')?.textContent ?? '';
        const selected = document.querySelector('[data-viewer-modes] [aria-pressed="true"]');
        return text.includes(axis + ' =') && text.includes('distance samples') && text.includes(' fps') && selected?.getAttribute('aria-label') === label;
      }, { axis, label }, { timeout: 20000 });
      assert.equal(await pick.getAttribute('aria-checked'), 'true');
      results.push({ lane, axis, readout: await readout.innerText() });
    }
  }

  await page.setViewportSize({ width: 390, height: 844 });
  const toggle = page.getByRole('button', { name: 'Show 3D preview', exact: true });
  await toggle.click();
  await frame.locator('.live-ui').waitFor();
  assert.equal(await frame.locator('.live-ui').count(), 1);
  assert.equal(await page.locator('[data-preview-controls] .live-controls').count(), 1);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), true);
  await page.getByRole('button', { name: 'Hide 3D preview', exact: true }).click();
  assert.equal(await frame.locator('.live-ui').count(), 0);

  await page.setViewportSize({ width: 1500, height: 1080 });
  const operations = [];
  for (const route of ['icp', 'icpplane', 'slice']) {
    await page.goto(new URL('/docs/' + route + '/', origin).href, { waitUntil: 'domcontentloaded' });
    await frame.scrollIntoViewIfNeeded();
    if (route === 'slice') {
      for (const [lane, label] of [['cpu', 'one-shot CPU slice'], ['emit', 'GPU → CPU contours']]) {
        await page.locator('[data-viewer-modes] button[data-lane=' + lane + ']').click();
        await page.waitForFunction((label) => {
          const text = document.querySelector('[data-viewer-status] .live-readout')?.textContent ?? '';
          return /[1-9][\d,]* contour segments/.test(text) && text.includes(label);
        }, label, { timeout: 25000 });
        operations.push({ route, lane, readout: await readout.innerText() });
      }
    } else {
      await page.waitForFunction(() => {
        const text = document.querySelector('[data-viewer-status] .live-readout')?.textContent ?? '';
        return /iteration [1-9]\d* of \d+/.test(text) && text.includes('prepared CPU target');
      }, undefined, { timeout: 25000 });
      operations.push({ route, lane: 'cpu', readout: await readout.innerText() });
    }
  }

  const links = [];
  for (const [route, count] of [['/', 2], ['/docs/distance/', 1], ['/brand/', 1]]) {
    await page.goto(new URL(route, origin).href, { waitUntil: 'domcontentloaded' });
    const anchors = await page.getByRole('link', { name: 'Uverse', exact: true }).evaluateAll((items) =>
      items.map((a) => ({ href: a.href, target: a.target, openerProtected: a.relList.contains('noopener') })));
    assert.equal(anchors.length, count, route);
    assert.ok(anchors.every((a) => a.href === 'https://uverse.dev/' && a.target === '_blank' && a.openerProtected), route);
    links.push({ route, anchors });
  }
  assert.equal(wasm.size, 1, 'one shipped WASM digest');
  if (expectedWasm) assert.equal([...wasm][0], expectedWasm);
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ origin, sourceCommit: deployment?.source_commit, adapter, wasmSha256: [...wasm][0], results, operations, links, errors }, null, 2));
} finally {
  await browser.close();
}
