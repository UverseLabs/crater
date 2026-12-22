// Run against the site with its Wasm package, e.g. node scripts/qa-preview-mount.mjs http://localhost:5182
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';

const base = process.argv[2] ?? 'http://127.0.0.1:5182';
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });
let release;
const pause = new Promise((resolve) => {
  release = resolve;
});
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await page.route('**/live/pkg/crater_wasm.js', async (route) => {
    if (route.request().method() === 'HEAD') await pause;
    await route.continue();
  });
  const requested = page.waitForRequest((request) =>
    request.method() === 'HEAD' && request.url().endsWith('/live/pkg/crater_wasm.js'));
  await page.goto(new URL('/docs/triangulation/', base).href, { waitUntil: 'domcontentloaded' });
  await requested;
  const open = page.getByRole('button', { name: 'Show 3D preview', exact: true });
  const close = page.getByRole('button', { name: 'Hide 3D preview', exact: true });
  const frame = page.locator('[data-preview-frame]');
  const controllers = frame.locator('.live-ui');
  const panels = page.locator('[data-preview-controls] .live-controls');
  await open.click();
  await close.click();
  await open.click();
  await frame.scrollIntoViewIfNeeded();
  release();
  await page.locator('[data-viewer-status] .live-figures').filter({ hasText: /ms · .+ fps/ }).waitFor();
  assert.equal(await page.locator('[data-viewer-modes] [data-lane]').count(), 3);
  assert.equal(await controllers.count(), 1);
  assert.equal(await panels.count(), 1);

  await close.click();
  assert.equal(await controllers.count(), 0);
  assert.equal(await panels.count(), 0);
  await open.click();
  await frame.scrollIntoViewIfNeeded();
  await page.locator('[data-viewer-status] .live-figures').filter({ hasText: /ms · .+ fps/ }).waitFor();
  assert.equal(await page.locator('[data-viewer-modes] [data-lane]').count(), 3);
  assert.equal(await controllers.count(), 1);
  assert.equal(await panels.count(), 1);
} finally {
  release();
  await browser.close();
}
