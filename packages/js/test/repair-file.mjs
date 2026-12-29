// From packages/js after the build: node test/repair-file.mjs [chrome]
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';
import { inspect, readMesh, writeMesh } from '@uverse.dev/crater';

// A tetrahedron missing one face, away from the origin.
const part = await readMesh(new TextEncoder().encode(`v 12 21 42
v 15 21 42
v 12 23 42
v 12 21 43
f 1 3 2
f 1 2 4
f 2 3 4
`));
const before = await inspect(part);
assert.equal(before.closed, false);

const root = fileURLToPath(new URL('../examples', import.meta.url));
const server = await createServer({ root, server: { host: '127.0.0.1', port: 0, watch: null } });
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ channel: process.argv[2] ?? 'chromium' });
  const page = await browser.newPage();
  const url = server.resolvedUrls.local[0] + 'repair-file/';
  assert.equal((await page.goto(url)).status(), 200);
  const link = page.getByRole('link', { name: 'Download STL' });
  for (const format of ['obj', 'ply', 'stl']) {
    const bytes = await writeMesh(part, format);
    await page.evaluate(({ format, bytes }) => {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(new File([new Uint8Array(bytes)], 'part.' + format));
      window.dispatchEvent(new DragEvent('drop', { dataTransfer }));
    }, { format, bytes: [...bytes] });
    await link.waitFor();
    assert.match(await page.locator('output').innerText(), /Closed · Holes filled: 1/);
    const pending = page.waitForEvent('download');
    await link.click();
    const file = await pending;
    assert.equal(file.suggestedFilename(), 'part-repaired.stl');
    const chunks = [];
    for await (const chunk of await file.createReadStream()) chunks.push(chunk);
    const after = await inspect(await readMesh(Buffer.concat(chunks), { weld: true }));
    assert.equal(after.closed, true);
    assert.equal(after.triangles, 4);
    assert.deepEqual(after.min, before.min);
    assert.deepEqual(after.max, before.max);
    console.log(`✔ ${format} → closed STL, same bounds`);
  }
  await page.locator('input').setInputFiles({ name: 'bad.stl', mimeType: 'model/stl', buffer: Buffer.from('invalid') });
  await page.getByText(/Could not repair/).waitFor();
  assert.equal(await link.isVisible(), false);
} finally {
  await browser?.close();
  await server.close();
}
