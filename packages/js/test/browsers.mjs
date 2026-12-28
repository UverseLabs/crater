// Runs the same work in Chromium, Firefox and WebKit as in Node and compares
// every result byte for byte: from a Vite build, from Vite's dev server, from
// another site as a CDN would, and without a worker.
//
//   node test/browsers.mjs [chromium firefox webkit]
//
// Install the browsers once with `npx playwright-core install`.
import assert from 'node:assert/strict';
import { createServer as createHttp } from 'node:http';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import playwright from 'playwright-core';
import { build, createServer, preview } from 'vite';
import * as crater from '@uverse.dev/crater';
import { work } from './work.mjs';

const names = process.argv.length > 2 ? process.argv.slice(2) : ['chromium', 'firefox', 'webkit'];
const root = fileURLToPath(new URL('./page', import.meta.url));
const base = fileURLToPath(new URL('..', import.meta.url));
const expected = await work(crater);
const outDir = mkdtempSync(join(tmpdir(), 'crater-js-'));

const shared = { root, configFile: false, logLevel: 'warn', optimizeDeps: { exclude: ['@uverse.dev/crater'] } };
await build({ ...shared, base: './', build: { outDir, target: 'es2022', emptyOutDir: true }, worker: { format: 'es' } });
const built = await preview({ ...shared, build: { outDir }, preview: { port: 0, host: '127.0.0.1' } });
const dev = await createServer({ ...shared, server: { port: 0, host: '127.0.0.1', fs: { allow: [base] }, watch: null } });
await dev.listen();

// The package as published, on a site of its own, and a page that uses it without a bundler.
const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
const serve = (handler) => new Promise((done) => { const server = createHttp(handler).listen(0, '127.0.0.1', () => done({ server, url: `http://127.0.0.1:${server.address().port}` })); });
const file = (response, path) => {
  try {
    const content = readFileSync(path);
    response.writeHead(200, { 'content-type': types[extname(path)] ?? 'text/plain', 'access-control-allow-origin': '*' }).end(content);
  } catch {
    response.writeHead(404).end();
  }
};
const cdn = await serve((request, response) => file(response, join(base, normalize(new URL(request.url, 'http://x').pathname))));
const imports = { three: `${cdn.url}/node_modules/three/build/three.module.js`, '@uverse.dev/crater': `${cdn.url}/dist/index.js`, '@uverse.dev/crater/three': `${cdn.url}/dist/three.js` };
const plain = await serve((request, response) => {
  const { pathname } = new URL(request.url, 'http://x');
  if (pathname === '/') response.writeHead(200, { 'content-type': 'text/html' }).end(`<!doctype html><script type="importmap">${JSON.stringify({ imports })}</script><script type="module" src="/page/main.js"></script>`);
  else file(response, join(base, 'test', normalize(pathname)));
});

const pages = {
  build: built.resolvedUrls.local[0],
  dev: dev.resolvedUrls.local[0],
  cdn: plain.url,
  'no worker': `${built.resolvedUrls.local[0]}?mode=no-worker`,
};
let failed = false;
try {
  await Promise.all(
    names.map(async (name) => {
      const browser = await playwright[name].launch(name === 'chromium' ? { channel: 'chromium' } : {});
      for (const [kind, url] of Object.entries(pages)) {
        const page = await browser.newPage();
        const messages = [];
        page.on('console', (message) => messages.push(message.text()));
        page.on('pageerror', (error) => messages.push(String(error)));
        try {
          await page.goto(url);
          await page.waitForFunction(() => globalThis.result, undefined, { timeout: 60_000 });
          const result = await page.evaluate(() => globalThis.result);
          assert.equal(result.failed, undefined);
          assert.deepEqual(result.sums, expected);
          assert.equal(result.workers, kind === 'no worker' ? 0 : 1);
          assert.deepEqual(result.refused, [true, 'open-mesh']);
          assert.equal(result.triangles, 1);
          const ms = (value) => `${Math.round(value)} ms`;
          console.log(`✔ ${name} ${browser.version()}, ${kind}: ready in ${ms(result.ready)}, 700k triangles cut in ${ms(result.first)}, again in ${ms(result.again)}, longest pause ${ms(result.longest)}`);
        } catch (error) {
          failed = true;
          console.log(`✖ ${name}, ${kind}: ${error.message}\n${messages.join('\n')}`);
        }
        await page.close();
      }
      await browser.close();
    }),
  );
} finally {
  await Promise.all([built.close(), dev.close()]);
  cdn.server.close();
  plain.server.close();
  rmSync(outDir, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
