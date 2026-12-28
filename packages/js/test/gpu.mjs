// Compares WebGPU results with the CPU's in real browsers: the numbers after
// copying them back, and the pictures that three.js draws without copying.
//
//   node test/gpu.mjs [--measure] [--only=booleans,meshes,operations,helpers,pictures] [chromium webkit firefox]
//
// A browser without WebGPU must say so and is not a failure. `--required`
// makes it one.
import { fileURLToPath } from 'node:url';
import playwright from 'playwright-core';
import { build, preview } from 'vite';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const options = process.argv.slice(2);
const names = options.filter((option) => !option.startsWith('--'));
const outDir = mkdtempSync(join(tmpdir(), 'crater-js-gpu-'));
const shared = { root: fileURLToPath(new URL('./gpu', import.meta.url)), configFile: false, logLevel: 'error' };
await build({ ...shared, base: './', build: { outDir, target: 'es2022', emptyOutDir: true }, worker: { format: 'es' } });
const server = await preview({ ...shared, build: { outDir }, preview: { port: 0, host: 'localhost' } });
const launch = {
  chromium: { channel: 'chromium', args: ['--enable-unsafe-webgpu', ...(process.platform === 'linux' ? ['--enable-features=Vulkan', '--use-webgpu-adapter=swiftshader'] : [])] },
  firefox: { firefoxUserPrefs: { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true } },
  webkit: {},
};

let failed = false;
for (const name of names.length ? names : ['chromium']) {
  const browser = await playwright[name].launch(launch[name]);
  const page = await browser.newPage();
  const messages = [];
  page.on('console', (message) => ['error', 'warning'].includes(message.type()) && messages.push(message.text().slice(0, 500)));
  page.on('pageerror', (error) => messages.push(String(error)));
  try {
    await page.goto(server.resolvedUrls.local[0] + `?${options.filter((option) => /^--(measure|only=|operation=)/.test(option)).map((option) => option.slice(2)).join('&')}`);
    await page.waitForFunction(() => globalThis.result, undefined, { timeout: 170_000 });
    const result = await page.evaluate(() => globalThis.result);
    if (result.failed) throw new Error(result.failed);
    if (result.missing) {
      if (options.includes('--required')) throw new Error(result.missing);
      console.log(`– ${name} ${browser.version()}: ${result.missing}`);
    } else {
      if (result.problems.length) throw new Error(result.problems.slice(0, 40).join('\n'));
      console.log(`✔ ${name} ${browser.version()}: ${result.checked} results equal the CPU's, ready in ${Math.round(result.ready)} ms${result.different ? `, pixels that differ: ${JSON.stringify(result.different)}` : ''}`);
    }
    for (const { name, error, ...modes } of result.speed ?? []) console.log(`  ${name}: ${error ? `${error}, ` : ''}${Object.entries(modes).map(([mode, { first, again }]) => `${mode} ${again.toFixed(1)} ms (first ${first.toFixed(0)})`).join(', ')}`);
  } catch (error) {
    failed = true;
    console.log(`✖ ${name}: ${error.message}\n${messages.slice(0, 10).join('\n')}`);
  }
  await browser.close();
}
await server.close();
rmSync(outDir, { recursive: true, force: true });
process.exit(failed ? 1 : 0);
