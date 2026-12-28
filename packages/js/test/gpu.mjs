// Compares WebGPU results with the CPU's in real browsers: the numbers after
// copying them back, and the pictures that three.js draws without copying.
//
//   node test/gpu.mjs [--measure] [--only=booleans,meshes,operations,settings,resident,helpers,failures,pictures] [chromium webkit firefox]
//
// A browser without WebGPU must say so and is not a failure. `--required`
// makes it one. `--software` is for machines without a graphics card,
// `--may-refuse=inspect,repair` for drivers that cannot compile every shader.
import { fileURLToPath } from 'node:url';
import playwright from 'playwright-core';
import { build, preview } from 'vite';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const options = process.argv.slice(2);
const software = options.includes('--software');
const names = options.filter((option) => !option.startsWith('--'));
const outDir = mkdtempSync(join(tmpdir(), 'crater-js-gpu-'));
const shared = { root: fileURLToPath(new URL('./gpu', import.meta.url)), configFile: false, logLevel: 'error' };
await build({ ...shared, base: './', build: { outDir, target: 'es2022', emptyOutDir: true }, worker: { format: 'es' } });
const server = await preview({ ...shared, build: { outDir }, preview: { port: 0, host: 'localhost' } });
const launch = {
  chromium: { channel: 'chromium', args: ['--enable-unsafe-webgpu', ...(process.platform === 'linux' ? ['--enable-features=Vulkan'] : []), ...(software ? ['--use-webgpu-adapter=swiftshader'] : [])] },
  firefox: { firefoxUserPrefs: { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true } },
  webkit: {},
};

const measured = options.filter((option) => /^--(measure|operation=|may-refuse=)/.test(option)).map((option) => option.slice(2));
const only = options.find((option) => option.startsWith('--only='))?.slice(7).split(',');
const parts = only ?? ['booleans', 'meshes', 'operations', 'settings', 'resident', 'helpers', 'failures', 'pictures', ...(options.includes('--measure') ? ['speed', 'speed-operations'] : [])];

let failed = false;
for (const name of names.length ? names : ['chromium']) {
  // Each part gets a browser and a time limit of its own.
  for (const part of parts) {
    const browser = await playwright[name].launch(launch[name]);
    const page = await browser.newPage();
    const messages = [];
    page.on('console', (message) => ['error', 'warning'].includes(message.type()) && messages.push(message.text().slice(0, 500)));
    page.on('pageerror', (error) => messages.push(String(error)));
    const started = performance.now();
    try {
      await page.goto(server.resolvedUrls.local[0] + `?${[`only=${part}`, ...measured].join('&')}`);
      await page.waitForFunction(() => globalThis.result, undefined, { timeout: software ? 600_000 : 170_000 });
      const result = await page.evaluate(() => globalThis.result);
      if (result.failed) throw new Error(result.failed);
      if (result.missing) {
        if (options.includes('--required')) throw new Error(result.missing);
        console.log(`– ${name} ${browser.version()}: ${result.missing}`);
        await browser.close();
        break;
      }
      if (result.problems.length) throw new Error(result.problems.slice(0, 60).join('\n'));
      const seconds = ((performance.now() - started) / 1000).toFixed(0);
      const done = result.different ? `pixels that differ: ${JSON.stringify(result.different)}` : part === 'failures' ? `${result.checked} failures are reported` : result.checked ? `${result.checked} results equal the CPU's` : 'measured';
      console.log(`✔ ${name} ${browser.version()}, ${part}: ${done}${result.uploaded?.length ? `, uploaded: ${result.uploaded.join('; ')}` : ''}${result.refused.length ? `, but this driver refused ${result.refused.join(', ')}` : ''} (${seconds} s)`);
      for (const { name, error, ...modes } of result.speed ?? []) console.log(`  ${name}: ${error ? `${error}, ` : ''}${Object.entries(modes).map(([mode, { first, again }]) => `${mode} ${again.toFixed(1)} ms (first ${first.toFixed(0)})`).join(', ')}`);
    } catch (error) {
      failed = true;
      console.log(`✖ ${name}, ${part}: ${error.message}\n${messages.slice(0, 10).join('\n')}`);
    }
    await browser.close();
  }
}
await server.close();
rmSync(outDir, { recursive: true, force: true });
process.exit(failed ? 1 : 0);
