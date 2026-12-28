// Builds crates/crater-js twice: wasm/ for the CPU and wasm-gpu/ with WebGPU. Needs Rust and wasm-pack.
import { spawnSync } from 'node:child_process';
import { copyFileSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../..', import.meta.url));
for (const [folder, name, ...features] of [['wasm', 'crater_js'], ['wasm-gpu', 'crater_js_gpu', '--features', 'gpu']]) {
  const build = ['build', 'crates/crater-js', '--target', 'web', '--release', '--no-pack', '--out-dir', `../../packages/js/${folder}`, '--out-name', name, '--', ...features];
  const { status, error } = spawnSync('wasm-pack', build, { cwd: root, stdio: 'inherit' });
  if (error) throw error;
  if (status) process.exit(status);
  // wasm-pack ignores everything it writes, and npm would then leave it out of the package.
  rmSync(new URL(`../${folder}/.gitignore`, import.meta.url), { force: true });
}
copyFileSync(new URL('../../../THIRD-PARTY-NOTICES.md', import.meta.url), new URL('../THIRD-PARTY-NOTICES.md', import.meta.url));
