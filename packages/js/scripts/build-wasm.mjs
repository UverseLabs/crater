// Builds crates/crater-js into wasm/. Needs Rust and wasm-pack.
import { spawnSync } from 'node:child_process';
import { copyFileSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../..', import.meta.url));
const build = ['build', 'crates/crater-js', '--target', 'web', '--release', '--no-pack', '--out-dir', '../../packages/js/wasm', '--out-name', 'crater_js'];
const { status, error } = spawnSync('wasm-pack', build, { cwd: root, stdio: 'inherit' });
if (error) throw error;
if (status) process.exit(status);
// wasm-pack ignores everything it writes, and npm would then leave it out of the package.
rmSync(new URL('../wasm/.gitignore', import.meta.url), { force: true });
copyFileSync(new URL('../../../THIRD-PARTY-NOTICES.md', import.meta.url), new URL('../THIRD-PARTY-NOTICES.md', import.meta.url));
