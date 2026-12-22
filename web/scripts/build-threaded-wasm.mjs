import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const nightly = 'nightly-2025-11-15'
const webDirectory = fileURLToPath(new URL('..', import.meta.url))
const cargo = spawnSync('rustup', ['which', '--toolchain', nightly, 'cargo'], {
  encoding: 'utf8',
})
if (cargo.error) throw cargo.error
if (cargo.status !== 0) process.exit(cargo.status ?? 1)

const result = spawnSync(
  'wasm-pack',
  [
    'build',
    '../crates/crater-wasm',
    '--target',
    'web',
    '--out-dir',
    '../../web/src/wasm/pkg',
    '--release',
    '--features',
    'wasm-threads',
    '-Z',
    'build-std=panic_abort,std',
  ],
  {
    cwd: webDirectory,
    env: {
      ...process.env,
      CARGO: cargo.stdout.trim(),
      RUSTFLAGS: [
        '-C target-feature=+atomics,+bulk-memory',
        '-C link-arg=--shared-memory',
        '-C link-arg=--max-memory=2147483648',
        '-C link-arg=--import-memory',
        '-C link-arg=--export=__wasm_init_tls',
        '-C link-arg=--export=__tls_size',
        '-C link-arg=--export=__tls_align',
        '-C link-arg=--export=__tls_base',
      ].join(' '),
      RUSTUP_TOOLCHAIN: nightly,
    },
    stdio: 'inherit',
  },
)

if (result.error) throw result.error
process.exitCode = result.status ?? 1
