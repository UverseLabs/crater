// Runs the watertight tool's fill (packages/js/src/seal.ts, shared with the npm package) on shapes with holes that
// are flat, curved, large, or not holes at all, and checks every edge after.
//
//   node scripts/check-seal.mjs
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const loader = await createServer({ configFile: false, root: site, logLevel: 'error', optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true, watch: null, ws: false, hmr: false }, appType: 'custom' });
const { seal } = await loader.ssrLoadModule(join(site, '../packages/js/src/seal.ts'));
await loader.close();

const mesh = (positions, indices) => ({ positions: new Float32Array(positions), indices: new Uint32Array(indices) });
/** A ball of `segments` × `rings`, without the faces whose middle `drop` wants gone. */
function ball(segments, rings, drop = () => false, at = [0, 0, 0]) {
  const p = [at[0], at[1], at[2] + 1];
  for (let r = 1; r < rings; r++) for (let s = 0; s < segments; s++) {
    const [u, v] = [(2 * Math.PI * s) / segments, (Math.PI * r) / rings];
    p.push(at[0] + Math.sin(v) * Math.cos(u), at[1] + Math.sin(v) * Math.sin(u), at[2] + Math.cos(v));
  }
  p.push(at[0], at[1], at[2] - 1);
  const id = (r, s) => (r === 0 ? 0 : r === rings ? p.length / 3 - 1 : 1 + (r - 1) * segments + (s % segments));
  const f = [];
  for (let r = 0; r < rings; r++) for (let s = 0; s < segments; s++) {
    if (r > 0) f.push([id(r, s), id(r + 1, s), id(r, s + 1)]);
    if (r < rings - 1) f.push([id(r, s + 1), id(r + 1, s), id(r + 1, s + 1)]);
  }
  return mesh(p, f.filter((t) => !drop([0, 1, 2].map((k) => t.reduce((sum, v) => sum + p[v * 3 + k], 0) / 3))).flat());
}
const join2 = (a, b) => mesh([...a.positions, ...b.positions], [...a.indices, ...[...b.indices].map((v) => v + a.positions.length / 3)]);
const cube = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1];
const sides = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5];

function report({ positions, indices }) {
  const n = positions.length / 3;
  const edges = new Map();
  let volume = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const q = [0, 1, 2].map((k) => [...positions.slice(indices[t + k] * 3, indices[t + k] * 3 + 3)]);
    volume += (q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0])) / 6;
    for (let k = 0; k < 3; k++) {
      const [a, b] = [indices[t + k], indices[t + ((k + 1) % 3)]];
      const key = Math.min(a, b) * n + Math.max(a, b);
      const e = edges.get(key) ?? [0, 0];
      edges.set(key, [e[0] + 1, e[1] + (a < b ? 1 : -1)]);
    }
  }
  return { closed: [...edges.values()].every(([faces, balance]) => faces === 2 && balance === 0), volume };
}

const full = report(ball(64, 32)).volume;
let failed = 0;
function check(name, input, wanted, volume, slack = 0.02) {
  const start = performance.now();
  const out = seal(input);
  const ms = performance.now() - start;
  const r = report(out);
  const ok = r.closed && Object.entries(wanted).every(([k, v]) => out[k] === v) && Math.abs(r.volume - volume) <= slack * Math.max(volume, 1e-9);
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name.padEnd(44)} closed ${r.closed}, ${out.holes} holes, ${out.removed} removed, volume ${r.volume.toFixed(4)} (${volume.toFixed(4)}), ${ms.toFixed(0)} ms`);
}

check('a closed ball stays as it is', ball(64, 32), { holes: 0, removed: 0 }, full);
check('one face missing', mesh([...ball(64, 32).positions], [...ball(64, 32).indices].slice(3)), { holes: 1, removed: 0 }, full);
check('no bottom', ball(64, 32, (c) => c[2] < -0.5), { holes: 1, removed: 0 }, 3.648, 0.01);
check('a hole that bends around the side', ball(64, 32, (c) => c[0] > 0.3 && Math.abs(c[1]) < 0.75 && Math.abs(c[2]) < 0.35), { removed: 0 }, full, 0.2);
check('twelve holes', ball(96, 48, (c) => Math.abs(c[2]) < 0.2 && Math.sin(Math.atan2(c[1], c[0]) * 12) > 0.4), { holes: 12, removed: 0 }, full, 0.03);
check('a rim of 1,500 corners', ball(1500, 40, (c) => c[2] > 0.6), { holes: 1, removed: 0 }, full * 0.896, 0.03);
check('an open box', mesh(cube, sides.slice(6)), { holes: 1, removed: 0 }, 1);
check('a loose flat scrap beside a ball', join2(ball(64, 32), mesh([3, 0, 0, 4, 0, 0, 3, 1, 0], [0, 1, 2])), { holes: 0, removed: 1 }, full);
check('a fin on an edge of a box', mesh([...cube, 0.5, -1, -1], [...sides, 0, 1, 8]), {}, 1, 0.5);
check('two boxes that share an edge', mesh([...cube, ...cube.map((v, i) => (i % 3 === 2 ? v : v + 1))], (() => { const same = new Map([[8, 3], [12, 7]]); return [...sides, ...sides.map((v) => same.get(v + 8) ?? v + 8)]; })()), {}, 2, 0.4);
check('only a flat sheet: nothing is left', mesh([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], [0, 1, 2, 0, 2, 3]), {}, 0);
if (failed) process.exitCode = 1;
