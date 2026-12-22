// Exactness QA of the hero's three lanes: the same cuts on the moon body in
// the CPU, GPU → CPU and GPU lanes, and a hash of each lane's result. The GPU
// lane's result is read back from its render buffers (indexed-indirect draw
// arguments, vec4 positions) for the check only.
//   node scripts/qa-hero-lanes.mjs [base URL]
// Env: LEVEL (body detail, default 6: 81,920 triangles), CUTS (default 12).
// Two hashes per lane: `ordered` (the triangles as listed, positions as f32
// bits) and `set` (each triangle rotated to start at its smallest vertex,
// orientation kept, then the list sorted): the lanes must agree on `set`
// (the same triangles and bits; the GPU lane lists them in its own order).
// Exits 1 when a lane differs from the CPU lane. Needs WebGPU.
// TIME=N also times N Booleans per lane with no drawing on the page (fresh
// impactors every call, lanes interleaved; GPU lane until its completion
// fence): the lanes' cost without a renderer sharing the GPU or the thread.
// Hold the GPU lock for TIME runs.
import { chromium } from 'playwright-core';
import { readdirSync } from 'node:fs';
import { join } from 'node:path';

const [base = 'http://127.0.0.1:5191'] = process.argv.slice(2);
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const level = Number(process.env.LEVEL ?? 6);
const cuts = Number(process.env.CUTS ?? 12);
const time = Number(process.env.TIME ?? 0);
const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU'];
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
const page = await (await browser.newContext()).newPage();
const logs = [];
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
// A page of the site that does not start the hero (no second worker).
await page.goto(base + '/brand/', { waitUntil: 'load' });
const report = await page.evaluate(
  async ({ level, cuts, time }) => {
    const { makeBody } = await import('/src/hero/body.ts');
    const { unitShape, KINDS } = await import('/src/hero/shapes.ts');
    const pkg = new URL('/live/pkg/', location.href).href;
    const wasm = await import(/* @vite-ignore */ `${pkg}crater_wasm.js`);
    await wasm.default({ module_or_path: `${pkg}crater_wasm_bg.wasm` });
    const body = makeBody(level);
    const craters = await wasm.SiteCraters.create(body.positions, body.indices, true);
    if (craters.gpuError) return { error: `no GPU lanes: ${craters.gpuError}` };
    const device = craters.gpuDevice;

    // A seeded generator: the same cuts every run.
    let seed = 0x9e3779b9;
    const rand = () => {
      seed ^= seed << 13;
      seed ^= seed >>> 17;
      seed ^= seed << 5;
      return (seed >>> 0) / 4294967296;
    };
    // One to three impactors, disjoint, each sunk into the surface.
    const makeTool = () => {
      const count = 1 + Math.floor(rand() * 3);
      const positions = [];
      const indices = [];
      const placed = [];
      while (placed.length < count) {
        const z = rand() * 2 - 1;
        const phi = rand() * Math.PI * 2;
        const d = [Math.sqrt(1 - z * z) * Math.cos(phi), Math.sqrt(1 - z * z) * Math.sin(phi), z];
        const size = 0.06 + rand() * 0.18;
        if (placed.some((p) => Math.hypot(p.d[0] - d[0], p.d[1] - d[1], p.d[2] - d[2]) < (p.size + size) * 1.6)) continue;
        placed.push({ d, size });
        const shape = unitShape(KINDS[Math.floor(rand() * KINDS.length)]);
        // Local −y into the body: y along d, x and z any perpendicular pair,
        // spun about y.
        const up = d;
        const a = Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
        let x = [up[1] * a[2] - up[2] * a[1], up[2] * a[0] - up[0] * a[2], up[0] * a[1] - up[1] * a[0]];
        const lx = Math.hypot(...x);
        x = x.map((v) => v / lx);
        const zz = [x[1] * up[2] - x[2] * up[1], x[2] * up[0] - x[0] * up[2], x[0] * up[1] - x[1] * up[0]];
        const spin = rand() * Math.PI * 2;
        const c = Math.cos(spin), s = Math.sin(spin);
        const ex = x.map((v, i) => c * v + s * zz[i]);
        const ez = x.map((v, i) => -s * v + c * zz[i]);
        const centre = d.map((v) => v * (1.0 + size * 0.15));
        const v0 = positions.length / 3;
        const p = shape.positions;
        for (let i = 0; i < p.length; i += 3) {
          for (let k = 0; k < 3; k++) positions.push(centre[k] + size * (p[i] * ex[k] + p[i + 1] * up[k] + p[i + 2] * ez[k]));
        }
        for (const i of shape.indices) indices.push(v0 + i);
      }
      return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
    };

    const fnv = (words) => {
      let h1 = 0x811c9dc5, h2 = 0x01000193;
      for (let i = 0; i < words.length; i++) {
        h1 = Math.imul(h1 ^ words[i], 0x01000193) >>> 0;
        h2 = Math.imul(h2 ^ words[i], 0x5bd1e995) >>> 0;
      }
      return h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0');
    };
    // Triangles as f32 bit patterns: ordered, and as a canonical set.
    const hashes = (bits, stride, indices) => {
      const T = indices.length / 3;
      const ordered = new Uint32Array(T * 9);
      const tris = [];
      for (let t = 0; t < T; t++) {
        const v = [0, 1, 2].map((k) => Array.from(bits.subarray(indices[t * 3 + k] * stride, indices[t * 3 + k] * stride + 3)));
        ordered.set([...v[0], ...v[1], ...v[2]], t * 9);
        const less = (a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
        let m = 0;
        if (less(v[1], v[m]) < 0) m = 1;
        if (less(v[2], v[m]) < 0) m = 2;
        tris.push([...v[m], ...v[(m + 1) % 3], ...v[(m + 2) % 3]]);
      }
      tris.sort((a, b) => {
        for (let i = 0; i < 9; i++) if (a[i] !== b[i]) return a[i] - b[i];
        return 0;
      });
      return { triangles: T, ordered: fnv(ordered), set: fnv(Uint32Array.from(tris.flat())) };
    };
    const read = async (buffer, offset, size) => {
      const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const out = staging.getMappedRange().slice(0);
      staging.unmap();
      staging.destroy();
      return out;
    };

    const rows = [];
    for (let c = 0; c < cuts; c++) {
      const tool = makeTool();
      const row = { cut: c, toolTriangles: tool.indices.length / 3 };
      for (const lane of ['cpu', 'gpu']) {
        const out = await craters.carve(tool.positions.slice(), tool.indices.slice(), lane);
        row[lane] = hashes(new Uint32Array(out.positions.buffer, out.positions.byteOffset, out.positions.length), 3, out.indices);
      }
      const mesh = await craters.carveResident(tool.positions.slice(), tool.indices.slice());
      const args = new Uint32Array(await read(mesh.indirect, 0, 20));
      const [indexCount, , firstIndex, baseVertex] = args;
      const indices = new Uint32Array(await read(mesh.indices, firstIndex * 4, Math.ceil((indexCount * 4) / 4) * 4));
      let top = 0;
      for (const i of indices) top = Math.max(top, i);
      const vertexBytes = (top + 1 + baseVertex) * 16;
      const vertices = new Uint32Array(await read(mesh.vertices, 0, Math.ceil(vertexBytes / 4) * 4));
      const shifted = baseVertex ? indices.map((i) => i + baseVertex) : indices;
      row.resident = hashes(vertices, 4, shifted);
      row.equal = row.gpu.set === row.cpu.set && row.resident.set === row.cpu.set && row.resident.triangles === row.cpu.triangles;
      row.gpuOrdered = row.gpu.ordered === row.cpu.ordered;
      rows.push(row);
    }
    const timing = {};
    if (time) {
      const lanes = ['cpu', 'gpu', 'resident'];
      const ms = { cpu: [], gpu: [], resident: [] };
      for (let i = 0; i < time; i++) {
        for (let k = 0; k < 3; k++) {
          const lane = lanes[(i + k) % 3];
          const tool = makeTool();
          const t0 = performance.now();
          if (lane === 'resident') {
            await craters.carveResident(tool.positions, tool.indices);
            await device.queue.onSubmittedWorkDone();
          } else await craters.carve(tool.positions, tool.indices, lane);
          ms[lane].push(performance.now() - t0);
        }
      }
      const q = (xs, p) => +[...xs].sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(xs.length * p))].toFixed(2);
      for (const l of lanes) timing[l] = { n: ms[l].length, p50: q(ms[l], 0.5), p90: q(ms[l], 0.9) };
    }
    craters.free?.();
    return { level, bodyTriangles: body.indices.length / 3, rows, timing };
  },
  { level, cuts, time },
);
await browser.close();
if (report.error) {
  console.log(report.error);
  process.exit(1);
}
let bad = 0;
for (const r of report.rows) {
  if (!r.equal) bad++;
  console.log(
    `cut ${r.cut} (${r.toolTriangles} tool triangles): CPU ${r.cpu.triangles} ${r.cpu.set} · GPU → CPU ${r.gpu.triangles} ${r.gpu.set}${r.gpuOrdered ? ' (same order)' : ''} · GPU ${r.resident.triangles} ${r.resident.set} · ${r.equal ? 'equal' : 'DIFFERENT'}`,
  );
}
if (time) console.log('time (ms, no drawing):', JSON.stringify(report.timing));
for (const l of logs) console.log(l);
console.log(`${report.rows.length - bad} of ${report.rows.length} cuts bit-identical in all three lanes (body ${report.bodyTriangles} triangles)`);
if (bad || logs.length) process.exit(1);
