// A lower-resolution level of a model, computed by Crater itself: the site's
// wasm build (public/live/pkg, `npm run wasm`) runs `simplify_mesh` (greedy
// quadric edge collapse, conservative options) on an OBJ and writes the
// result as OBJ, ready for scripts/convert-model.mjs. For scans too dense to
// re-simplify every frame in the browser; the preview then starts from this
// level and models.json records the source triangle count.
//
// Usage: node scripts/model-lod.mjs <in.obj> <target triangles> <out.obj> [--time]
//   --time  also time simplify calls from the level down to 5%, as the
//           simplify preview makes them (one wasm thread, like the page)
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const SITE = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const [input, targetArg, output] = process.argv.slice(2);
if (!input || !targetArg || !output) {
  console.error('usage: node scripts/model-lod.mjs <in.obj> <target triangles> <out.obj> [--time]');
  process.exit(2);
}
const pkg = join(SITE, 'public', 'live', 'pkg');
const wasm = await import(pathToFileURL(join(pkg, 'crater_wasm.js')).href);
wasm.initSync({ module: readFileSync(join(pkg, 'crater_wasm_bg.wasm')) });

function readObj(path) {
  const v = [];
  const f = [];
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    const t = line.trim().split(/\s+/);
    if (t[0] === 'v') v.push(+t[1], +t[2], +t[3]);
    else if (t[0] === 'f') {
      const ids = t.slice(1).map((s) => parseInt(s.split('/')[0], 10) - 1);
      for (let k = 1; k + 1 < ids.length; k++) f.push(ids[0], ids[k], ids[k + 1]);
    }
  }
  return { positions: new Float32Array(v), indices: new Uint32Array(f) };
}

const source = readObj(input);
const sourceTriangles = source.indices.length / 3;
const target = Number(targetArg);
const site = new wasm.SiteMesh(source.positions, source.indices);
const t0 = performance.now();
const level = site.simplify(Math.min(1, target / sourceTriangles));
const ms = performance.now() - t0;
const positions = level.positions;
const indices = level.indices;
const lines = [`# Crater simplify_mesh: ${sourceTriangles} -> ${indices.length / 3} triangles`];
for (let i = 0; i < positions.length; i += 3) lines.push(`v ${positions[i]} ${positions[i + 1]} ${positions[i + 2]}`);
for (let t = 0; t < indices.length; t += 3) lines.push(`f ${indices[t] + 1} ${indices[t + 1] + 1} ${indices[t + 2] + 1}`);
writeFileSync(output, lines.join('\n') + '\n');
console.log(`simplify_mesh ${sourceTriangles} -> ${indices.length / 3} triangles in ${ms.toFixed(0)} ms; wrote ${output}`);

if (process.argv.includes('--time')) {
  const lod = new wasm.SiteMesh(new Float32Array(positions), new Uint32Array(indices));
  for (const ratio of [1, 0.5, 0.2, 0.05]) {
    const s = performance.now();
    const out = lod.simplify(ratio);
    console.log(`  from the level, ratio ${ratio}: ${(performance.now() - s).toFixed(1)} ms -> ${out.indices.length / 3} triangles`);
  }
}
