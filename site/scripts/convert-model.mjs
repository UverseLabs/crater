// Converts a 3D model (glTF, GLB, OBJ, or a .zip holding one) into a live
// preview asset: public/models/<feature>.bin, and records it in
// data/models.json. Geometry only: every mesh primitive of the default scene
// is merged into one indexed triangle mesh in world space, vertices are
// welded on exactly equal coordinates (no tolerance), triangles whose corners
// weld onto one vertex are dropped, and nothing is decimated. A model over
// --max-tris is refused: pick a lower LOD or another model instead.
//
// The asset is normalised (bounding box centred at the origin, longest
// extent 2: the plates' model space), positions quantised to snorm16 and
// both buffers meshopt-coded; src/models/ loads it. The mesh facts written to
// models.json (closed, components, boundary loops, ...) are measured on the
// quantised mesh the page actually gets.
//
// Usage:
//   node scripts/convert-model.mjs <input> <feature> [options]
//     --polyhaven <id>     fill name/author/url from the Poly Haven API (CC0)
//     --name, --author, --url, --license, --source   metadata for other sources
//     --reason "<text>"    why this model suits the feature (shown in credits)
//     --include <regex>    only meshes/nodes whose name matches (e.g. LOD0)
//     --exclude <regex>    skip meshes/nodes whose name matches
//     --rotate x:-90,y:30  rigid rotation in degrees, applied in order
//     --shading flat|smooth   how a plain plaster view should shade it
//     --max-tris 60000     refuse larger meshes (no decimation, ever)
//     --dry                print the facts only; write nothing
//     --derived "<text>"   how the asset was derived (e.g. a Crater LOD level)
//     --source-triangles N the source scan's triangle count, for a derived level
//     --obj <out.obj>      write the welded mesh (float, unquantised) as OBJ
//                          and stop; scripts/model-lod.mjs reads it
//     --texture <image>    also write an optional texture: <feature>.webp (the
//                          image re-encoded to WebP within --texture-kb, default
//                          150; a .webp or .avif input is copied as is) and
//                          <feature>.uv.bin, the model's TEXCOORD_0 (OBJ: vt).
//                          Re-encoding needs sharp (npm i --no-save sharp).
//
// A texture never changes the geometry. The exact weld merges UV seams, so the
// UVs live in a separate UV-split mesh (CMUV): each of its vertices names the
// CMDL vertex it sits on plus a UV (a seam repeats a CMDL vertex), and its
// triangles are the CMDL triangles in the same order (corners may be
// rotated; winding is kept). Drawn with
// positions gathered from the CMDL vertices, it is exactly the mesh Crater
// computes on. The converter checks that on the decoded buffers.
//
// Adding a model needs no code: this writes the asset and the models.json
// entry, and src/models/ picks it up by feature on the next build.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

const SITE = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const MODELS_JSON = join(SITE, 'data', 'models.json');
const OUT_DIR = join(SITE, 'public', 'models');
const UV_HEADER = 40; // CMUV: u32[6] + f32[4]

function parseArgs(argv) {
  const pos = [];
  const opt = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      if (key === 'dry') opt.dry = true;
      else opt[key] = argv[++i];
    } else pos.push(a);
  }
  return { pos, opt };
}

// ---------------------------------------------------------------- inputs

/** A zip is unpacked (Windows and Unix `tar` read zips); returns the model file inside. */
function resolveInput(input) {
  let path = resolve(input);
  if (statSync(path).isDirectory() || extname(path).toLowerCase() === '.zip') {
    let dir = path;
    if (!statSync(path).isDirectory()) {
      dir = mkdtempSync(join(tmpdir(), 'crater-model-'));
      execFileSync('tar', ['-xf', path, '-C', dir]);
    }
    const found = [];
    const walk = (d, depth) => {
      for (const e of readdirSync(d, { withFileTypes: true })) {
        const p = join(d, e.name);
        if (e.isDirectory()) walk(p, depth + 1);
        else if (/\.(gltf|glb|obj)$/i.test(e.name)) found.push({ p, depth, rank: /\.obj$/i.test(e.name) ? 1 : 0 });
      }
    };
    walk(dir, 0);
    found.sort((a, b) => a.rank - b.rank || a.depth - b.depth);
    if (!found.length) throw new Error(`${input}: no .gltf, .glb or .obj inside`);
    path = found[0].p;
  }
  return path;
}

const COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

function readAccessor(gltf, buffers, index) {
  const acc = gltf.accessors[index];
  const n = COMPONENTS[acc.type];
  const out = new Float64Array(acc.count * n);
  if (acc.bufferView === undefined) return out;
  const view = gltf.bufferViews[acc.bufferView];
  const buf = buffers[view.buffer];
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const size = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }[acc.componentType];
  const stride = view.byteStride || size * n;
  const base = (view.byteOffset || 0) + (acc.byteOffset || 0);
  const read = {
    5120: (o) => dv.getInt8(o),
    5121: (o) => dv.getUint8(o),
    5122: (o) => dv.getInt16(o, true),
    5123: (o) => dv.getUint16(o, true),
    5125: (o) => dv.getUint32(o, true),
    5126: (o) => dv.getFloat32(o, true),
  }[acc.componentType];
  const norm = acc.normalized ? { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 }[acc.componentType] : 0;
  for (let i = 0; i < acc.count; i++) {
    for (let k = 0; k < n; k++) {
      let v = read(base + i * stride + k * size);
      if (norm) v = Math.max(v / norm, -1);
      out[i * n + k] = v;
    }
  }
  if (acc.sparse) throw new Error('sparse accessors are not supported');
  return out;
}

function mul(a, b) {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}

function nodeMatrix(node) {
  if (node.matrix) return node.matrix;
  const [tx, ty, tz] = node.translation ?? [0, 0, 0];
  const [x, y, z, w] = node.rotation ?? [0, 0, 0, 1];
  const [sx, sy, sz] = node.scale ?? [1, 1, 1];
  return [
    (1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0,
    tx, ty, tz, 1,
  ];
}

/** Every triangle primitive of the default scene, in world space. */
function loadGltf(path, filter) {
  let gltf;
  const buffers = [];
  const raw = readFileSync(path);
  if (raw.toString('ascii', 0, 4) === 'glTF') {
    let o = 12;
    let bin;
    while (o < raw.length) {
      const len = raw.readUInt32LE(o);
      const type = raw.toString('ascii', o + 4, o + 8);
      const chunk = raw.subarray(o + 8, o + 8 + len);
      if (type === 'JSON') gltf = JSON.parse(chunk.toString('utf8'));
      else if (type === 'BIN\0') bin = chunk;
      o += 8 + len;
    }
    (gltf.buffers ?? []).forEach((b, i) => buffers.push(b.uri ? readFileSync(join(dirname(path), decodeURIComponent(b.uri))) : i === 0 ? bin : null));
  } else {
    gltf = JSON.parse(raw.toString('utf8'));
    for (const b of gltf.buffers ?? []) {
      if (b.uri.startsWith('data:')) buffers.push(Buffer.from(b.uri.split(',')[1], 'base64'));
      else buffers.push(readFileSync(join(dirname(path), decodeURIComponent(b.uri))));
    }
  }
  for (const ext of gltf.extensionsRequired ?? []) {
    if (ext !== 'KHR_materials_variants' && !ext.startsWith('KHR_texture') && !ext.startsWith('KHR_materials')) {
      throw new Error(`${path}: requires ${ext} (re-export the model without mesh compression)`);
    }
  }
  const parts = [];
  const visit = (index, parent, names) => {
    const node = gltf.nodes[index];
    const world = mul(parent, nodeMatrix(node));
    const here = [...names, node.name ?? ''];
    if (node.mesh !== undefined) {
      const mesh = gltf.meshes[node.mesh];
      const label = [...here, mesh.name ?? ''].join('/');
      if (filter(label)) {
        for (const prim of mesh.primitives) {
          const mode = prim.mode ?? 4;
          if (mode < 4) continue; // points and lines carry no surface
          const p = readAccessor(gltf, buffers, prim.attributes.POSITION);
          const count = p.length / 3;
          let idx = prim.indices !== undefined ? Array.from(readAccessor(gltf, buffers, prim.indices)) : Array.from({ length: count }, (_, i) => i);
          if (mode === 5) idx = idx.slice(2).flatMap((_, i) => (i % 2 ? [idx[i + 1], idx[i], idx[i + 2]] : [idx[i], idx[i + 1], idx[i + 2]]));
          if (mode === 6) idx = idx.slice(2).flatMap((_, i) => [idx[0], idx[i + 1], idx[i + 2]]);
          const flip = det3(world) < 0;
          const positions = new Float64Array(p.length);
          for (let i = 0; i < count; i++) {
            const [x, y, z] = [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];
            for (let k = 0; k < 3; k++) positions[i * 3 + k] = world[k] * x + world[4 + k] * y + world[8 + k] * z + world[12 + k];
          }
          if (flip) for (let t = 0; t < idx.length; t += 3) [idx[t + 1], idx[t + 2]] = [idx[t + 2], idx[t + 1]];
          // Per-corner UVs, flipped to the OpenGL convention (v up), as in OBJ.
          let cornerUV = null;
          if (prim.attributes.TEXCOORD_0 !== undefined) {
            const uv = readAccessor(gltf, buffers, prim.attributes.TEXCOORD_0);
            cornerUV = new Float64Array(idx.length * 2);
            for (let c = 0; c < idx.length; c++) {
              cornerUV[c * 2] = uv[idx[c] * 2];
              cornerUV[c * 2 + 1] = 1 - uv[idx[c] * 2 + 1];
            }
          }
          parts.push({ label, positions, indices: idx, cornerUV });
        }
      }
    }
    for (const c of node.children ?? []) visit(c, world, here);
  };
  const scene = gltf.scenes?.[gltf.scene ?? 0];
  const roots = scene ? scene.nodes : gltf.nodes.map((_, i) => i);
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  for (const r of roots) visit(r, I, []);
  return parts;
}

function det3(m) {
  return m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]);
}

function loadObj(path, filter) {
  const v = [];
  const vt = [];
  const parts = [];
  const part = (label) => ({ label, indices: [], uv: [], uvOk: true });
  let current = part('');
  parts.push(current);
  const ref = (s, list, n) => {
    const i = parseInt(s, 10);
    return i < 0 ? list.length / n + i : i - 1;
  };
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    const t = line.trim().split(/\s+/);
    if (t[0] === 'v') v.push(+t[1], +t[2], +t[3]);
    else if (t[0] === 'vt') vt.push(+t[1], +t[2]);
    else if (t[0] === 'o' || t[0] === 'g') parts.push((current = part(t.slice(1).join(' '))));
    else if (t[0] === 'f') {
      const corners = t.slice(1).map((s) => {
        const [a, b] = s.split('/');
        return { p: ref(a, v, 3), t: b ? ref(b, vt, 2) : -1 };
      });
      for (let k = 1; k + 1 < corners.length; k++) {
        for (const c of [corners[0], corners[k], corners[k + 1]]) {
          current.indices.push(c.p);
          if (c.t < 0) current.uvOk = false;
          else current.uv.push(vt[c.t * 2], vt[c.t * 2 + 1]);
        }
      }
    }
  }
  const all = new Float64Array(v);
  return parts
    .filter((p) => p.indices.length && filter(p.label))
    .map((p) => ({ label: p.label, positions: all, indices: p.indices, cornerUV: p.uvOk ? new Float64Array(p.uv) : null }));
}

// ---------------------------------------------------------------- mesh

/**
 * One indexed mesh, welded on exactly equal float32 coordinates. When every
 * part has UVs, cornerUV holds each kept triangle's three corner UVs.
 */
function mergeAndWeld(parts) {
  const map = new Map();
  const pos = [];
  const tris = [];
  const withUV = parts.every((p) => p.cornerUV);
  const uvs = [];
  let dropped = 0;
  const f = new Float32Array(3);
  const u = new Uint32Array(f.buffer);
  for (const part of parts) {
    const local = new Map();
    const id = (i) => {
      let w = local.get(i);
      if (w !== undefined) return w;
      f[0] = part.positions[i * 3];
      f[1] = part.positions[i * 3 + 1];
      f[2] = part.positions[i * 3 + 2];
      const key = `${u[0]},${u[1]},${u[2]}`;
      w = map.get(key);
      if (w === undefined) {
        w = pos.length / 3;
        map.set(key, w);
        pos.push(f[0], f[1], f[2]);
      }
      local.set(i, w);
      return w;
    };
    for (let t = 0; t < part.indices.length; t += 3) {
      const a = id(part.indices[t]);
      const b = id(part.indices[t + 1]);
      const c = id(part.indices[t + 2]);
      if (a === b || b === c || a === c) dropped++;
      else {
        tris.push(a, b, c);
        if (withUV) for (let k = 0; k < 6; k++) uvs.push(part.cornerUV[t * 2 + k]);
      }
    }
  }
  return { positions: new Float64Array(pos), indices: new Uint32Array(tris), cornerUV: withUV ? new Float64Array(uvs) : null, dropped };
}

function rotateInPlace(positions, spec) {
  if (!spec) return;
  for (const step of spec.split(',')) {
    const [axis, deg] = step.split(':');
    const a = (Number(deg) * Math.PI) / 180;
    const c = Math.cos(a);
    const s = Math.sin(a);
    const [i, j] = { x: [1, 2], y: [2, 0], z: [0, 1] }[axis.trim().toLowerCase()];
    for (let v = 0; v < positions.length; v += 3) {
      const p = positions[v + i];
      const q = positions[v + j];
      positions[v + i] = p * c - q * s;
      positions[v + j] = p * s + q * c;
    }
  }
}

/** snorm16 positions, centred, longest extent 2 (half extent 1). */
function quantise(positions) {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], positions[i + k]);
      hi[k] = Math.max(hi[k], positions[i + k]);
    }
  }
  const centre = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
  const half = Math.max(...[0, 1, 2].map((k) => (hi[k] - lo[k]) / 2)) || 1;
  const n = positions.length / 3;
  const q = new Int16Array(n * 4);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) q[i * 4 + k] = Math.round(((positions[i * 3 + k] - centre[k]) / half) * 32767);
  }
  return { q, extent: [0, 1, 2].map((k) => (hi[k] - lo[k]) / half) };
}

/** Facts measured on the decoded (quantised) mesh. */
function measure(q, indices) {
  const n = q.length / 4;
  const P = (i, k) => q[i * 4 + k] / 32767;
  const edges = new Map();
  const faces = indices.length / 3;
  let duplicates = 0;
  let degenerate = 0;
  const seen = new Set();
  for (let f = 0; f < faces; f++) {
    const t = [indices[f * 3], indices[f * 3 + 1], indices[f * 3 + 2]];
    const key = [...t].sort((a, b) => a - b).join(',');
    if (seen.has(key)) duplicates++;
    seen.add(key);
    const e1 = [0, 1, 2].map((k) => P(t[1], k) - P(t[0], k));
    const e2 = [0, 1, 2].map((k) => P(t[2], k) - P(t[0], k));
    const cx = e1[1] * e2[2] - e1[2] * e2[1];
    const cy = e1[2] * e2[0] - e1[0] * e2[2];
    const cz = e1[0] * e2[1] - e1[1] * e2[0];
    if (cx === 0 && cy === 0 && cz === 0) degenerate++;
    for (let k = 0; k < 3; k++) {
      const a = t[k];
      const b = t[(k + 1) % 3];
      const key2 = a < b ? a * n + b : b * n + a;
      const e = edges.get(key2) ?? { uses: 0, fwd: 0 };
      e.uses++;
      if (a < b) e.fwd++;
      edges.set(key2, e);
    }
  }
  let boundary = 0;
  let nonManifold = 0;
  let misoriented = 0;
  const parent = new Int32Array(n).map((_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]];
    return x;
  };
  const bParent = new Map();
  const bFind = (x) => {
    while (bParent.get(x) !== x) {
      const p = bParent.get(bParent.get(x));
      bParent.set(x, p);
      x = p;
    }
    return x;
  };
  for (const [key, e] of edges) {
    const a = Math.floor(key / n);
    const b = key % n;
    if (e.uses === 1) {
      boundary++;
      for (const v of [a, b]) if (!bParent.has(v)) bParent.set(v, v);
      const ra = bFind(a);
      const rb = bFind(b);
      if (ra !== rb) bParent.set(ra, rb);
    } else if (e.uses > 2) nonManifold++;
    else if (e.fwd !== 1) misoriented++;
  }
  for (let f = 0; f < faces; f++) {
    const a = find(indices[f * 3]);
    for (let k = 1; k < 3; k++) {
      const b = find(indices[f * 3 + k]);
      if (a !== b) parent[b] = a;
    }
  }
  const used = new Set(indices);
  const roots = new Set();
  for (const v of used) roots.add(find(v));
  const loops = new Set();
  for (const v of bParent.keys()) loops.add(bFind(v));
  // Boundary loops lying exactly in one axis plane after decoding (all
  // vertices share a quantised coordinate): what exact planar hole filling
  // (repair_mesh) can close.
  const loopAxes = new Map();
  for (const v of bParent.keys()) {
    const r = bFind(v);
    const s = loopAxes.get(r) ?? [q[v * 4], q[v * 4 + 1], q[v * 4 + 2]];
    for (let k = 0; k < 3; k++) if (s[k] !== null && s[k] !== q[v * 4 + k]) s[k] = null;
    loopAxes.set(r, s);
  }
  let axisPlanarLoops = 0;
  for (const s of loopAxes.values()) if (s.some((x) => x !== null)) axisPlanarLoops++;
  // Coincident vertices after quantisation (distinct before it).
  const at = new Set();
  let coincident = 0;
  for (const v of used) {
    const key = `${q[v * 4]},${q[v * 4 + 1]},${q[v * 4 + 2]}`;
    if (at.has(key)) coincident++;
    at.add(key);
  }
  const closed = boundary === 0 && nonManifold === 0;
  const euler = used.size - edges.size + faces;
  return {
    triangles: faces,
    vertices: used.size,
    closed,
    components: roots.size,
    boundaryEdges: boundary,
    boundaryLoops: loops.size,
    axisPlanarLoops,
    nonManifoldEdges: nonManifold,
    misorientedEdges: misoriented,
    duplicateFaces: duplicates,
    degenerateFaces: degenerate,
    coincidentVertices: coincident,
    eulerCharacteristic: euler,
    ...(closed ? { genus: (2 * roots.size - euler) / 2 } : {}),
  };
}

// ---------------------------------------------------------------- main

const { pos, opt } = parseArgs(process.argv.slice(2));
const [input, feature] = pos;
if (!input || !feature) {
  console.error('usage: node scripts/convert-model.mjs <input> <feature> [--polyhaven id] [--reason text] [--include re] [--exclude re] [--rotate x:-90] [--dry]');
  process.exit(2);
}
const include = opt.include ? new RegExp(opt.include, 'i') : null;
const exclude = opt.exclude ? new RegExp(opt.exclude, 'i') : null;
const filter = (label) => (!include || include.test(label)) && (!exclude || !exclude.test(label));
const file = resolveInput(input);
const parts = /\.obj$/i.test(file) ? loadObj(file, filter) : loadGltf(file, filter);
if (!parts.length) throw new Error(`${input}: no triangle meshes (check --include/--exclude)`);
const welded = mergeAndWeld(parts);
rotateInPlace(welded.positions, opt.rotate);
if (opt.obj) {
  const lines = [`# ${basename(file)}: welded, ${welded.indices.length / 3} triangles`];
  for (let i = 0; i < welded.positions.length; i += 3) lines.push(`v ${welded.positions[i]} ${welded.positions[i + 1]} ${welded.positions[i + 2]}`);
  for (let t = 0; t < welded.indices.length; t += 3) lines.push(`f ${welded.indices[t] + 1} ${welded.indices[t + 1] + 1} ${welded.indices[t + 2] + 1}`);
  writeFileSync(opt.obj, lines.join('\n') + '\n');
  console.log(`wrote ${opt.obj}`);
  process.exit(0);
}
const maxTris = Number(opt['max-tris'] ?? 60000);
const triangles = welded.indices.length / 3;

await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
const indices = welded.indices.slice();
const [remap, unique] = MeshoptEncoder.reorderMesh(indices, true, true);
const posRe = new Float64Array(unique * 3);
for (let v = 0; v < remap.length; v++) {
  const to = remap[v];
  if (to === 0xffffffff) continue;
  posRe.set(welded.positions.subarray(v * 3, v * 3 + 3), to * 3);
}
const { q, extent } = quantise(posRe);
const facts = measure(q, indices);
const labels = [...new Set(parts.map((p) => p.label))];
console.log(JSON.stringify({ feature, input: basename(file), meshes: labels.length, droppedCollapsed: welded.dropped, extent: extent.map((e) => +e.toFixed(3)), ...facts }));
if (triangles > maxTris) {
  console.error(`refused: ${triangles} triangles > --max-tris ${maxTris}; choose a lower LOD or another model (no decimation)`);
  process.exit(1);
}
if (opt.dry) process.exit(0);

const vb = MeshoptEncoder.encodeVertexBuffer(new Uint8Array(q.buffer), unique, 8);
const ib = MeshoptEncoder.encodeIndexBuffer(new Uint8Array(indices.buffer), indices.length, 4);
const header = new Uint32Array([0x4c444d43 /* 'CMDL' */, 1, unique, indices.length, vb.byteLength, ib.byteLength]);
const asset = Buffer.concat([Buffer.from(header.buffer), Buffer.from(vb), Buffer.from(ib)]);
mkdirSync(OUT_DIR, { recursive: true });
const assetName = `${feature}.bin`;
writeFileSync(join(OUT_DIR, assetName), asset);
const texture = opt.texture ? await writeTexture() : null;

let meta = {};
if (opt.polyhaven) {
  const info = await (await fetch(`https://api.polyhaven.com/info/${opt.polyhaven}`, { headers: { 'User-Agent': 'crater-site-models/1.0' } })).json();
  meta = {
    source: 'Poly Haven',
    id: opt.polyhaven,
    name: info.name,
    authors: Object.keys(info.authors ?? {}),
    url: `https://polyhaven.com/a/${opt.polyhaven}`,
    license: 'CC0',
  };
}
for (const k of ['source', 'id', 'name', 'url', 'license']) if (opt[k]) meta[k] = opt[k];
if (opt.author) meta.authors = opt.author.split(';').map((s) => s.trim());

const doc = existsSync(MODELS_JSON) ? JSON.parse(readFileSync(MODELS_JSON, 'utf8')) : { format: '', models: [] };
doc.format =
  'One live preview model per feature. file: public/models/<file>, a CMDL asset (header u32[6]: magic, version 1, vertexCount, indexCount, vertex bytes, index bytes; then meshopt-coded snorm16 xyz_ positions, stride 8, and meshopt-coded u32 triangle indices). Model space: centred, longest extent 2. Facts are measured on the decoded mesh. Optional texture: texture.image (WebP) plus texture.uvs, a CMUV UV-split mesh (header u32[6]: magic, version 1, vertexCount, indexCount, vertex bytes, index bytes; f32[4]: uMin, vMin, uSize, vSize; then meshopt-coded vertices, stride 8: u32 CMDL vertex, unorm16 u, unorm16 v; and meshopt-coded u32 indices: the CMDL triangles in the same order, corners possibly rotated). UVs use the OpenGL convention (v up). Written by scripts/convert-model.mjs.';
const previous = doc.models.find((m) => m.feature === feature) ?? {};
// Re-converting without new metadata keeps the entry's credits and reason;
// a new model (new metadata) keeps only `pending` (wiring still to do).
const keep = Object.keys(meta).length ? ['pending'] : ['source', 'id', 'name', 'authors', 'url', 'license', 'reason', 'shading', 'pending'];
const entry = {
  feature,
  file: assetName,
  ...Object.fromEntries(Object.entries(previous).filter(([k]) => keep.includes(k))),
  ...meta,
  ...(opt.reason ? { reason: opt.reason } : {}),
  ...(opt.shading ? { shading: opt.shading } : {}),
  ...(opt.rotate ? { rotate: opt.rotate } : {}),
  ...(opt.derived ? { derived: opt.derived } : {}),
  ...(opt['source-triangles'] ? { sourceTriangles: Number(opt['source-triangles']) } : {}),
  ...(opt.include ? { include: opt.include } : {}),
  ...(opt.exclude ? { exclude: opt.exclude } : {}),
  ...facts,
  bytes: asset.byteLength,
  gzipBytes: gzipSync(asset, { level: 9 }).byteLength,
  ...(texture ? { texture } : {}),
};
doc.models = [...doc.models.filter((m) => m.feature !== feature), entry].sort((a, b) => a.feature.localeCompare(b.feature));
writeFileSync(MODELS_JSON, JSON.stringify(doc, null, 2) + '\n');
console.log(`wrote public/models/${assetName}: ${asset.byteLength} bytes (${entry.gzipBytes} gzipped)`);
if (texture) {
  const t = texture;
  console.log(`wrote public/models/${t.image}: ${t.imageBytes} bytes (${t.width}x${t.height}, WebP q${t.quality}); ${t.uvs}: ${t.uvBytes} bytes, ${t.uvVertices} UV vertices`);
}

// ---------------------------------------------------------------- texture

/** Writes <feature>.uv.bin and the image; returns the models.json `texture` field. */
async function writeTexture() {
  const cornerUV = welded.cornerUV;
  if (!cornerUV) throw new Error(`${input}: --texture needs UVs (TEXCOORD_0 or vt) on every mesh`);
  // reorderMesh permuted the triangles: find each one's source triangle by
  // its vertex set (duplicates are taken in order).
  const tris = indices.length / 3;
  const src = welded.indices;
  const setKey = (a, b, c) => [a, b, c].sort((x, y) => x - y).join(',');
  const bySet = new Map();
  for (let s = 0; s < tris; s++) {
    const k = setKey(remap[src[s * 3]], remap[src[s * 3 + 1]], remap[src[s * 3 + 2]]);
    const list = bySet.get(k);
    if (list) list.push(s);
    else bySet.set(k, [s]);
  }
  const lo = [Infinity, Infinity];
  const hi = [-Infinity, -Infinity];
  for (let i = 0; i < cornerUV.length; i += 2) {
    for (let k = 0; k < 2; k++) {
      lo[k] = Math.min(lo[k], cornerUV[i + k]);
      hi[k] = Math.max(hi[k], cornerUV[i + k]);
    }
  }
  const size = [0, 1].map((k) => hi[k] - lo[k] || 1);
  // One UV vertex per distinct (CMDL vertex, quantised UV), in first-use
  // order (codes smaller than a CMDL-ordered layout with appended seams).
  const split = new Map();
  const verts = [];
  const uvIndices = new Uint32Array(indices.length);
  for (let t = 0; t < tris; t++) {
    const s = bySet.get(setKey(indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2])).shift();
    for (let c = 0; c < 3; c++) {
      const v = indices[t * 3 + c];
      const j = [0, 1, 2].find((j) => remap[src[s * 3 + j]] === v);
      const qu = Math.round(((cornerUV[(s * 3 + j) * 2] - lo[0]) / size[0]) * 65535);
      const qv = Math.round(((cornerUV[(s * 3 + j) * 2 + 1] - lo[1]) / size[1]) * 65535);
      const k = `${v},${qu},${qv}`;
      let id = split.get(k);
      if (id === undefined) {
        id = verts.length / 3;
        split.set(k, id);
        verts.push(v, qu, qv);
      }
      uvIndices[t * 3 + c] = id;
    }
  }
  const n = verts.length / 3;
  const vbuf = new ArrayBuffer(n * 8);
  const w = new Uint32Array(vbuf);
  const h = new Uint16Array(vbuf);
  for (let i = 0; i < n; i++) {
    w[i * 2] = verts[i * 3];
    h[i * 4 + 2] = verts[i * 3 + 1];
    h[i * 4 + 3] = verts[i * 3 + 2];
  }
  const uvb = MeshoptEncoder.encodeVertexBuffer(new Uint8Array(vbuf), n, 8);
  const uib = MeshoptEncoder.encodeIndexBuffer(new Uint8Array(uvIndices.buffer), uvIndices.length, 4);
  const head = Buffer.alloc(UV_HEADER);
  [0x56554d43 /* 'CMUV' */, 1, n, uvIndices.length, uvb.byteLength, uib.byteLength].forEach((x, i) => head.writeUInt32LE(x, i * 4));
  [lo[0], lo[1], size[0], size[1]].forEach((x, i) => head.writeFloatLE(x, 24 + i * 4));
  const uvAsset = Buffer.concat([head, Buffer.from(uvb), Buffer.from(uib)]);
  checkSameTriangles(asset, uvAsset);
  const uvName = `${feature}.uv.bin`;
  writeFileSync(join(OUT_DIR, uvName), uvAsset);

  const from = resolve(opt.texture);
  const budget = Number(opt['texture-kb'] ?? 150) * 1024;
  let ext = extname(from).toLowerCase();
  const passThrough = ext === '.webp' || ext === '.avif';
  let sharp = null;
  try {
    sharp = (await import('sharp')).default;
  } catch {
    if (!passThrough) throw new Error('--texture: re-encoding needs sharp (npm i --no-save sharp), or pass a .webp or .avif');
  }
  let image = readFileSync(from);
  let quality = null;
  if (!passThrough) {
    // The best WebP quality that fits the budget.
    ext = '.webp';
    for (quality = 85; ; quality -= 5) {
      image = await sharp(from).webp({ quality, effort: 6 }).toBuffer();
      if (image.byteLength <= budget || quality <= 40) break;
    }
  }
  const dims = sharp ? await sharp(image).metadata() : {};
  const imageName = `${feature}${ext}`;
  writeFileSync(join(OUT_DIR, imageName), image);
  return {
    image: imageName,
    uvs: uvName,
    ...(dims.width ? { width: dims.width, height: dims.height } : {}),
    ...(quality !== null ? { quality } : {}),
    sourceImage: basename(from),
    uvVertices: n,
    imageBytes: image.byteLength,
    uvBytes: uvAsset.byteLength,
    uvGzipBytes: gzipSync(uvAsset, { level: 9 }).byteLength,
  };
}

/** Decodes both assets and checks the UV mesh draws exactly the CMDL triangles, winding included. */
function checkSameTriangles(cmdl, cmuv) {
  const u = (o) => cmdl.readUInt32LE(o);
  const ci = new Uint32Array(u(12));
  MeshoptDecoder.decodeIndexBuffer(new Uint8Array(ci.buffer), u(12), 4, cmdl.subarray(24 + u(16), 24 + u(16) + u(20)));
  const w = (o) => cmuv.readUInt32LE(o);
  const [n, count, vbBytes, ibBytes] = [8, 12, 16, 20].map(w);
  const vb = new Uint32Array(n * 2);
  MeshoptDecoder.decodeVertexBuffer(new Uint8Array(vb.buffer), n, 8, cmuv.subarray(UV_HEADER, UV_HEADER + vbBytes));
  const ui = new Uint32Array(count);
  MeshoptDecoder.decodeIndexBuffer(new Uint8Array(ui.buffer), count, 4, cmuv.subarray(UV_HEADER + vbBytes, UV_HEADER + vbBytes + ibBytes));
  if (ui.length !== ci.length) throw new Error('UV mesh: triangle count differs from the CMDL mesh');
  for (let t = 0; t < ci.length; t += 3) {
    const a = [0, 1, 2].map((k) => vb[ui[t + k] * 2]);
    if (a.some((v) => v >= u(8))) throw new Error(`UV mesh: triangle ${t / 3} names a vertex outside the CMDL mesh`);
    const r = a.indexOf(ci[t]);
    if (r < 0 || a[(r + 1) % 3] !== ci[t + 1] || a[(r + 2) % 3] !== ci[t + 2]) throw new Error(`UV mesh: triangle ${t / 3} differs from the CMDL mesh`);
  }
}
