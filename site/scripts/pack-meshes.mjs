// Packs the raw CRM1 bakes from crates/crater/examples/crater_site_assets.rs
// into compact `.cmesh` files: quantized attributes, meshopt vertex/index
// codecs, a small JSON header. Usage: node scripts/pack-meshes.mjs IN OUT
import { readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { gzipSync } from 'node:zlib';
import { MeshoptEncoder } from 'meshoptimizer';

const [inDir = '.assets-raw', outDir = 'public/meshes'] = process.argv.slice(2);
await MeshoptEncoder.ready;
mkdirSync(outDir, { recursive: true });

function readCrm(path) {
  const buf = readFileSync(path);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (buf.toString('ascii', 0, 4) !== 'CRM1') throw new Error(`${path}: bad magic`);
  const vertexCount = dv.getUint32(4, true);
  const indexCount = dv.getUint32(8, true);
  const attributeCount = dv.getUint32(12, true);
  const segmentCount = dv.getUint32(16, true);
  let o = 20;
  const attributes = {};
  for (let a = 0; a < attributeCount; a++) {
    const name = buf.toString('ascii', o, o + 16).replace(/\0+$/, '');
    const components = dv.getUint32(o + 16, true);
    o += 20;
    const n = vertexCount * components;
    const data = new Float32Array(n);
    for (let i = 0; i < n; i++) data[i] = dv.getFloat32(o + i * 4, true);
    o += n * 4;
    attributes[name] = { components, data };
  }
  const indices = new Uint32Array(indexCount);
  for (let i = 0; i < indexCount; i++) indices[i] = dv.getUint32(o + i * 4, true);
  o += indexCount * 4;
  const segments = new Float32Array(segmentCount * 6);
  for (let i = 0; i < segments.length; i++) segments[i] = dv.getFloat32(o + i * 4, true);
  return { vertexCount, attributes, indices, segments };
}

function boundsOf(points, components = 3) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < points.length; i += components) {
    for (let k = 0; k < 3; k++) {
      min[k] = Math.min(min[k], points[i + k]);
      max[k] = Math.max(max[k], points[i + k]);
    }
  }
  return { min, max };
}

// snorm16 in a 4-component stride (meshopt needs strides that are multiples of 4).
function quantizePositions(data, count, bounds) {
  const out = new Int16Array(count * 4);
  const center = [0, 1, 2].map((k) => (bounds.min[k] + bounds.max[k]) / 2);
  const half = Math.max(...[0, 1, 2].map((k) => (bounds.max[k] - bounds.min[k]) / 2)) || 1;
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < 3; k++) {
      const v = (data[i * 3 + k] - center[k]) / half;
      out[i * 4 + k] = Math.round(Math.max(-1, Math.min(1, v)) * 32767);
    }
  }
  return { bytes: new Uint8Array(out.buffer), center, half };
}

function quantizeNormals(data, count) {
  const out = new Int8Array(count * 4);
  for (let i = 0; i < count; i++) {
    let [x, y, z] = [data[i * 3], data[i * 3 + 1], data[i * 3 + 2]];
    const l = Math.hypot(x, y, z) || 1;
    out[i * 4] = Math.round((x / l) * 127);
    out[i * 4 + 1] = Math.round((y / l) * 127);
    out[i * 4 + 2] = Math.round((z / l) * 127);
  }
  return new Uint8Array(out.buffer);
}

function quantizeScalarU8(data, count, scale = 1) {
  const out = new Uint8Array(count * 4);
  for (let i = 0; i < count; i++) out[i * 4] = Math.round(Math.max(0, Math.min(1, data[i] * scale)) * 255);
  return out;
}

function quantizeScalarU16(data, count, lo, hi) {
  const out = new Uint16Array(count * 2);
  const span = hi - lo || 1;
  for (let i = 0; i < count; i++) out[i * 2] = Math.round(Math.max(0, Math.min(1, (data[i] - lo) / span)) * 65535);
  return new Uint8Array(out.buffer);
}

// Packs line segments as deduplicated points plus index pairs.
function packLines(segments) {
  const key = (x, y, z) => `${x.toFixed(6)},${y.toFixed(6)},${z.toFixed(6)}`;
  const map = new Map();
  const points = [];
  const pairs = new Uint32Array(segments.length / 3);
  for (let s = 0; s < segments.length / 6; s++) {
    for (let e = 0; e < 2; e++) {
      const o = s * 6 + e * 3;
      const k = key(segments[o], segments[o + 1], segments[o + 2]);
      let id = map.get(k);
      if (id === undefined) {
        id = points.length / 3;
        map.set(k, id);
        points.push(segments[o], segments[o + 1], segments[o + 2]);
      }
      pairs[s * 2 + e] = id;
    }
  }
  return { points: new Float32Array(points), pairs };
}

function pack(name, crm, facts) {
  const chunks = [];
  let offset = 0;
  const push = (bytes) => {
    const entry = { offset, byteLength: bytes.byteLength };
    chunks.push(bytes);
    offset += bytes.byteLength;
    const pad = (4 - (offset % 4)) % 4;
    if (pad) {
      chunks.push(new Uint8Array(pad));
      offset += pad;
    }
    return entry;
  };
  const header = { name, facts, attributes: [], vertexCount: 0, indexCount: 0 };

  // The distance plate ships only its grid of signed distances, as a texture.
  if (name === 'distance') {
    const field = crm.attributes.field.data;
    const n = Math.round(Math.sqrt(field.length));
    let lo = Infinity, hi = -Infinity;
    for (const v of field) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const q = quantizeScalarU16(field, field.length, lo, hi);
    const encoded = MeshoptEncoder.encodeVertexBuffer(q, field.length, 4);
    // The bake samples cell centres of [-1.45, 1.45]^2 in the z = 0 plane.
    header.grid = { size: n, lo, hi, extent: 1.45, ...push(encoded) };
    return { header, chunks };
  }

  // Vertex cache + fetch optimisation; remap every attribute.
  let count = crm.vertexCount;
  let indices = crm.indices;
  const attributes = crm.attributes;
  if (indices.length) {
    indices = new Uint32Array(indices);
    const [remap, unique] = MeshoptEncoder.reorderMesh(indices, true, true);
    for (const attr of Object.values(attributes)) {
      const c = attr.components;
      const next = new Float32Array(unique * c);
      for (let i = 0; i < count; i++) {
        const r = remap[i];
        if (r === 0xffffffff) continue;
        for (let k = 0; k < c; k++) next[r * c + k] = attr.data[i * c + k];
      }
      attr.data = next;
    }
    count = unique;
  }
  header.vertexCount = count;
  const bounds = boundsOf(attributes.position.data);
  const qp = quantizePositions(attributes.position.data, count, bounds);
  header.position = { center: qp.center, half: qp.half };
  const addAttr = (attrName, type, components, bytes, extra = {}) => {
    const stride = bytes.byteLength / count;
    const encoded = MeshoptEncoder.encodeVertexBuffer(bytes, count, stride);
    header.attributes.push({ name: attrName, type, components, stride, ...extra, ...push(encoded) });
  };
  addAttr('position', 'snorm16', 3, qp.bytes);
  if (attributes.normal) addAttr('normal', 'snorm8', 3, quantizeNormals(attributes.normal.data, count));
  if (attributes.ao) addAttr('ao', 'unorm8', 1, quantizeScalarU8(attributes.ao.data, count));
  if (attributes.field) addAttr('field', 'unorm16', 1, quantizeScalarU16(attributes.field.data, count, 0, 1));
  if (attributes.flipped) addAttr('flipped', 'unorm8', 1, quantizeScalarU8(attributes.flipped.data, count));
  if (attributes.region) {
    // Region ids become one of eight grey steps; neighbours rarely collide.
    const data = attributes.region.data;
    const steps = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const r = data[i];
      steps[i] = r > 1e8 ? 0 : (((r * 5) % 8) + 0.5) / 8;
    }
    addAttr('region', 'unorm8', 1, quantizeScalarU8(steps, count));
  }
  if (attributes.centroid) {
    const qc = quantizePositions(attributes.centroid.data, count, bounds);
    addAttr('centroid', 'snorm16', 3, qc.bytes);
  }
  if (indices.length) {
    const bytes = new Uint8Array(indices.buffer, indices.byteOffset, indices.byteLength);
    const encoded = MeshoptEncoder.encodeIndexBuffer(bytes, indices.length, 4);
    header.indexCount = indices.length;
    header.indices = push(encoded);
  }
  if (crm.segments.length) {
    const { points, pairs } = packLines(crm.segments);
    const pointCount = points.length / 3;
    const ql = quantizePositions(points, pointCount, bounds);
    const encodedPoints = MeshoptEncoder.encodeVertexBuffer(ql.bytes, pointCount, 8);
    const pairBytes = new Uint8Array(pairs.buffer);
    const encodedPairs = MeshoptEncoder.encodeIndexSequence(pairBytes, pairs.length, 4);
    header.lines = {
      pointCount,
      indexCount: pairs.length,
      points: push(encodedPoints),
      pairs: push(encodedPairs),
    };
  }
  return { header, chunks };
}

let total = 0;
const renders = {};
for (const file of readdirSync(inDir).filter((f) => f.endsWith('.crm')).sort()) {
  const name = basename(file, '.crm');
  const crm = readCrm(join(inDir, file));
  const factsPath = join(inDir, `${name}.json`);
  const facts = existsSync(factsPath) ? JSON.parse(readFileSync(factsPath, 'utf8')) : {};
  const { header, chunks } = pack(name, crm, facts);
  // Facts quoted in captions, as numbers where they are numbers.
  renders[name] = Object.fromEntries(
    Object.entries({ ...facts, triangles: header.indexCount / 3 }).map(([k, v]) => [k, /^-?\d+(\.\d+)?$/.test(String(v)) ? Number(v) : v]),
  );
  const json = new TextEncoder().encode(JSON.stringify(header));
  const pad = (4 - ((8 + json.byteLength) % 4)) % 4;
  const prefix = new Uint8Array(8);
  prefix.set([0x43, 0x4d, 0x48, 0x31]); // "CMH1"
  new DataView(prefix.buffer).setUint32(4, json.byteLength + pad, true);
  const parts = [prefix, json, new Uint8Array(pad).fill(0x20), ...chunks];
  const size = parts.reduce((s, p) => s + p.byteLength, 0);
  const out = new Uint8Array(size);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.byteLength; }
  writeFileSync(join(outDir, `${name}.cmesh`), out);
  const gz = gzipSync(out, { level: 9 }).byteLength;
  total += gz;
  console.log(`${name.padEnd(14)} ${(size / 1024).toFixed(0).padStart(6)} KB  (gzip ${(gz / 1024).toFixed(0)} KB)`);
}
console.log(`total gzip ${(total / 1024).toFixed(0)} KB`);
// Caption facts for the pages (see scripts/lib/html-data.mjs: {{ int:renders.hero.craters }}).
const rendersPath = new URL('../src/data/renders.json', import.meta.url);
writeFileSync(rendersPath, JSON.stringify(renders, null, 2) + '\n');
console.log('wrote src/data/renders.json');
