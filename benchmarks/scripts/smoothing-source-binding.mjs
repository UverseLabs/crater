// Frozen source/output commitments for the smoothing report bridge. No timings.
import { createHash } from 'node:crypto';

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const bitsBuffer = Buffer.alloc(4);
const f32Bits = value => { bitsBuffer.writeFloatLE(value); return bitsBuffer.readUInt32LE(); };
const compare = (a, b) => {
  for (let i = 0; i < a.length; ++i) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1;
  return 0;
};
const rotate = record => {
  const rotations = [record, [...record.slice(3), ...record.slice(0, 3)], [...record.slice(6), ...record.slice(0, 6)]];
  return rotations.sort(compare)[0];
};
function quantize(value) {
  const scaled = value / 1e-6;
  if (!Number.isFinite(scaled)) throw new Error('nonfinite smoothing coordinate');
  const magnitude = Math.abs(scaled), floor = Math.floor(magnitude);
  const rounded = floor + (magnitude - floor >= 0.5 ? 1 : 0);
  // Deliberately reject the range where Number cannot faithfully represent i64.
  if (!Number.isSafeInteger(rounded)) throw new Error('unsafe smoothing quantization');
  return scaled < 0 ? -rounded : rounded;
}
// Unsigned 32-bit limbs implement FNV-1a modulo 2^64 without per-byte BigInts.
class Fnv {
  low = 0x84222325;
  high = 0xcbf29ce4;
  byte(byte) {
    const low = (this.low ^ byte) >>> 0;
    const product = low * 435;
    this.high = (this.high * 435 + low * 256 + Math.floor(product / 0x100000000)) >>> 0;
    this.low = product >>> 0;
  }
  integer(value) {
    const low = value >>> 0, high = Math.floor(value / 0x100000000) >>> 0;
    for (const word of [low, high]) for (let shift = 0; shift < 32; shift += 8) this.byte((word >>> shift) & 255);
  }
  finish() { return this.high.toString(16).padStart(8, '0') + this.low.toString(16).padStart(8, '0'); }
}

export function orderedPositionsHash(positions) {
  const hash = new Fnv();
  for (const point of positions) {
    if (!Array.isArray(point) || point.length !== 3) throw new Error('expected xyz position');
    for (const value of point) {
      if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error('nonfinite smoothing coordinate');
      hash.integer(quantize(Math.fround(value)));
    }
  }
  return hash.finish();
}

export function auditSmoothingSource(objBytes) {
  const text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(objBytes);
  if (text.includes('\uFEFF')) throw new Error('unsupported OBJ byte-order mark');
  const vertices = [], faces = [];
  for (const line of text.split(/\r?\n/)) {
    const content = line.split('#')[0].trim();
    if (!content) continue;
    const words = content.split(/\s+/);
    if (words.length !== 4) throw new Error('expected strict triangular OBJ record');
    if (words[0] === 'v') {
      if (vertices.length >= 4_000_000) throw new Error('vertex limit exceeded');
      vertices.push(words.slice(1).map(word => {
        if (!decimal.test(word)) throw new Error('invalid decimal coordinate');
        const value = Math.fround(Number(word));
        if (!Number.isFinite(value)) throw new Error('nonfinite source coordinate');
        return value;
      }));
    } else if (words[0] === 'f') {
      if (faces.length >= 16_000_000) throw new Error('face limit exceeded');
      faces.push(words.slice(1).map(word => {
        if (!/^\d+$/.test(word)) throw new Error('expected positive plain vertex index');
        const index = Number(word);
        if (!Number.isSafeInteger(index) || index < 1 || index > 0xffffffff) throw new Error('invalid vertex index');
        return index - 1;
      }));
    } else throw new Error('unsupported OBJ record');
  }
  if (!vertices.length || !faces.length) throw new Error('empty smoothing source');
  for (const face of faces) for (const index of face) if (index >= vertices.length) throw new Error('source index out of range');

  const counts = Buffer.alloc(16);
  counts.writeBigUInt64LE(BigInt(vertices.length)); counts.writeBigUInt64LE(BigInt(faces.length), 8);
  const exact = createHash('sha256').update(counts), triple = Buffer.alloc(12);
  for (const point of vertices) {
    point.forEach((value, axis) => triple.writeFloatLE(value, axis * 4)); exact.update(triple);
  }
  for (const face of faces) {
    face.forEach((index, axis) => triple.writeUInt32LE(index, axis * 4)); exact.update(triple);
  }
  const input_exact_hash = exact.digest('hex');
  const exactFaces = faces.map(face => rotate(face.flatMap(index => vertices[index].map(f32Bits)))).sort(compare);
  const canonical = createHash('sha256').update(counts.subarray(8)), record = Buffer.alloc(36);
  for (const face of exactFaces) {
    face.forEach((bits, index) => record.writeUInt32LE(bits, index * 4)); canonical.update(record);
  }
  const input_canonical_exact_hash = canonical.digest('hex');
  const quantizedFaces = faces.map(face => rotate(face.flatMap(index => vertices[index].map(quantize)))).sort(compare);
  const hash = new Fnv(); hash.integer(faces.length);
  for (const face of quantizedFaces) for (const value of face) hash.integer(value);
  const minimum = [...vertices[0]], maximum = [...vertices[0]];
  for (const point of vertices) for (let axis = 0; axis < 3; ++axis) {
    minimum[axis] = Math.min(minimum[axis], point[axis]); maximum[axis] = Math.max(maximum[axis], point[axis]);
  }
  const delta = maximum.map((value, axis) => value - minimum[axis]);
  const input_scale = Math.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
  const scaleBytes = Buffer.alloc(8); scaleBytes.writeDoubleBE(input_scale);
  return { vertices, faces, input_hash: hash.finish(), input_scale, input_exact_hash, input_canonical_exact_hash,
    input_validation: {
      exact_hash_algorithm: 'sha256-indexed-f32le-u32le-v1', exact_hash: input_exact_hash,
      canonical_exact_hash_algorithm: 'sha256-oriented-face-soup-exact-f32-v1', canonical_exact_hash: input_canonical_exact_hash,
      scale_algorithm: 'aabb-diagonal-f64-v1', scale: input_scale, scale_bits: scaleBytes.toString('hex'),
    } };
}
