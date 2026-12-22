import { createHash } from 'node:crypto';
import { auditSmoothingSource } from './smoothing-source-binding.mjs';

const EPSILON_F32 = 2 ** -23;
const positiveFinite = value => Number.isFinite(value) && value > 0;
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const f32Scratch = Buffer.allocUnsafe(4);
const f32Bits = value => {
  f32Scratch.writeFloatLE(value);
  return f32Scratch.readUInt32LE();
};

class Fnv64 {
  low = 0x84222325;
  high = 0xcbf29ce4;
  byte(value) {
    const low = (this.low ^ value) >>> 0;
    const product = low * 435;
    this.high = (this.high * 435 + low * 256 + Math.floor(product / 0x100000000)) >>> 0;
    this.low = product >>> 0;
  }
  u32(value) {
    for (let shift = 0; shift < 32; shift += 8) this.byte((value >>> shift) & 255);
  }
  i64(value) {
    const low = value >>> 0;
    const high = Math.floor(value / 0x100000000) >>> 0;
    this.u32(low); this.u32(high);
  }
  finish() { return this.high.toString(16).padStart(8, '0') + this.low.toString(16).padStart(8, '0'); }
}

function quantize(value) {
  const scaled = value / 1e-6;
  if (!Number.isFinite(scaled)) throw new Error('nonfinite refit output');
  const magnitude = Math.abs(scaled);
  const floor = Math.floor(magnitude);
  const rounded = floor + (magnitude - floor >= 0.5 ? 1 : 0);
  if (!Number.isSafeInteger(rounded)) throw new Error('unsafe refit quantization');
  return scaled < 0 ? -rounded : rounded;
}

function word(bytes, offset, label) {
  if (offset + 4 > bytes.length) throw new Error(`truncated ${label}`);
  return bytes.readUInt32LE(offset);
}

function number(bytes, offset, label) {
  const value = bytes.readFloatLE(offset);
  if (!Number.isFinite(value)) throw new Error(`nonfinite ${label}`);
  return value;
}

function expectedUpdatePosition(source, frame, vertex, axis, diagonal) {
  const phase = (Math.imul((frame + 1) >>> 0, 4051)
    + Math.imul(vertex >>> 0, 0x9e37)
    + Math.imul(axis, 0x61c9)) & 0xffff;
  return Math.fround(source + (phase - 32768) / 32768 * diagonal * 0.001);
}

export function auditRefitPayload(workloadBytes, contract = undefined) {
  if (!Buffer.isBuffer(workloadBytes) || workloadBytes.length < 24
    || workloadBytes.subarray(0, 8).toString('ascii') !== 'BCREFIT1') {
    throw new Error('invalid BCREFIT1 workload');
  }
  const vertices = word(workloadBytes, 8, 'vertex count');
  const triangles = word(workloadBytes, 12, 'triangle count');
  const rays = word(workloadBytes, 16, 'ray count');
  const frames = word(workloadBytes, 20, 'frame count');
  if (!vertices || !triangles || !rays || frames < 3) throw new Error('invalid BCREFIT1 dimensions');
  let offset = 24;
  const current = new Float32Array(vertices * 3);
  const base = new Float32Array(vertices * 3);
  const counts = Buffer.alloc(16);
  counts.writeBigUInt64LE(BigInt(vertices));
  counts.writeBigUInt64LE(BigInt(triangles), 8);
  const inputExact = createHash('sha256').update(counts);
  const positionStart = offset;
  for (let vertex = 0; vertex < vertices; ++vertex) for (let axis = 0; axis < 3; ++axis) {
    const actual = number(workloadBytes, offset, 'source position');
    current[vertex * 3 + axis] = actual;
    base[vertex * 3 + axis] = actual;
    offset += 4;
  }
  inputExact.update(workloadBytes.subarray(positionStart, offset));
  const incident = new Uint8Array(vertices);
  const triangleStart = offset;
  for (let triangle = 0; triangle < triangles; ++triangle) for (let corner = 0; corner < 3; ++corner) {
    const actual = word(workloadBytes, offset, 'source triangle');
    if (actual >= vertices) throw new Error('BCREFIT1 source triangle index out of range');
    incident[actual] = 1;
    offset += 4;
  }
  inputExact.update(workloadBytes.subarray(triangleStart, offset));
  const minimum = [Infinity, Infinity, Infinity], maximum = [-Infinity, -Infinity, -Infinity];
  for (let vertex = 0; vertex < vertices; ++vertex) for (let axis = 0; axis < 3; ++axis) {
    const value = base[vertex * 3 + axis];
    minimum[axis] = Math.min(minimum[axis], value);
    maximum[axis] = Math.max(maximum[axis], value);
  }
  const delta = maximum.map((value, axis) => value - minimum[axis]);
  const inputScale = Math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2);
  if (!positiveFinite(inputScale)) throw new Error('invalid BCREFIT1 source bounds');
  const scaleBytes = Buffer.alloc(8); scaleBytes.writeDoubleBE(inputScale);
  let maximumBits;
  const rayStart = offset;
  for (let ray = 0; ray < rays; ++ray) {
    for (let axis = 0; axis < 3; ++axis) { number(workloadBytes, offset, 'ray origin'); offset += 4; }
    let length2 = 0;
    for (let axis = 0; axis < 3; ++axis) {
      const direction = number(workloadBytes, offset, 'ray direction'); offset += 4;
      length2 += direction * direction;
    }
    const maximum = number(workloadBytes, offset, 'ray maximum');
    const bits = workloadBytes.readUInt32LE(offset); offset += 4;
    if (Math.abs(length2 - 1) > 8 * EPSILON_F32 || !positiveFinite(maximum)
      || (maximumBits !== undefined && bits !== maximumBits)) {
      throw new Error('invalid BCREFIT1 ray contract');
    }
    maximumBits ??= bits;
  }
  const rayPayload = workloadBytes.subarray(rayStart, offset);
  const rayCount = Buffer.alloc(4); rayCount.writeUInt32LE(rays);
  const rayQueryHash = createHash('sha256')
    .update(Buffer.from('bc-ray-grid-v1\0', 'ascii')).update(rayCount).update(rayPayload).digest('hex');
  const marks = new Uint32Array(vertices);
  let selected;
  if (contract !== undefined) {
    if (contract.deformation_recipe !== 'absolute-vertex-dependent-mod65536-phase4051-diagonal-0.001-v1') {
      throw new Error('unsupported BCREFIT1 deformation recipe');
    }
    if (!Number.isSafeInteger(contract.dirty_basis_points)
      || contract.dirty_basis_points < 1 || contract.dirty_basis_points > 10000) {
      throw new Error('invalid BCREFIT1 dirty basis points');
    }
    const eligible = [];
    for (let vertex = 0; vertex < vertices; ++vertex) if (incident[vertex]) eligible.push(vertex);
    const count = Math.max(1, Math.ceil(eligible.length * contract.dirty_basis_points / 10000));
    selected = Array.from({ length: count }, (_, index) => eligible[Math.floor(index * eligible.length / count)]);
  }
  for (let frame = 0; frame < frames; ++frame) {
    const updates = word(workloadBytes, offset, 'update count'); offset += 4;
    if (!updates || updates > vertices) throw new Error('invalid BCREFIT1 update count');
    if (selected !== undefined && updates !== selected.length) throw new Error('BCREFIT1 dirty density differs from contract');
    for (let update = 0; update < updates; ++update) {
      const vertex = word(workloadBytes, offset, 'updated vertex'); offset += 4;
      if (vertex >= vertices || marks[vertex] === frame + 1) throw new Error('duplicate or out-of-range BCREFIT1 update');
      if (selected !== undefined && vertex !== selected[update]) throw new Error('BCREFIT1 dirty vertex schedule differs from contract');
      marks[vertex] = frame + 1;
      let changed = false;
      for (let axis = 0; axis < 3; ++axis) {
        const value = number(workloadBytes, offset, 'updated position'); offset += 4;
        if (selected !== undefined
          && f32Bits(value) !== f32Bits(expectedUpdatePosition(base[vertex * 3 + axis], frame, vertex, axis, inputScale))) {
          throw new Error('BCREFIT1 deformation value differs from contract');
        }
        changed ||= value !== current[vertex * 3 + axis];
        current[vertex * 3 + axis] = value;
      }
      if (!changed) throw new Error('BCREFIT1 contains a no-op update');
    }
  }
  if (offset !== workloadBytes.length) throw new Error('BCREFIT1 has trailing bytes');
  const outputCount = frames * rays;
  if (!Number.isSafeInteger(outputCount)) throw new Error('BCREFIT1 output count is unsafe');
  return { vertices_count: vertices, triangles_count: triangles, rays, frames,
    output_count: outputCount, workload_sha256: sha256(workloadBytes),
    input_exact_hash: inputExact.digest('hex'), input_scale: inputScale,
    input_scale_bits: scaleBytes.toString('hex'), ray_query_hash: rayQueryHash,
    ray_payload_sha256: sha256(rayPayload), dirty_vertices_per_frame: selected?.length };
}

export function auditRefitWorkload(workloadBytes, sourceBytes, contract = undefined) {
  const source = auditSmoothingSource(sourceBytes);
  const payload = auditRefitPayload(workloadBytes, contract);
  if (payload.vertices_count !== source.vertices.length || payload.triangles_count !== source.faces.length
    || payload.input_exact_hash !== source.input_exact_hash) {
    throw new Error('BCREFIT1 source geometry differs from OBJ');
  }
  return { ...source, ...payload };
}

export function auditRefitHits(hitBytes, expected) {
  if (!Buffer.isBuffer(hitBytes) || hitBytes.length < 16
    || hitBytes.subarray(0, 8).toString('ascii') !== 'BCRHIT01') {
    throw new Error('invalid BCRHIT01 output');
  }
  const frames = word(hitBytes, 8, 'hit frame count');
  const rays = word(hitBytes, 12, 'hit ray count');
  if (frames !== expected.frames || rays !== expected.rays) throw new Error('BCRHIT01 dimensions differ from workload');
  const count = frames * rays;
  const countBytes = Buffer.alloc(8); countBytes.writeBigUInt64LE(BigInt(count));
  const exact = createHash('sha256').update(countBytes);
  const diagnostic = new Fnv64();
  let offset = 16;
  let hits = 0;
  for (let frame = 0; frame < frames; ++frame) {
    if (word(hitBytes, offset, 'hit frame index') !== frame) throw new Error('BCRHIT01 frame order mismatch');
    offset += 4;
    for (let ray = 0; ray < rays; ++ray) {
      const recordOffset = offset;
      const present = word(hitBytes, offset, 'hit flag'); offset += 4;
      if (present > 1) throw new Error('invalid BCRHIT01 hit flag');
      diagnostic.u32(present);
      const distance = number(hitBytes, offset, 'hit distance'); offset += 4;
      const x = number(hitBytes, offset, 'hit x'); offset += 4;
      const y = number(hitBytes, offset, 'hit y'); offset += 4;
      const z = number(hitBytes, offset, 'hit z'); offset += 4;
      if (distance < 0) throw new Error('negative BCRHIT01 hit distance');
      if (!present && (hitBytes.readUInt32LE(recordOffset + 4) !== 0
        || hitBytes.readUInt32LE(recordOffset + 8) !== 0
        || hitBytes.readUInt32LE(recordOffset + 12) !== 0
        || hitBytes.readUInt32LE(recordOffset + 16) !== 0)) {
        throw new Error('noncanonical BCRHIT01 miss');
      }
      exact.update(hitBytes.subarray(recordOffset, offset));
      if (present) {
        hits += 1;
        diagnostic.i64(quantize(distance));
        diagnostic.i64(quantize(x));
        diagnostic.i64(quantize(y));
        diagnostic.i64(quantize(z));
      }
    }
  }
  if (offset !== hitBytes.length) throw new Error('BCRHIT01 has missing or trailing bytes');
  return { frames, rays, output_count: count, hit_count: hits, miss_count: count - hits,
    stream_sha256: sha256(hitBytes), output_exact_hash: exact.digest('hex'), output_hash: diagnostic.finish() };
}
