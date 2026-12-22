// Explicit fixture identity is separate from the procedural size label. These
// checks bind actual ordered geometry; labels and approximate counts cannot
// turn an arbitrary input into a registered benchmark fixture.
import {createHash} from 'node:crypto';
import {parseIndexedTriangleObj} from './adjacency-output-oracle.mjs';

export const CUSTOM_FIXTURE_ID = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const HASH = /^[0-9a-f]{64}$/;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const compare = (a, b) => {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return 0;
};
const bits = value => {
  const b = Buffer.alloc(4); b.writeFloatLE(value); return b.readUInt32LE();
};
const f64Bits = value => {
  const b = Buffer.alloc(8); b.writeDoubleLE(value); return b.readBigUInt64LE().toString(16).padStart(16, '0');
};

export function auditCustomInput(bytes) {
  const {vertices, faces} = parseIndexedTriangleObj(bytes.toString('utf8'));
  if (!vertices.length || !faces.length) throw Error('custom fixture must contain vertices and faces');
  const input = Buffer.alloc(16 + 12 * vertices.length + 12 * faces.length);
  input.writeBigUInt64LE(BigInt(vertices.length)); input.writeBigUInt64LE(BigInt(faces.length), 8);
  let cursor = 16;
  for (const vertex of vertices) for (const value of vertex) { input.writeFloatLE(value, cursor); cursor += 4; }
  for (const face of faces) for (const id of face) { input.writeUInt32LE(id, cursor); cursor += 4; }
  const canonical = faces.map(face => {
    const points = face.map(id => vertices[id].map(bits));
    return [0, 1, 2].map(i => [...points[i], ...points[(i + 1) % 3], ...points[(i + 2) % 3]]).sort(compare)[0];
  }).sort(compare);
  const soup = Buffer.alloc(8 + 36 * faces.length);
  soup.writeBigUInt64LE(BigInt(faces.length)); cursor = 8;
  for (const face of canonical) for (const value of face) { soup.writeUInt32LE(value, cursor); cursor += 4; }
  const minimum = [...vertices[0]], maximum = [...vertices[0]];
  for (const vertex of vertices) for (let axis = 0; axis < 3; axis++) {
    minimum[axis] = Math.min(minimum[axis], vertex[axis]); maximum[axis] = Math.max(maximum[axis], vertex[axis]);
  }
  const delta = maximum.map((value, axis) => value - minimum[axis]);
  // Deliberately use the same declared (non-hypot) f64 diagonal contract.
  const scale = Math.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
  if (!Number.isFinite(scale) || scale <= 0) throw Error('custom fixture has invalid input scale');
  return {obj_sha256: sha(bytes), input_vertices: vertices.length, input_triangles: faces.length,
    input_exact_hash: sha(input), input_canonical_exact_hash: sha(soup), input_scale_bits: f64Bits(scale)};
}

export function customFixtureRegistry(document) {
  if (document?.schema !== 'photonmesh-custom-fixture-registry-1' || !Array.isArray(document.fixtures))
    throw Error('invalid custom fixture registry');
  const entries = new Map();
  for (const entry of document.fixtures) {
    if (!CUSTOM_FIXTURE_ID.test(entry.id ?? '') || entries.has(entry.id)) throw Error('invalid or duplicate custom fixture ID');
    if (typeof entry.input_obj !== 'string' || !/^benchmarks\/fixtures\/[a-zA-Z0-9_./-]+\.obj$/.test(entry.input_obj)
      || entry.input_obj.split('/').includes('..')) throw Error('invalid custom fixture path');
    for (const key of ['obj_sha256', 'input_exact_hash', 'input_canonical_exact_hash'])
      if (!HASH.test(entry[key] ?? '')) throw Error(`invalid custom registration ${key}`);
    if (!/^[0-9a-f]{16}$/.test(entry.input_scale_bits ?? '')) throw Error('invalid custom scale bits');
    for (const key of ['input_vertices', 'input_triangles'])
      if (!Number.isSafeInteger(entry[key]) || entry[key] < 1) throw Error(`invalid custom registration ${key}`);
    if (typeof entry.conversion_id !== 'string' || !entry.conversion_id || !Array.isArray(entry.source_files) || !entry.source_files.length)
      throw Error('custom registration lacks conversion/source provenance');
    for (const source of entry.source_files) {
      if (typeof source.path !== 'string' || !/^benchmarks\/assets\/[a-zA-Z0-9_./-]+$/.test(source.path)
        || source.path.split('/').includes('..') || !HASH.test(source.checkout_sha256 ?? '')
        || !HASH.test(source.pinned_sha256 ?? '') || !['raw', 'lf-text'].includes(source.pinned_encoding))
        throw Error('invalid custom source-file binding');
    }
    entries.set(entry.id, entry);
  }
  return entries;
}

export function validateCustomIdentity(identity, casePrefix, registry) {
  const suffix = identity.case_id.slice(casePrefix.length + 1);
  const custom = suffix === 'custom' || suffix.startsWith('custom/');
  if (!custom && identity.custom_fixture_id === undefined) return null;
  if (!custom || !CUSTOM_FIXTURE_ID.test(identity.custom_fixture_id ?? '')
    || identity.case_id !== `${casePrefix}/custom/${identity.custom_fixture_id}`)
    throw Error('custom case and explicit custom_fixture_id must match');
  const entry = registry.get(identity.custom_fixture_id);
  if (!entry) throw Error('custom fixture is not registered');
  for (const key of ['input_vertices', 'input_triangles', 'input_exact_hash', 'input_canonical_exact_hash'])
    if (identity[key] !== entry[key]) throw Error(`custom identity ${key} differs from registered input`);
  if (f64Bits(identity.input_scale) !== entry.input_scale_bits) throw Error('custom identity scale differs from registered input');
  return entry;
}

export function verifyCustomRegistrationInput(entry, bytes) {
  const actual = auditCustomInput(bytes);
  for (const [key, value] of Object.entries(actual))
    if (entry[key] !== value) throw Error(`registered custom input ${key} differs from physical OBJ`);
  return actual;
}
