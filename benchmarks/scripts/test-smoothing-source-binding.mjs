import test from 'node:test';
import assert from 'node:assert/strict';
import { auditSmoothingSource, orderedPositionsHash, sha256 } from './smoothing-source-binding.mjs';

const audit = text => auditSmoothingSource(Buffer.from(text));
const source = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n';
function referenceFnv(integers) {
  let hash = 14695981039346656037n;
  for (const integer of integers) {
    const bytes = Buffer.alloc(8); bytes.writeBigInt64LE(BigInt(integer));
    for (const byte of bytes) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 1099511628211n);
  }
  return hash.toString(16).padStart(16, '0');
}

test('source bindings match independently packed triangle records', () => {
  const result = audit(source);
  const indexed = Buffer.alloc(64);
  indexed.writeBigUInt64LE(3n); indexed.writeBigUInt64LE(1n, 8);
  indexed.writeFloatLE(1, 28); indexed.writeFloatLE(1, 44);
  indexed.writeUInt32LE(0, 52); indexed.writeUInt32LE(1, 56); indexed.writeUInt32LE(2, 60);
  assert.equal(result.input_exact_hash, sha256(indexed));
  const canonical = Buffer.alloc(44); canonical.writeBigUInt64LE(1n);
  // (0,0,0) is the unsigned-bit lexicographic first corner; retain winding.
  canonical.writeFloatLE(1, 20); canonical.writeFloatLE(1, 36);
  assert.equal(result.input_canonical_exact_hash, sha256(canonical));
  assert.equal(result.input_hash, referenceFnv([1, 0, 0, 0, 1000000, 0, 0, 0, 1000000, 0]));
  assert.equal(result.input_scale, Math.sqrt(2));
  const scale = Buffer.alloc(8); scale.writeDoubleBE(Math.sqrt(2));
  assert.equal(result.input_validation.scale_bits, scale.toString('hex'));
});

test('canonical hashes ignore cyclic rotation and face order, but retain winding and multiplicity', () => {
  const original = audit(source);
  const rotated = audit(source.replace('f 1 2 3', 'f 2 3 1'));
  assert.notEqual(original.input_exact_hash, rotated.input_exact_hash);
  for (const field of ['input_hash', 'input_canonical_exact_hash']) {
    assert.equal(original[field], rotated[field]);
    assert.notEqual(original[field], audit(source.replace('f 1 2 3', 'f 1 3 2'))[field]);
    assert.notEqual(original[field], audit(source + 'f 1 2 3\n')[field]);
    assert.equal(audit(source + 'f 1 3 2\n')[field], audit(source.replace('f 1 2 3', 'f 1 3 2\nf 1 2 3'))[field]);
  }
});

test('signed zero is preserved in exact commitments but not quantized diagnostic hash', () => {
  const positive = audit(source), negative = audit(source.replace('v 0 0 0', 'v -0 0 0'));
  assert.ok(Object.is(negative.vertices[0][0], -0));
  assert.notEqual(positive.input_exact_hash, negative.input_exact_hash);
  assert.notEqual(positive.input_canonical_exact_hash, negative.input_canonical_exact_hash);
  assert.equal(positive.input_hash, negative.input_hash);
});

test('ordered positions use count-free little-endian signed-i64 FNV and half-away rounding', () => {
  assert.equal(orderedPositionsHash([]), 'cbf29ce484222325');
  assert.equal(orderedPositionsHash([[0.0078125, -0.0078125, -0]]), referenceFnv([7813, -7813, 0]));
  assert.equal(orderedPositionsHash([[5000, -5000, 1]]), referenceFnv([5000000000, -5000000000, 1000000]));
  assert.notEqual(orderedPositionsHash([[1, 2, 3]]), orderedPositionsHash([[3, 2, 1]]));
  for (const positions of [[[NaN, 0, 0]], [[Infinity, 0, 0]], [[1e20, 0, 0]], [[1, 2]], [['1', 2, 3]]]) {
    assert.throws(() => orderedPositionsHash(positions));
  }
});

test('strict source parsing rejects transformations and unsafe coordinates', () => {
  for (const text of ['', source.replace('f 1 2 3', 'f 0 2 3'), source.replace('f 1 2 3', 'f 1 2 4'),
    source.replace('f 1 2 3', 'f -1 2 3'), source.replace('f 1 2 3', 'f 1/1 2 3'),
    source.replace('f 1 2 3', 'f 1 2 3 1'), source + 'vn 0 0 1\n', '\uFEFF' + source,
    source.replace('v 1 0 0', 'v 0x10 0 0'), source.replace('v 1 0 0', 'v 1e50 0 0'),
    source.replace('v 1 0 0', 'v 1e20 0 0'), source.replace('v 1 0 0', 'v NaN 0 0')]) assert.throws(() => audit(text));
  assert.throws(() => auditSmoothingSource(Buffer.from([0xff])));
  const degenerate = audit(source.replace('f 1 2 3', 'f 1 1 2'));
  assert.deepEqual(degenerate.faces, [[0, 0, 1]]);
  assert.equal(audit('# comment\r\n' + source).input_exact_hash, audit(source).input_exact_hash);
});
