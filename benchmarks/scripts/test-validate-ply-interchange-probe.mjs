import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validatePlyGeometry } from './validate-ply-interchange-probe.mjs';

const source = Buffer.alloc(20 + 12 * (3 + 1));
source.write('SFP1', 0, 'ascii');
source.writeUInt32LE(3, 4);
source.writeUInt32LE(1, 8);
[-0, 0, 0, 1, 0, 0, 0, 1, 0].forEach((value, index) =>
  source.writeFloatLE(value, 20 + 4 * index));
[0, 1, 2].forEach((value, index) => source.writeUInt32LE(value, 20 + 36 + 4 * index));

const header = Buffer.from('ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n');
const payload = Buffer.alloc(36 + 13);
source.copy(payload, 0, 20, 56);
payload.writeUInt8(3, 36);
source.copy(payload, 37, 56);
const encoded = Buffer.concat([header, payload]);

test('accepts exact signed-zero bits and ordered indices', () => {
  const result = validatePlyGeometry(source, encoded);
  assert.equal(result.vertex_coordinate_bits_equal, true);
  assert.equal(result.ordered_triangle_indices_equal, true);
});

test('rejects a normalized signed zero', () => {
  const damaged = Buffer.from(encoded);
  damaged.writeFloatLE(0, header.length);
  assert.throws(() => validatePlyGeometry(source, damaged), /vertex 0 axis 0 differs/);
});

test('rejects face reindexing, missing payload, and extra properties', () => {
  const reindexed = Buffer.from(encoded);
  reindexed.writeUInt32LE(2, header.length + 37);
  assert.throws(() => validatePlyGeometry(source, reindexed), /face 0 corner 0 differs/);
  assert.throws(() => validatePlyGeometry(source, encoded.subarray(0, -1)), /Expected values to be strictly equal/);
  const extra = Buffer.concat([header.subarray(0, -11), Buffer.from('property float quality\nend_header\n'), payload]);
  assert.throws(() => validatePlyGeometry(source, extra), /Expected values to be strictly equal/);
});
