import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cases, denseFixture } from './level-set-dense-fixtures.mjs';

const frozenHashes = {
  'offset-sphere-grid32': '2a0f2ae3478d255e8faaf1d7722a9e353ea499166fc336f2635a6fdb3d4d7ca2',
  'offset-sphere-grid64': '684ab541e03dd627912b8c0106d8981445ff92c0890b4fa08f44c5a33723cdfc',
  'offset-ellipsoid-grid32': '4292b9692348144d2b4d59c4fdf1029e10f8701877c1be802f3678f41d813c87',
  'offset-ellipsoid-grid64': 'b5d5620a45c03615490c376345e3d67f08854f84f9ee909ed8c36da5e3511a73',
};

for (const { field, cells } of cases) test(`${field}/${cells}: exact common f32/f64 samples and x-major layout`, () => {
  const { metadata, samples } = denseFixture(field, cells);
  const side = cells + 1;
  const coefficients = field === 'offset-sphere' ? [1n, 1n, 1n] : [9n, 16n, 25n];
  const rhs = field === 'offset-sphere' ? 6400n : 36864n;
  let negative = 0, positive = 0, zeros = 0;
  // Independent integer-rational oracle: decode index instead of nested generator loops.
  for (let index = 0; index < side ** 3; ++index) {
    const coordinate = [index % side, Math.floor(index / side) % side, Math.floor(index / side ** 2)];
    for (let axis = 0; axis < 3; ++axis) {
      assert.equal(metadata.meshlib_mapping.origin[axis] + (coordinate[axis] + 0.5) * metadata.spacing[axis],
        metadata.origin[axis] + coordinate[axis] * metadata.spacing[axis]);
    }
    const q = coordinate.map((i, axis) => -128n + 256n * BigInt(i) / BigInt(cells) - [8n, -4n, 6n][axis]);
    const numerator = q.reduce((sum, value, axis) => sum + coefficients[axis] * value * value, -rhs);
    const expected = Number(numerator) / 16384;
    const decoded = samples.readFloatLE(4 * index);
    assert.equal(decoded, expected);
    negative += Number(decoded < 0); positive += Number(decoded > 0); zeros += Number(decoded === 0);
    if (coordinate.some(i => i === 0 || i === cells)) assert.ok(decoded > 0, 'surface stays away from clipped grid boundary');
  }
  assert.ok(negative > 0 && positive > 0);
  assert.equal(metadata.exact_isovalue_samples, zeros);
  assert.equal(metadata.sample_count, side ** 3);
  assert.equal(metadata.byte_count, 4 * side ** 3);
  assert.equal(denseFixture(field, cells).metadata.sha256, metadata.sha256);
  assert.equal(metadata.sha256, frozenHashes[metadata.id]);
  assert.equal(metadata.quality_certificate, false);
});

test('rejects unregistered field and resolution', () => {
  assert.throws(() => denseFixture('unknown', 32));
  assert.throws(() => denseFixture('offset-sphere', 33));
});
