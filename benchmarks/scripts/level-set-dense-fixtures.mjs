// Correctness-preflight inputs, not a timing or competitor certificate.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const cases = Object.freeze([
  ['offset-sphere', 32], ['offset-sphere', 64],
  ['offset-ellipsoid', 32], ['offset-ellipsoid', 64],
].map(([field, cells]) => Object.freeze({ field, cells })));

export function denseFixture(field, cells) {
  assert.ok(['offset-sphere', 'offset-ellipsoid'].includes(field));
  assert.ok([32, 64].includes(cells));
  const coefficients = field === 'offset-sphere' ? [1, 1, 1] : [9, 16, 25];
  const rhsNumerator = field === 'offset-sphere' ? 6400 : 36864;
  const side = cells + 1;
  const samples = Buffer.alloc(side ** 3 * 4);
  let zeros = 0, minimum = Infinity, maximum = -Infinity;
  for (let z = 0; z < side; ++z) for (let y = 0; y < side; ++y) for (let x = 0; x < side; ++x) {
    // q = 128*(position-center), so all field arithmetic is integral.
    const q = [x, y, z].map((i, axis) => -128 + 256 * i / cells - [8, -4, 6][axis]);
    const numerator = q.reduce((sum, value, axis) => sum + coefficients[axis] * value ** 2, -rhsNumerator);
    assert.ok(Number.isSafeInteger(numerator) && Math.abs(numerator) < 2 ** 24);
    const value = numerator / 16384;
    assert.equal(Math.fround(value), value, 'input must be exactly f32 and f64');
    const index = x + side * (y + side * z);
    samples.writeFloatLE(value, index * 4);
    zeros += Number(value === 0);
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
  }
  const metadata = {
    schema: 'photonmesh-dense-level-set-preflight-1',
    status: 'correctness-preflight-not-certified',
    id: `${field}-grid${cells}`, field, cells, dimensions: [side, side, side],
    origin: [-1, -1, -1], spacing: [2 / cells, 2 / cells, 2 / cells],
    // Pinned SimpleVolume accessor adds a half-voxel shift. This is an
    // adapter mapping proposal verified from source, not an executed adapter.
    meshlib_mapping: { origin: [-1 - 1 / cells, -1 - 1 / cells, -1 - 1 / cells], lessInside: true, iso: 0 },
    center: [1 / 16, -1 / 32, 3 / 64], coefficients,
    iso_rhs: rhsNumerator / 16384, extraction_isovalue: 0,
    layout: 'x+nx*(y+ny*z)', encoding: 'little-endian-f32',
    sample_count: side ** 3, byte_count: samples.length,
    sha256: createHash('sha256').update(samples).digest('hex'),
    exact_isovalue_samples: zeros, minimum, maximum,
    timings_collected: false, quality_certificate: false,
  };
  return { metadata, samples };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  assert.equal(process.argv.length, 3, 'usage: node level-set-dense-fixtures.mjs OUTPUT_DIRECTORY');
  const directory = resolve(process.argv[2]);
  mkdirSync(directory, { recursive: true });
  for (const { field, cells } of cases) {
    const { metadata, samples } = denseFixture(field, cells);
    // Never replace previously frozen input bytes or metadata.
    writeFileSync(join(directory, `${metadata.id}.f32le`), samples, { flag: 'wx' });
    writeFileSync(join(directory, `${metadata.id}.json`), `${JSON.stringify(metadata, null, 2)}\n`, { flag: 'wx' });
    process.stdout.write(`${JSON.stringify(metadata)}\n`);
  }
}
