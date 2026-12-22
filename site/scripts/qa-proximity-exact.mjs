/** Run after building the local WebAssembly package with npm run wasm. */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import init, { SiteMesh } from '../public/live/pkg/crater_wasm.js';

const bytes = await readFile(new URL('../public/live/pkg/crater_wasm_bg.wasm', import.meta.url));
await init({ module_or_path: bytes });

function pose(x, y, z, scaleX = 1) {
  return new Float32Array([scaleX, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
}

function adjacent(value, step) {
  const buffer = new Float64Array([value]);
  new BigUint64Array(buffer.buffer)[0] += BigInt(step);
  return buffer[0];
}

// Repeated degenerate faces exercise source-ID ties across two BVH leaves.
const repeated = new SiteMesh(new Float32Array([0, 0, 0]), new Uint32Array(33));
const offset = new SiteMesh(new Float32Array([3, 3, 3]), new Uint32Array(3));
try {
  const root = Math.sqrt(3);
  for (const reflection of [1, -1]) {
    const transform = pose(1, 1, 1, reflection);
    for (const [tolerance, within] of [[0, false], [root, false], [adjacent(root, 1), true]]) {
      const result = repeated.exactMinimumToInstance(transform, tolerance);
      assert.equal(result.gap, root);
      assert.equal(result.squaredGap, 3);
      assert.equal(result.within, within);
      assert.deepEqual(result.triangles, new Uint32Array([0, 0]));
      assert.deepEqual(result.witnesses, new Float64Array([0, 0, 0, 1, 1, 1]));
      assert.deepEqual(result.barycentric, new Float64Array([1, 0, 0, 1, 0, 0]));
      assert.equal(result.signedDistance, undefined);
    }
  }

  // Both rounded world positions coincide although the source coordinates
  // and the original transform determine a positive, representable gap.
  const gap = 2 ** -54;
  for (const [tolerance, within] of [[0, false], [adjacent(gap, -1), false], [gap, true]]) {
    const result = offset.exactMinimumToInstance(pose(gap, 0, 0), tolerance);
    assert.equal(result.gap, gap);
    assert.equal(result.squaredGap, gap * gap);
    assert.equal(result.within, within);
    assert.deepEqual(result.witnesses, new Float64Array([3, 3, 3, 3, 3, 3]));
  }

  assert.throws(() => repeated.exactMinimumToInstance(new Float32Array(15), 0));
  assert.throws(() => repeated.exactMinimumToInstance(pose(0, 0, 0, 0), 0));
} finally {
  repeated.free();
  offset.free();
}

console.log('Exact minimum passed nine WASM metric and witness checks and two invalid-transform checks.');
