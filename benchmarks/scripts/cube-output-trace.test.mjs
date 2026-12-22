import assert from 'node:assert/strict';
import { test } from 'node:test';
import { expectedBatchTrace, verifyCubeOutputTraces } from './cube-output-trace.mjs';

const mesh = {
  size: 1,
  vertices: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5]],
  triangles: [[0, 1, 2]],
};

test('the independent trace binds all mesh coordinates, indices, and operation counts', () => {
  const one = expectedBatchTrace(mesh, 1);
  const many = expectedBatchTrace(mesh, 128);
  assert.match(one, /^[0-9a-f]{16}$/);
  assert.notEqual(one, many);
  assert.notEqual(one, expectedBatchTrace({ ...mesh, vertices: [[-0.5, -0.5, 0.5], ...mesh.vertices.slice(1)] }, 1));
  assert.notEqual(one, expectedBatchTrace({ ...mesh, triangles: [[0, 2, 1]] }, 1));
});

test('every warmup and timed tick must match the independently expected output', () => {
  const single = {
    size: 1,
    one_shot_trace: expectedBatchTrace(mesh, 1),
    warmup_traces: [expectedBatchTrace(mesh, 128)],
    warm_traces: [expectedBatchTrace(mesh, 128), expectedBatchTrace(mesh, 128)],
  };
  verifyCubeOutputTraces(single, mesh, 2, 1, 128);
  single.warm_traces[1] = '0000000000000000';
  assert.throws(() => verifyCubeOutputTraces(single, mesh, 2, 1, 128), /warm output trace mismatch at tick 1/);
});
