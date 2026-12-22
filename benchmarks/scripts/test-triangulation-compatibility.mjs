import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateContourFixture, validateTriangulation } from './probe-triangulation-compatibility.mjs';

const reference = {
  vertices: 12, triangles: 12, area: 19, boundary_edges: 12,
  non_manifold_edges: 0, direction_conflicts: 0, nonpositive_triangles: 0,
  points: [[0, 0], [6, 0], [6, 4], [4, 4], [4, 2], [2, 2],
    [2, 4], [0, 4], [0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5]],
  faces: [[0, 1, 11], [0, 8, 9], [0, 9, 7], [0, 11, 8],
    [1, 2, 4], [1, 4, 11], [2, 3, 4], [4, 5, 11],
    [5, 6, 7], [5, 7, 9], [5, 9, 10], [5, 10, 11]],
};
const copy = () => structuredClone(reference);

test('contour oracle rejects displaced vertices, wrong winding and filled holes', () => {
  assert.match(validateContourFixture('benchmarks/fixtures/concave-hole-v1.c2p'), /^[0-9a-f]{64}$/);
  const correct = validateTriangulation('reference', copy());
  assert.equal(correct.area, 19);
  assert.equal(correct.boundary_edges, 12);

  const displaced = copy();
  displaced.points[0][0] = 0.01;
  assert.throws(() => validateTriangulation('displaced', displaced));

  const flipped = copy();
  [flipped.faces[0][1], flipped.faces[0][2]] = [flipped.faces[0][2], flipped.faces[0][1]];
  assert.throws(() => validateTriangulation('flipped', flipped));

  const hole = copy();
  hole.faces[0] = [8, 11, 10];
  assert.throws(() => validateTriangulation('filled hole', hole));
});
