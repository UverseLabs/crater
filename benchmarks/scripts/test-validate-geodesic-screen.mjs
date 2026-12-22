import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateGeodesicSourceTopology, validateGeodesicTrace } from './validate-geodesic-screen.mjs';

function squareFixture() {
  const bytes = Buffer.alloc(20 + 12 * (4 + 2));
  bytes.write('SFP1', 0, 'ascii');
  bytes.writeUInt32LE(4, 4);
  bytes.writeUInt32LE(2, 8);
  const points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]];
  points.forEach((point, vertex) => point.forEach((axis, index) =>
    bytes.writeFloatLE(axis, 20 + 12 * vertex + 4 * index)));
  [0, 1, 2, 0, 2, 3].forEach((vertex, index) =>
    bytes.writeUInt32LE(vertex, 20 + 12 * 4 + 4 * index));
  return bytes;
}

function trace(path, length, source = 0, target = 2) {
  const records = 22;
  const bytes = Buffer.alloc(16 + records * (12 + 4 * path.length));
  bytes.write('GFT1', 0, 'ascii');
  bytes.writeUInt32LE(records, 4);
  bytes.writeUInt32LE(source, 8);
  bytes.writeUInt32LE(target, 12);
  for (let record = 0; record < records; record++) {
    const offset = 16 + record * (12 + 4 * path.length);
    bytes.writeUInt32LE(path.length, offset);
    bytes.writeDoubleLE(length, offset + 4);
    path.forEach((vertex, index) => bytes.writeUInt32LE(vertex, offset + 12 + 4 * index));
  }
  return bytes;
}

const input = squareFixture();
const optimum = Math.SQRT2;
const audit = bytes => validateGeodesicTrace(input, bytes, 0, 2, 1);

test('accepts every shortest source-edge path record', () => {
  const report = audit(trace([0, 2], optimum));
  assert.equal(report.records, 22);
  assert.equal(report.boundary_edges, 4);
  assert.equal(report.non_manifold_edges, 0);
  assert.equal(report.max_shortest_path_error, 0);
  assert.deepEqual(validateGeodesicSourceTopology(input), {
    boundary_edges: 4, non_manifold_edges: 0, orientation_conflicts: 0,
  });
});

test('directed incidence detects a closed-edge winding conflict', () => {
  const flipped = Buffer.from(input);
  const secondFace = 20 + 12 * 4 + 12;
  flipped.writeUInt32LE(3, secondFace + 4);
  flipped.writeUInt32LE(2, secondFace + 8);
  assert.equal(validateGeodesicSourceTopology(flipped).orientation_conflicts, 1);
});

test('rejects a longer but otherwise valid source-edge path', () => {
  assert.throws(() => audit(trace([0, 1, 2], 2)), /exceeds Dijkstra optimum/);
});

test('rejects paths containing an edge absent from the source', () => {
  assert.throws(() => audit(trace([0, 1, 3, 2], 3)), /non-source edge/);
});

test('rejects a false distance even when the vertices are optimal', () => {
  assert.throws(() => audit(trace([0, 2], 2)), /length misreported/);
});

test('rejects a wrong endpoint, a truncated record, and trailing data', () => {
  assert.throws(() => audit(trace([1, 2], 1)), /Expected values to be strictly equal/);
  assert.throws(() => audit(trace([0, 2], optimum).subarray(0, -1)), /truncated/);
  assert.throws(() => audit(Buffer.concat([trace([0, 2], optimum), Buffer.from([0])])),
    /trailing GFT1 bytes/);
});
