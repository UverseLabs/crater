#!/usr/bin/env node
// Untimed independent geometry/topology gate for a single shared contour.
// This is a capability probe, not a publishable performance comparison.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const expected = [
  [0, 0], [6, 0], [6, 4], [4, 4], [4, 2], [2, 2], [2, 4], [0, 4],
  [0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5],
];
const scaled = expected.map(point => point.map(value => BigInt(Math.round(value * 2))));
const rings = [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11]];
const key = (a, b) => `${Math.min(a, b)},${Math.max(a, b)}`;
const expectedBoundary = new Set(rings.flatMap(ring =>
  ring.map((id, index) => key(id, ring[(index + 1) % ring.length]))));
const orient = (a, b, c) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
const exactOrient = (a, b, c) => {
  const [ax, ay] = scaled[a], [bx, by] = scaled[b], [cx, cy] = scaled[c];
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
};
const exactIncircle = (a, b, c, d) => {
  const [dx, dy] = scaled[d];
  const [ax, ay] = scaled[a].map((value, axis) => value - [dx, dy][axis]);
  const [bx, by] = scaled[b].map((value, axis) => value - [dx, dy][axis]);
  const [cx, cy] = scaled[c].map((value, axis) => value - [dx, dy][axis]);
  return (ax * ax + ay * ay) * (bx * cy - by * cx)
    - (bx * bx + by * by) * (ax * cy - ay * cx)
    + (cx * cx + cy * cy) * (ax * by - ay * bx);
};
const inside = (point, ring) => {
  let hits = false;
  for (let index = 0; index < ring.length; index++) {
    const a = expected[ring[index]], b = expected[ring[(index + 1) % ring.length]];
    if ((a[1] > point[1]) !== (b[1] > point[1]) &&
        point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0]) hits = !hits;
  }
  return hits;
};
const incircle = (a, b, c, d) => {
  const ax = a[0] - d[0], ay = a[1] - d[1];
  const bx = b[0] - d[0], by = b[1] - d[1];
  const cx = c[0] - d[0], cy = c[1] - d[1];
  return (ax * ax + ay * ay) * (bx * cy - by * cx)
    - (bx * bx + by * by) * (ax * cy - ay * cx)
    + (cx * cx + cy * cy) * (ax * by - ay * bx);
};

export function validateContourFixture(path) {
  const bytes = readFileSync(path);
  const words = bytes.toString('utf8').trim().split(/\s+/);
  assert.equal(words.shift(), 'C2P1');
  assert.equal(Number(words.shift()), expected.length);
  assert.equal(Number(words.shift()), rings.length);
  const positions = expected.map(() => [Number(words.shift()), Number(words.shift())]);
  const contours = rings.map(ring => {
    assert.equal(Number(words.shift()), ring.length);
    return ring.map(() => Number(words.shift()));
  });
  assert.deepEqual(positions, expected);
  assert.deepEqual(contours, rings);
  assert.equal(words.length, 0, 'trailing C2P1 input');
  return createHash('sha256').update(bytes).digest('hex');
}

export function validateTriangulation(label, output) {
  assert.ok(Array.isArray(output.points) && Array.isArray(output.faces), `${label}: missing geometry`);
  assert.equal(output.points.length, expected.length, `${label}: unexpected vertex count`);
  assert.equal(output.faces.length, 12, `${label}: unexpected face count`);
  assert.equal(output.vertices, output.points.length, `${label}: incorrect declared vertex count`);
  assert.equal(output.triangles, output.faces.length, `${label}: incorrect declared triangle count`);
  const mapping = output.points.map(point => {
    assert.ok(Array.isArray(point) && point.length === 2 && point.every(Number.isFinite));
    const matches = expected.flatMap((source, id) =>
      Math.hypot(point[0] - source[0], point[1] - source[1]) <= 1e-8 ? [id] : []);
    assert.equal(matches.length, 1, `${label}: generated or displaced vertex`);
    return matches[0];
  });
  assert.equal(new Set(mapping).size, expected.length, `${label}: duplicate/missing source vertex`);
  const edges = new Map();
  let area = 0, exactDoubleAreaScaled = 0n, maximumVertexError = 0;
  for (let id = 0; id < mapping.length; id++)
    maximumVertexError = Math.max(maximumVertexError,
      Math.hypot(output.points[id][0] - expected[mapping[id]][0],
        output.points[id][1] - expected[mapping[id]][1]));
  for (const face of output.faces) {
    assert.ok(Array.isArray(face) && face.length === 3 &&
      face.every(id => Number.isInteger(id) && id >= 0 && id < mapping.length) &&
      new Set(face).size === 3, `${label}: invalid triangle`);
    const vertices = face.map(id => output.points[id]);
    const sourceFace = face.map(id => mapping[id]);
    const exactSigned = exactOrient(...sourceFace);
    assert.ok(exactSigned > 0n, `${label}: source-exact orientation failed`);
    exactDoubleAreaScaled += exactSigned;
    const signed = 0.5 * orient(...vertices);
    assert.ok(signed > 1e-12, `${label}: non-CCW or degenerate triangle`);
    area += signed;
    const centroid = [0, 1].map(axis => vertices.reduce((sum, point) => sum + point[axis], 0) / 3);
    assert.ok(inside(centroid, rings[0]) && !inside(centroid, rings[1]),
      `${label}: triangle centroid outside filled domain`);
    for (let corner = 0; corner < 3; corner++) {
      const from = face[corner], to = face[(corner + 1) % 3];
      const sourceA = mapping[from], sourceB = mapping[to], edgeKey = key(sourceA, sourceB);
      const uses = edges.get(edgeKey) ?? [];
      uses.push({ face, from, to, opposite: face[(corner + 2) % 3],
        direction: sourceA < sourceB ? 1 : -1 });
      edges.set(edgeKey, uses);
    }
  }
  assert.ok(Math.abs(area - 19) <= 1e-7, `${label}: wrong filled area ${area}`);
  assert.equal(exactDoubleAreaScaled, 152n, `${label}: source-exact area differs from 19`);
  assert.ok(Math.abs(output.area - area) <= 1e-7, `${label}: declared area disagrees`);
  const actualBoundary = new Set(), uniqueEdges = [];
  const faceIds = new Map(output.faces.map((face, id) => [face, id]));
  const adjacency = output.faces.map(() => []);
  let localDelaunayChecks = 0, maximumIncircle = 0, exactDelaunayChecks = 0;
  for (const [edgeKey, uses] of edges) {
    assert.ok(uses.length === 1 || uses.length === 2, `${label}: non-manifold edge`);
    if (uses.length === 1) actualBoundary.add(edgeKey);
    else {
      const firstFace = faceIds.get(uses[0].face), secondFace = faceIds.get(uses[1].face);
      adjacency[firstFace].push(secondFace);
      adjacency[secondFace].push(firstFace);
      assert.equal(uses[0].direction + uses[1].direction, 0,
        `${label}: orientation conflict`);
      const [a, b, c] = uses[0].face.map(id => output.points[id]);
      const d = output.points[uses[1].opposite];
      const u = output.points[uses[0].from], v = output.points[uses[0].to];
      const oppositeA = output.points[uses[0].opposite];
      if (orient(oppositeA, d, u) * orient(oppositeA, d, v) < -1e-12) {
        localDelaunayChecks++;
        const violation = incircle(a, b, c, d);
        maximumIncircle = Math.max(maximumIncircle, violation);
        assert.ok(violation <= 1e-5, `${label}: illegal unconstrained interior edge`);
      }
      const sourceA = mapping[uses[0].opposite], sourceB = mapping[uses[1].opposite];
      const sourceU = mapping[uses[0].from], sourceV = mapping[uses[0].to];
      if (exactOrient(sourceA, sourceB, sourceU) *
          exactOrient(sourceA, sourceB, sourceV) < 0n) {
        exactDelaunayChecks++;
        const [a, b, c] = uses[0].face.map(id => mapping[id]);
        assert.ok(exactIncircle(a, b, c, sourceB) <= 0n,
          `${label}: illegal source-exact Delaunay diagonal`);
      }
    }
    const [sourceA, sourceB] = edgeKey.split(',').map(Number);
    uniqueEdges.push([output.points[mapping.indexOf(sourceA)], output.points[mapping.indexOf(sourceB)],
      sourceA, sourceB]);
  }
  assert.deepEqual([...actualBoundary].sort(), [...expectedBoundary].sort(),
    `${label}: boundary differs from input contours`);
  const connected = new Set([0]), pending = [0];
  while (pending.length) for (const neighbor of adjacency[pending.pop()]) {
    if (!connected.has(neighbor)) {
      connected.add(neighbor);
      pending.push(neighbor);
    }
  }
  assert.equal(connected.size, output.faces.length, `${label}: disconnected patch`);
  for (let i = 0; i < uniqueEdges.length; i++) for (let j = i + 1; j < uniqueEdges.length; j++) {
    const [a, b, ai, bi] = uniqueEdges[i], [c, d, ci, di] = uniqueEdges[j];
    if (ai === ci || ai === di || bi === ci || bi === di) continue;
    assert.ok(!(orient(a, b, c) * orient(a, b, d) < -1e-12 &&
      orient(c, d, a) * orient(c, d, b) < -1e-12), `${label}: crossing triangle edges`);
  }
  assert.equal(output.boundary_edges, expectedBoundary.size);
  assert.equal(output.non_manifold_edges, 0);
  assert.equal(output.direction_conflicts, 0);
  assert.equal(output.nonpositive_triangles, 0);
  return { vertices: mapping.length, triangles: output.faces.length, area,
    boundary_edges: actualBoundary.size, maximum_vertex_error: maximumVertexError,
    local_delaunay_checks: localDelaunayChecks,
    exact_delaunay_checks: exactDelaunayChecks,
    maximum_positive_incircle: maximumIncircle };
}

if (process.argv[1]?.endsWith('probe-triangulation-compatibility.mjs')) {
  assert.equal(process.argv.length, 5,
    'usage: node probe-triangulation-compatibility.mjs PHOTON_EXE MESHLIB_EXE FIXTURE.c2p');
  const sourceSha = validateContourFixture(process.argv[4]);
  const run = executable => {
    const result = spawnSync(executable, [process.argv[4]], { encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr || result.error?.message);
    return JSON.parse(result.stdout);
  };
  const photon = validateTriangulation('PhotonMesh', run(process.argv[2]));
  const meshlib = validateTriangulation('MeshLib', run(process.argv[3]));
  console.log(JSON.stringify({ schema: 'photonmesh-triangulation-capability-probe-1',
    source_sha256: sourceSha,
    contract: 'one concave contour with one hole, positive area 19 and unchanged input vertices within 1e-8',
    photonmesh: photon, meshlib }, null, 2));
}
