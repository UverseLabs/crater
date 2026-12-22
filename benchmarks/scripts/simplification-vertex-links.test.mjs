import assert from 'node:assert/strict';
import test from 'node:test';
import { certifyClosedVertexLinks, closedVertexLinks } from './simplification-vertex-links.mjs';

const faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
const tetra = { points: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], faces };
const pinched = { points: [...tetra.points, [-1, 0, 0], [0, -1, 0], [0, 0, -1]],
  faces: [...faces, ...faces.map(face => face.map(v => v === 0 ? 0 : v + 3))] };

function record(mesh) {
  const bytes = Buffer.alloc(8 + 12 * (mesh.points.length + mesh.faces.length));
  bytes.writeUInt32LE(mesh.points.length, 0); bytes.writeUInt32LE(mesh.faces.length, 4);
  let offset = 8;
  for (const point of mesh.points) for (const value of point) {
    bytes.writeFloatLE(value, offset); offset += 4;
  }
  for (const face of mesh.faces) for (const value of face) {
    bytes.writeUInt32LE(value, offset); offset += 4;
  }
  return bytes;
}
function input(mesh) {
  const header = Buffer.alloc(12); header.write('SFP1');
  header.writeUInt32LE(2, 4); header.writeUInt32LE(0, 8);
  const data = record(mesh);
  return Buffer.concat([header.subarray(0, 4), data.subarray(0, 8),
    header.subarray(4), data.subarray(8)]);
}
function trace(meshes) {
  const header = Buffer.alloc(8); header.write('SFT1'); header.writeUInt32LE(meshes.length, 4);
  return Buffer.concat([header, ...meshes.map(record)]);
}

test('ordinary closed links and separate disconnected shells pass', () => {
  assert.equal(closedVertexLinks(tetra).invalid_closed_vertex_links, 0);
  const separate = { points: [...tetra.points, ...tetra.points],
    faces: [...faces, ...faces.map(face => face.map(v => v + 4))] };
  assert.equal(closedVertexLinks(separate).invalid_closed_vertex_links, 0);
});
test('two edge-manifold shells pinched at one vertex fail its disconnected link', () => {
  const edges = new Map();
  for (const face of pinched.faces) for (let i = 0; i < 3; ++i) {
    const a = face[i], b = face[(i + 1) % 3], key = [a, b].sort((x, y) => x - y).join(':');
    const state = edges.get(key) ?? { count: 0, balance: 0 };
    ++state.count; state.balance += a < b ? 1 : -1; edges.set(key, state);
  }
  assert.ok([...edges.values()].every(edge => edge.count === 2 && edge.balance === 0));
  assert.deepEqual(closedVertexLinks(pinched).invalid_vertex_ids, [0]);
});
test('open links and duplicate two-face digons are not closed simple cycles', () => {
  const triangle = { points: tetra.points.slice(0, 3), faces: [[0, 1, 2]] };
  assert.equal(closedVertexLinks(triangle).invalid_closed_vertex_links, 3);
  assert.equal(closedVertexLinks({ ...triangle, faces: [[0, 1, 2], [0, 2, 1]] })
    .invalid_closed_vertex_links, 3);
});
test('unreferenced stored vertices are not misclassified as surface defects', () => {
  const audit = closedVertexLinks({ ...tetra, points: [...tetra.points, [9, 9, 9]] });
  assert.equal(audit.invalid_closed_vertex_links, 0);
  assert.equal(audit.unreferenced_vertices, 1);
});
test('invalid indices and repeated corners fail closed', () => {
  for (const face of [[0, 0, 1], [-1, 1, 2], [0, 1, 4], [0, 1, 1.5]])
    assert.throws(() => closedVertexLinks({ ...tetra, faces: [face] }));
});
test('complete traces bind every record and reject a bad final output', () => {
  const valid = Array.from({ length: 22 }, () => tetra);
  const audit = certifyClosedVertexLinks(input(tetra), trace(valid));
  assert.equal(audit.records, 22); assert.equal(audit.outputs.length, 1);
  assert.equal(audit.passed, true);
  assert.throws(() => certifyClosedVertexLinks(input(tetra), trace([...valid.slice(0, 21), pinched])));
  assert.throws(() => certifyClosedVertexLinks(input(pinched), trace(valid)));
  assert.throws(() => certifyClosedVertexLinks(input(tetra), Buffer.concat([trace(valid), Buffer.from([0])])));
});
