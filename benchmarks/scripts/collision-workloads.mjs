// Frozen, indexed CPU face-pair workload and independent f64 triangle oracle.
// No timing may be published solely from this generator or its own oracle.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const f32 = Math.fround;
const cubeFaces = [
  [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
  [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
  [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
];
const unitCube = [
  [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
];
const subtract = (a, b) => a.map((x, axis) => x - b[axis]);
const add = (a, b) => a.map((x, axis) => x + b[axis]);
const scale = (a, factor) => a.map(x => x * factor);
const dot = (a, b) => a.reduce((sum, x, axis) => sum + x * b[axis], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normal = triangle => cross(subtract(triangle[1], triangle[0]),
  subtract(triangle[2], triangle[0]));

function cutterVertex(point) {
  const y = point[1] * Math.cos(.37) - point[2] * Math.sin(.37);
  const z = point[1] * Math.sin(.37) + point[2] * Math.cos(.37);
  const x = point[0] * Math.cos(.23) - y * Math.sin(.23);
  const yy = point[0] * Math.sin(.23) + y * Math.cos(.23);
  return [x, yy, z].map(component => f32(component * .6));
}

export function frozenCollisionFixture() {
  const poses = Array.from({ length: 10_021 }, (_, index) => {
    const centers = [[1.3, .12, .18], [-1.32, -.17, -.08],
      [2.6, .1, 0], [.1, 1.35, .24]];
    const center = centers[index % centers.length];
    const shift = Math.floor(index / centers.length) * .00001;
    return [f32(center[0] + shift), f32(center[1]), f32(center[2] + shift * .5)];
  });
  const distinct = new Set(poses.map(pose => pose.map(value =>
    Object.is(value, -0) ? '-0' : value.toString()).join(',')));
  assert.equal(distinct.size, poses.length, 'all operation poses must be distinct');
  return { a: { vertices: unitCube.map(point => point.map(f32)), faces: cubeFaces },
    b: { vertices: unitCube.map(cutterVertex), faces: cubeFaces }, poses };
}

// A broader pair-output fixture: 16 open two-face components and 16
// non-manifold three-face components (three incidents on edge 0-1).
export function frozenSheetCollisionFixture() {
  const localVertices = [[-1, -1, 0], [1, -1, 0], [0, 1, 0],
    [0, 0, 1], [0, 0, -1]];
  const localFaces = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
  const vertices = [], faces = [];
  for (let tile = 0; tile < 32; ++tile) {
    const center = [(tile % 8) * 5, Math.floor(tile / 8) * 5, 0];
    const base = vertices.length;
    vertices.push(...localVertices.map(point => add(point, center).map(f32)));
    for (const face of localFaces.slice(0, tile % 2 === 0 ? 2 : 3)) {
      faces.push(face.map(index => base + index));
    }
  }
  assert.equal(vertices.length, 160);
  assert.equal(faces.length, 80);
  const poses = Array.from({ length: 10_021 }, (_, index) => {
    const tile = Math.floor(index / 4) % 32;
    const localShift = [[0, 0, 0], [-.4, 0, 0], [2.5, 0, 0], [.3, 0, 0]][index % 4];
    const drift = Math.floor(index / 128) * .0001;
    return [f32((tile % 8) * 5 + localShift[0] + drift),
      f32(Math.floor(tile / 8) * 5 + localShift[1]), f32(localShift[2])];
  });
  assert.equal(new Set(poses.map(pose => pose.join(','))).size, poses.length,
    'every sheet-cutter pose must be distinct');
  return { a: { vertices, faces },
    b: { vertices: [[.2, -.7, -1], [.2, -.7, 1], [.2, .4, .2]]
      .map(point => point.map(f32)), faces: [[0, 1, 2]] }, poses };
}

export function encodeCollisionFixture(fixture) {
  const { a, b, poses } = fixture;
  const total = 24 + 12 * (a.vertices.length + a.faces.length +
    b.vertices.length + b.faces.length + poses.length);
  const bytes = Buffer.alloc(total);
  bytes.write('CQP1');
  [a.vertices.length, a.faces.length, b.vertices.length, b.faces.length,
    poses.length].forEach((value, index) => bytes.writeUInt32LE(value, 4 + index * 4));
  let offset = 24;
  for (const mesh of [a, b]) {
    for (const point of mesh.vertices) for (const coordinate of point) {
      bytes.writeFloatLE(coordinate, offset); offset += 4;
    }
    for (const face of mesh.faces) for (const index of face) {
      bytes.writeUInt32LE(index, offset); offset += 4;
    }
  }
  for (const pose of poses) for (const coordinate of pose) {
    bytes.writeFloatLE(coordinate, offset); offset += 4;
  }
  assert.equal(offset, bytes.length);
  return bytes;
}

export function decodeCollisionFixture(bytes) {
  assert.equal(bytes.toString('ascii', 0, 4), 'CQP1');
  const sizes = Array.from({ length: 5 }, (_, index) => bytes.readUInt32LE(4 + index * 4));
  const [aVertices, aFaces, bVertices, bFaces, poseCount] = sizes;
  assert.ok(aVertices >= 3 && bVertices >= 3 && aFaces >= 1 && bFaces >= 1);
  assert.ok(aVertices <= 100_000 && bVertices <= 100_000 &&
    aFaces <= 100_000 && bFaces <= 100_000 && poseCount === 10_021);
  assert.equal(bytes.length, 24 + 12 * sizes.reduce((sum, value) => sum + value, 0));
  let offset = 24;
  const mesh = (vertices, faces) => {
    const points = Array.from({ length: vertices }, () => Array.from({ length: 3 }, () => {
      const value = bytes.readFloatLE(offset); offset += 4;
      assert.ok(Number.isFinite(value));
      return value;
    }));
    const triangles = Array.from({ length: faces }, () => Array.from({ length: 3 }, () => {
      const index = bytes.readUInt32LE(offset); offset += 4;
      assert.ok(index < vertices);
      return index;
    }));
    return { vertices: points, faces: triangles };
  };
  const a = mesh(aVertices, aFaces);
  const b = mesh(bVertices, bFaces);
  const poses = Array.from({ length: poseCount }, () => Array.from({ length: 3 }, () => {
    const coordinate = bytes.readFloatLE(offset); offset += 4;
    assert.ok(Number.isFinite(coordinate));
    return coordinate;
  }));
  assert.equal(offset, bytes.length);
  return { a, b, poses };
}

function planeCut(triangle, distances) {
  const points = [];
  for (let edge = 0; edge < 3; ++edge) {
    const next = (edge + 1) % 3;
    const first = distances[edge], second = distances[next];
    if (first * second >= 0) continue;
    const t = first / (first - second);
    points.push(add(triangle[edge], scale(subtract(triangle[next], triangle[edge]), t)));
  }
  return points;
}

// Strict proper-transverse predicate. A crossing with a vertex on the other
// plane or a zero-width interval is outside this first benchmark's admission.
export function properTransversePair(a, b) {
  const na = normal(a), nb = normal(b);
  assert.ok(dot(na, na) > 1e-8 && dot(nb, nb) > 1e-8,
    'degenerate source triangle is outside admitted corpus');
  const da = a.map(point => dot(nb, subtract(point, b[0])));
  const db = b.map(point => dot(na, subtract(point, a[0])));
  const side = distances => distances.every(value => value > 0) ||
    distances.every(value => value < 0);
  if (side(da) || side(db)) return false;
  const direction = cross(na, nb);
  if (dot(direction, direction) < 1e-12) return false; // parallel/coplanar
  assert.ok([...da, ...db].every(value => Math.abs(value) > 1e-5),
    'near-plane vertex would make the equivalent predicate ambiguous');
  const cutA = planeCut(a, da), cutB = planeCut(b, db);
  assert.equal(cutA.length, 2);
  assert.equal(cutB.length, 2);
  const range = cut => cut.map(point => dot(point, direction)).sort((x, y) => x - y);
  const [a0, a1] = range(cutA), [b0, b1] = range(cutB);
  const overlap = Math.min(a1, b1) - Math.max(a0, b0);
  assert.ok(Math.abs(overlap) > 1e-5, 'near-tangent face pair is outside corpus');
  return overlap > 0;
}

export function collisionOraclePairs(fixture, poseIndex) {
  const pose = fixture.poses[poseIndex];
  assert.ok(pose);
  const pairs = [];
  const bVertices = fixture.b.vertices.map(point => add(point, pose));
  for (const [aIndex, aFace] of fixture.a.faces.entries()) {
    const a = aFace.map(index => fixture.a.vertices[index]);
    for (const [bIndex, bFace] of fixture.b.faces.entries()) {
      const b = bFace.map(index => bVertices[index]);
      if (properTransversePair(a, b)) pairs.push([aIndex, bIndex]);
    }
  }
  return pairs;
}

// CQT1 is the complete, sorted source-face-pair trace expected from either
// native producer. The oracle does not use either library's broad phase.
export function encodeCollisionOracleTrace(fixture) {
  const records = fixture.poses.map((_, index) => collisionOraclePairs(fixture, index));
  const pairCount = records.reduce((sum, pairs) => sum + pairs.length, 0);
  const bytes = Buffer.alloc(8 + 4 * records.length + 8 * pairCount);
  bytes.write('CQT1');
  bytes.writeUInt32LE(records.length, 4);
  let offset = 8;
  for (const pairs of records) {
    bytes.writeUInt32LE(pairs.length, offset); offset += 4;
    for (const [aFace, bFace] of pairs) {
      bytes.writeUInt32LE(aFace, offset); offset += 4;
      bytes.writeUInt32LE(bFace, offset); offset += 4;
    }
  }
  assert.equal(offset, bytes.length);
  return bytes;
}

export function decodeCollisionTrace(bytes, fixture) {
  assert.ok(bytes.length >= 8 && bytes.toString('ascii', 0, 4) === 'CQT1');
  const count = bytes.readUInt32LE(4);
  assert.equal(count, fixture.poses.length);
  let offset = 8;
  const records = [];
  for (let index = 0; index < count; ++index) {
    assert.ok(offset + 4 <= bytes.length, `short pair count at pose ${index}`);
    const pairCount = bytes.readUInt32LE(offset); offset += 4;
    assert.ok(pairCount <= fixture.a.faces.length * fixture.b.faces.length);
    assert.ok(offset + pairCount * 8 <= bytes.length, `short pairs at pose ${index}`);
    const pairs = [];
    let previousA = -1, previousB = -1;
    for (let pair = 0; pair < pairCount; ++pair) {
      const aFace = bytes.readUInt32LE(offset), bFace = bytes.readUInt32LE(offset + 4);
      offset += 8;
      assert.ok(aFace < fixture.a.faces.length && bFace < fixture.b.faces.length);
      assert.ok(aFace > previousA || (aFace === previousA && bFace > previousB),
        `unsorted or repeated pair at pose ${index}`);
      pairs.push([aFace, bFace]);
      previousA = aFace; previousB = bFace;
    }
    records.push(pairs);
  }
  assert.equal(offset, bytes.length, 'trailing collision trace bytes');
  return records;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [output, variant = 'cube', ...extra] = process.argv.slice(2);
  assert.ok(output && extra.length === 0 && ['cube', 'sheet'].includes(variant),
    'usage: node collision-workloads.mjs NEW_FIXTURE.cqp [cube|sheet]');
  const fixture = variant === 'cube' ? frozenCollisionFixture() : frozenSheetCollisionFixture();
  const bytes = encodeCollisionFixture(fixture);
  assert.deepEqual(decodeCollisionFixture(bytes), fixture);
  fs.writeFileSync(output, bytes, { flag: 'wx' });
  console.log(JSON.stringify({ input_sha256: sha256(bytes), bytes: bytes.length,
    poses: 10_021, first_pairs: collisionOraclePairs(decodeCollisionFixture(bytes), 0) }));
}
