/** Every operation beyond Booleans, repair and rays, against answers that can be worked out by hand. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { BoxGeometry, Matrix4, SphereGeometry, TorusGeometry } from 'three';
import { load } from '../dist/sync.js';
import { toMeshData } from '../dist/three.js';

const crater = await load();
const near = (actual, expected, tolerance = 1e-5) => assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)), `${actual} is not ${expected}`);
const at = (mesh, x, y = 0, z = 0) => ({ mesh, matrix: new Matrix4().makeTranslation(x, y, z).toArray() });
const closed = (mesh) => {
  const report = crater.inspect(mesh);
  assert.ok(report.closed, JSON.stringify(report));
  return report;
};
const lengths = (values) => Array.from({ length: values.length / 3 }, (_, i) => Math.hypot(...values.subarray(i * 3, i * 3 + 3)));
const box = toMeshData(new BoxGeometry(1, 1, 1));
const ball = toMeshData(new SphereGeometry(1, 48, 24));
const ring = toMeshData(new TorusGeometry(1, 0.3, 24, 64));
const grid = (n, value) => {
  const values = new Float32Array(n ** 3);
  const c = (i) => (i / (n - 1)) * 4 - 2;
  for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) values[x + n * (y + n * z)] = value(c(x), c(y), c(z));
  return { values, size: [n, n, n], min: [-2, -2, -2], max: [2, 2, 2] };
};

test('shapes are closed, face outwards and have the right size', () => {
  const volume = (kind, options) => closed(crater.shape(kind, options)).volume;
  near(volume('box', { width: 2, height: 3, depth: 4 }), 24);
  near(volume('sphere', { segments: 128, rings: 64 }), (4 / 3) * Math.PI, 0.005);
  near(volume('cylinder', { segments: 256, height: 2 }), 2 * Math.PI, 0.001);
  near(volume('cone', { segments: 256, height: 3 }), Math.PI, 0.001);
  near(volume('cone', { segments: 256, height: 3, topRadius: 1 }), 3 * Math.PI, 0.001);
  near(volume('capsule', { segments: 128, rings: 32 }), (7 / 3) * Math.PI, 0.005);
  near(volume('torus', { segments: 256, tubeSegments: 128, tube: 0.5 }), 2 * Math.PI ** 2 * 0.25, 0.005);
  near(volume('tube', { path: [0, 0, 0, 0, 0, 2], segments: 128 }), 2 * Math.PI, 0.002);
  near(volume('extrude', { outline: [0, 0, 2, 0, 2, 1, 0, 1], height: 3 }), 6);
  near(volume('revolve', { profile: [1, 0, 1, 2], segments: 256 }), 2 * Math.PI, 0.001);
  assert.equal(crater.inspect(crater.shape('plane', { width: 2, depth: 3, segments: 4 })).area, 6);
  for (const kind of ['box', 'cylinder', 'cone', 'capsule', 'torus', 'plane']) {
    const mesh = crater.shape(kind);
    assert.equal(mesh.normals.length, mesh.positions.length);
    assert.equal(mesh.uvs.length / 2, mesh.positions.length / 3);
  }
});

test('remesh makes even triangles and keeps sharp edges, UVs and normals', () => {
  const mesh = crater.remesh(box, { edgeLength: 0.1 });
  const report = closed(mesh);
  near(report.volume, 1, 1e-4);
  assert.ok(report.triangles > 1000 && mesh.uvs && mesh.normals);
  const plain = crater.remesh({ positions: ball.positions, indices: ball.indices }, { edgeLength: 0.1 });
  near(closed(plain).volume, closed(ball).volume, 0.01);
});

test('smooth takes noise out and keeps the size when asked', () => {
  let seed = 1;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
  const base = crater.remesh({ positions: ball.positions, indices: ball.indices }, { edgeLength: 0.08 });
  const rough = { ...base, positions: base.positions.map((v) => v + random() * 0.03) };
  const spread = (mesh) => {
    const r = lengths(mesh.positions);
    const mean = r.reduce((a, b) => a + b) / r.length;
    return Math.sqrt(r.reduce((sum, v) => sum + (v - mean) ** 2, 0) / r.length);
  };
  const smooth = crater.smooth(rough);
  assert.ok(spread(smooth) < spread(rough) / 2, `${spread(rough)} ${spread(smooth)}`);
  const kept = closed(smooth).volume / closed(rough).volume;
  const shrunk = closed(crater.smooth(rough, { iterations: 100, keepVolume: false })).volume / closed(rough).volume;
  assert.ok(kept > 0.99 && shrunk < 0.95, `${kept} ${shrunk}`);
  // Seams of a textured mesh stay closed.
  const textured = crater.smooth(ball);
  closed(textured);
  assert.deepEqual(textured.uvs, ball.uvs);
});

test('subdivide', () => {
  const flat = crater.subdivide(box, { levels: 2, smooth: false });
  near(closed(flat).volume, 1);
  assert.equal(flat.indices.length, box.indices.length * 16);
  assert.equal(flat.uvs.length / 2, flat.positions.length / 3);
  const round = crater.subdivide(box, { levels: 3 });
  const { volume } = closed(round);
  assert.ok(volume > 0.3 && volume < 0.8, volume);
  for (const length of lengths(round.normals)) near(length, 1, 1e-3);
});

test('offset, thicken', () => {
  near(closed(crater.offset(ball, 0.5)).volume / closed(ball).volume, 1.5 ** 3, 0.01);
  assert.equal(crater.offset(ball, 0.5).crossings.length, 0);
  // The walls of a U meet.
  const u = crater.shape('extrude', { outline: [0, 0, 5, 0, 5, 3, 4, 3, 4, 1, 1, 1, 1, 3, 0, 3] });
  assert.ok(crater.offset(u, 3).crossings.length > 0);
  for (const side of ['both', 'front', 'back']) near(Math.abs(closed(crater.thicken(crater.shape('plane', { width: 2, depth: 3 }), 0.1, side)).volume), 0.6, 1e-4);
});

test('weld, orient, merge, extract', () => {
  const { positions, indices } = box;
  assert.equal(crater.weld({ positions, indices }).positions.length, 24);
  const turned = { ...box, indices: box.indices.slice() };
  [turned.indices[0], turned.indices[1]] = [turned.indices[1], turned.indices[0]];
  assert.equal(crater.inspect(turned).closed, false);
  const right = crater.orient(turned);
  assert.equal(right.flipped, 1);
  near(closed(right).volume, 1);
  const two = crater.merge([box, at(box, 3)]);
  assert.equal(two.indices.length, 72);
  near(closed(two).volume, 2);
  assert.equal(crater.extract(box, [0, 5]).indices.length, 6);
});

test('separate, components, volumes, outerShell', () => {
  const two = crater.merge([box, at(ball, 5)]);
  const { count, labels } = crater.components(two);
  assert.equal(count, 2);
  assert.equal(labels.filter((label) => label === labels[0]).length, 12);
  const parts = crater.separate(two).map((mesh) => closed(mesh).volume);
  near(parts[0], 1);
  assert.equal(parts.length, 2);
  // Two boxes that overlap in half of their volume.
  const crossed = crater.merge([box, at(box, 0.5, 0.1, 0.1)]);
  near(closed(crater.outerShell(crossed)).volume, 2 - 0.5 * 0.9 * 0.9);
  assert.equal(crater.outerShell(crossed).uvs.length, (crater.outerShell(crossed).positions.length / 3) * 2);
  // One part that cuts itself.
  const eight = crater.shape('tube', { path: [-1, 0, -1, 1, 0.01, 1, 1, 0.01, -1, -1, 0, 1], radius: 0.2, closed: true });
  assert.ok(crater.selfCollisions(eight).length > 0);
  assert.throws(() => crater.outerShell(eight), /cuts through itself/);
  // A room inside a wall.
  const hollow = crater.subtract(box, crater.shape('box', { width: 0.5, height: 0.5, depth: 0.5 }));
  near(closed(crater.outerShell(hollow)).volume, 1);
  const spaces = crater.volumes(hollow).map((mesh) => Math.abs(crater.inspect(mesh).volume)).sort();
  assert.equal(spaces.length, 2);
  near(spaces[0], 0.125);
  near(spaces[1], 0.875);
});

test('deform moves the handles exactly and leaves the others smooth', () => {
  const fine = crater.remesh({ positions: ball.positions, indices: ball.indices }, { edgeLength: 0.15 });
  const y = (v) => fine.positions[v * 3 + 1];
  const all = Array.from({ length: fine.positions.length / 3 }, (_, v) => v);
  const [top, bottom] = [all.reduce((a, b) => (y(b) > y(a) ? b : a)), all.reduce((a, b) => (y(b) < y(a) ? b : a))];
  const place = (v, up) => [fine.positions[v * 3], y(v) + up, fine.positions[v * 3 + 2]];
  const moved = crater.deform(fine, [top, bottom], [...place(top, 1), ...place(bottom, 0)]);
  assert.ok(moved.converged);
  near(moved.positions[top * 3 + 1], y(top) + 1, 1e-6);
  near(moved.positions[bottom * 3 + 1], y(bottom), 1e-6);
  closed(moved);
});

test('segment, sharp edges, open edges', () => {
  assert.equal(crater.segment(box).count, 6);
  assert.equal(crater.segment(ball).count, 1);
  assert.equal(crater.sharpEdges(box).length, 12 * 6);
  assert.equal(crater.openEdges(box).length, 0);
  const [rim, ...rest] = crater.openEdges(crater.shape('plane', { segments: 3 }));
  assert.deepEqual([rim.closed, rim.points.length / 3, rest.length], [true, 12, 0]);
});

test('curvature of a sphere', () => {
  const fine = crater.shape('sphere', { radius: 2, segments: 96, rings: 48 });
  const { mean, gaussian, min, max } = crater.curvature(fine);
  const median = (values) => values.slice().sort()[values.length >> 1];
  near(median(mean), 0.5, 0.02);
  near(median(gaussian), 0.25, 0.02);
  near(median(max), 0.5, 0.05);
  near(median(min), 0.5, 0.05);
});

test('ways along the surface', () => {
  const cube = { positions: box.positions, indices: box.indices };
  const corner = (x, y, z) => Array.from({ length: 24 }, (_, v) => v).find((v) => [x, y, z].every((c, i) => cube.positions[v * 3 + i] === c));
  const [from, to] = [corner(-0.5, -0.5, -0.5), corner(0.5, 0.5, 0.5)];
  // Unfold two sides of the cube.
  near(crater.geodesicDistances(cube, [from], { exact: true })[to], Math.sqrt(5));
  assert.ok(crater.geodesicDistances(cube, [from])[to] < Math.sqrt(5) * 1.1);
  const path = crater.geodesicPath(cube, from, to);
  let length = 0;
  for (let i = 3; i < path.length; i += 3) length += Math.hypot(path[i] - path[i - 3], path[i + 1] - path[i - 2], path[i + 2] - path[i - 1]);
  near(length, Math.sqrt(5));
  const two = crater.merge([cube, at(cube, 3)]);
  assert.equal(crater.geodesicPath(two, 0, 30), null);
  assert.equal(crater.geodesicDistances(two, [0])[30], Infinity);
});

test('two meshes: collisions, lines, distance, comparison', () => {
  assert.equal(crater.collisions(box, at(box, 2)).length, 0);
  assert.ok(crater.collisions(box, at(box, 0.5, 0.5, 0.5)).length > 0);
  assert.equal(crater.intersectionLines(box, at(box, 0.5, 0.5, 0.5)).filter((line) => line.closed).length, 1);
  assert.equal(crater.selfCollisions(box).length, 0);
  const crossed = crater.merge([box, at(box, 0.5, 0.5, 0.5)]);
  assert.ok(crater.selfCollisions(crossed).length > 0);
  assert.equal(crater.selfIntersectionLines(crossed).length, 1);
  const apart = crater.distance(box, at(box, 3));
  near(apart.distance, 2);
  assert.deepEqual([apart.touching, apart.overlapping], [false, false]);
  near(apart.pointA[0], 0.5);
  near(apart.pointB[0], 2.5);
  const inside = crater.distance(ball, crater.shape('sphere', { radius: 0.5 }));
  assert.ok(inside.overlapping && !inside.touching && inside.distance > 0.4);
  // A stretched mesh.
  near(crater.distance(box, { mesh: box, matrix: new Matrix4().makeScale(2, 1, 1).setPosition(3, 0, 0).toArray() }).distance, 1.5);
  const same = crater.compare(box, box);
  near(same.max, 0);
  const wider = crater.compare(ball, crater.offset(ball, 0.1));
  near(wider.mean, 0.1, 0.02);
  assert.ok(wider.max <= wider.maxAtMost);
});

test('align finds the way back', () => {
  const shape = crater.merge([box, at(crater.shape('box', { width: 0.4, height: 0.5, depth: 0.6 }), 0.7, 0.3, 0.1)]);
  const { points } = crater.sampleSurface(shape, 2000);
  for (const [method, scale] of [['planes', 1], ['points', 1], ['scaled', 1.05]]) {
    const move = new Matrix4().makeRotationY(0.08).setPosition(0.04, -0.03, 0.05).scale({ x: scale, y: scale, z: scale });
    const moved = points.slice();
    for (let i = 0; i < moved.length; i += 3) {
      const [x, y, z] = [points[i], points[i + 1], points[i + 2]];
      const m = move.elements;
      for (let k = 0; k < 3; k++) moved[i + k] = m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k];
    }
    const found = crater.align(moved, shape, { method, iterations: 200 });
    const rest = new Matrix4().fromArray(found.matrix).multiply(move).elements;
    new Matrix4().elements.forEach((v, i) => near(rest[i], v, 0.02));
    near(found.scale, 1 / scale, 0.01);
  }
});

test('normals, samples, neighbours, all hits', () => {
  crater.vertexNormals(ball).forEach((v, i) => near(v, ball.positions[i], 0.05));
  const flat = crater.faceNormals(box);
  assert.deepEqual([flat.length, ...lengths(flat)], [36, ...new Array(12).fill(1)]);
  const { points, triangles } = crater.sampleSurface(ball, 5000, 7);
  for (const length of lengths(points)) near(length, 1, 0.01);
  assert.equal(triangles.length, 5000);
  assert.deepEqual(crater.sampleSurface(ball, 100, 7).points, crater.sampleSurface(ball, 100, 7).points);
  // On a plain cube every corner has 3 to 6 neighbours, whichever of its doubles you ask.
  const { offsets, vertices } = crater.vertexNeighbors(box);
  assert.equal(offsets.length, 25);
  for (let v = 0; v < 24; v++) assert.ok(offsets[v + 1] - offsets[v] >= 3);
  assert.ok(vertices.every((v) => v < 24));
  assert.ok(crater.vertexNeighbors(box, { distance: 1.1 }).offsets[1] === 3);
  const hits = crater.raycastAll(ring, [-5, 0.01, 0.02, 1, 0, 0, 0, 9, 0, 1, 0, 0]);
  assert.deepEqual([...hits.offsets], [0, 4, 4]);
  assert.ok(hits.distances.every((d, i) => i === 0 || d > hits.distances[i - 1]));
});

test('moving vertices keeps rays and nearest points right', () => {
  const mesh = { positions: box.positions.slice(), indices: box.indices.slice() };
  const ray = [-5, 0.1, 0.1, 1, 0, 0];
  near(crater.raycast(mesh, ray).distances[0], 4.5);
  crater.moveVertices(mesh, mesh.positions.map((v) => v * 2));
  near(crater.raycast(mesh, ray).distances[0], 4);
  near(crater.closestPoints(mesh, [3, 0, 0]).distances[0], 2);
  near(crater.inspect(mesh).volume, 8);
  mesh.positions.forEach((v, i) => (mesh.positions[i] = v / 4));
  crater.moveVertices(mesh);
  near(crater.raycast(mesh, ray).distances[0], 4.75);
  assert.deepEqual([...crater.contains(mesh, [0.2, 0, 0, 0.3, 0, 0])], [1, 0]);
});

test('distances and fields', () => {
  const found = crater.signedDistances(box, [0, 0, 0, 1.5, 0, 0, 0.4, 0, 0]);
  [-0.5, 1, -0.1].forEach((v, i) => near(found[i], v));
  const field = crater.distanceField(ball, { size: [40, 40, 40] });
  assert.equal(field.values.length, 64000);
  near(field.min[1], -1.2);
  near(closed(crater.levelSet(field)).volume, closed(ball).volume, 0.02);
  near(closed(crater.levelSet(field, 0.1)).volume, closed(ball).volume * 1.1 ** 3, 0.02);
  assert.throws(() => crater.distanceField(crater.shape('plane')), { code: 'open-mesh' });
  assert.ok(crater.distanceField(crater.shape('plane'), { signed: false }).values.every((v) => v >= 0));
  near(closed(crater.levelSet(grid(48, (x, y, z) => Math.hypot(x, y, z) - 1.5))).volume, (4 / 3) * Math.PI * 1.5 ** 3, 0.02);
});

test('isolines and isobands', () => {
  const heights = ball.positions.filter((_, i) => i % 3 === 1);
  const [low, middle] = crater.isolines(ball, heights, [-0.5, 0.05]);
  assert.deepEqual([low.length, middle.length, low[0].closed], [1, 1, true]);
  for (let i = 1; i < low[0].points.length; i += 3) near(low[0].points[i], -0.5, 1e-5);
  const bands = crater.isobands(ball, heights, [-2, -0.5, 0.5, 2]);
  assert.equal(bands.length, 3);
  near(bands.reduce((sum, mesh) => sum + crater.inspect(mesh).area, 0), crater.inspect(ball).area, 1e-4);
});

test('convex shapes', () => {
  const hull = crater.convexHull(crater.merge([box, at(box, 1, 0, 0)]));
  near(closed(hull).volume, 2);
  assert.deepEqual([...crater.convexHull2d([0, 0, 2, 0, 1, 1, 2, 2, 0, 2])].sort(), [0, 1, 3, 4]);
  near(closed(crater.minkowskiSum(box, box)).volume, 8);
  near(closed(crater.minkowskiDifference(box, box)).volume, 8);
  near(closed(crater.minkowskiSum(box, ball)).volume, 1 + 6 + 3 * Math.PI + (4 / 3) * Math.PI, 0.01);
  assert.throws(() => crater.convexHull([0, 0, 0, 1, 1, 1]), { name: 'CraterError' });
  const turned = new BoxGeometry(1, 2, 3).applyMatrix4(new Matrix4().makeRotationZ(0.4).setPosition(5, 6, 7));
  for (const tight of [false, true]) {
    const found = crater.orientedBox(toMeshData(turned), { tight });
    [5, 6, 7].forEach((v, i) => near(found.center[i], v, 1e-4));
    [1, 2, 3].forEach((v, i) => near([...found.size].sort()[i], v, 1e-4));
  }
});

test('triangulate', () => {
  const area = ({ points, indices }) => {
    let sum = 0;
    for (let t = 0; t < indices.length; t += 3) {
      const [a, b, c] = [...indices.subarray(t, t + 3)].map((v) => [points[v * 2], points[v * 2 + 1]]);
      sum += Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
    }
    return sum;
  };
  const outline = [0, 0, 4, 0, 4, 4, 0, 4];
  const hole = [1, 1, 1, 2, 2, 2, 2, 1];
  near(area(crater.triangulate(outline)), 16);
  near(area(crater.triangulate(outline, [hole])), 15);
  const fine = crater.triangulate(outline, [hole], { maxArea: 0.1 });
  near(area(fine), 15);
  assert.ok(fine.indices.length / 3 >= 150);
});

test('point clouds', () => {
  const points = [0, 0, 0, 1, 0, 0, 3, 0, 0];
  const nearest = crater.pointNeighbors(points, [0.9, 0, 0], { count: 2 });
  assert.deepEqual([...nearest.points], [1, 0]);
  near(nearest.distances[1], 0.9);
  assert.deepEqual([...crater.pointNeighbors(points, points, { distance: 1.5 }).offsets], [0, 2, 4, 5]);
  const cloud = crater.sampleSurface(ball, 4000).points;
  const normals = crater.estimateNormals(cloud, { awayFrom: [0, 0, 0] });
  let agree = 0;
  normals.forEach((v, i) => (agree += v * cloud[i]));
  assert.ok(agree / 4000 > 0.98, agree / 4000);
  near(closed(crater.reconstruct(cloud, normals)).volume, (4 / 3) * Math.PI, 0.05);
  const few = crater.downsample(cloud, 0.2);
  assert.ok(few.points.length < cloud.length / 3 && few.indices.length === 4000);
  const doubled = crater.uniquePoints([...points, ...points]);
  assert.deepEqual([doubled.points.length, ...doubled.indices], [9, 0, 1, 2, 0, 1, 2]);
  const stray = [...cloud, 5, 5, 5];
  assert.ok(crater.outliers(stray).includes(4000));
  assert.deepEqual([...crater.outliers(stray, { neighbors: 1, distance: 0.5 })], [4000]);
});
