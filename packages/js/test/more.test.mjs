/** The operations for special cases, against answers that can be worked out by hand. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { BoxGeometry, Matrix4, Quaternion, SphereGeometry, TorusGeometry, Vector3 } from 'three';
import { load } from '../dist/sync.js';
import { toMeshData } from '../dist/three.js';

const crater = await load();
const near = (actual, expected, tolerance = 1e-5) => assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)), `${actual} is not ${expected}`);
const allNear = (actual, expected, tolerance) => {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => near(value, expected[i], tolerance));
};
const at = (mesh, x, y = 0, z = 0) => ({ mesh, matrix: new Matrix4().makeTranslation(x, y, z).toArray() });
const box = toMeshData(new BoxGeometry(1, 1, 1));
const ball = toMeshData(new SphereGeometry(1, 48, 24));
const ring = toMeshData(new TorusGeometry(1, 0.3, 24, 64));
const plane = crater.shape('plane', { width: 2, depth: 2, segments: 4 });
const volume = (mesh) => {
  const report = crater.inspect(mesh);
  assert.ok(report.closed, JSON.stringify(report));
  return report.volume;
};
const length = (points) => {
  let sum = 0;
  for (let i = 3; i < points.length; i += 3) sum += Math.hypot(points[i] - points[i - 3], points[i + 1] - points[i - 2], points[i + 2] - points[i - 1]);
  return sum;
};
const cloud = (count, seed = 1) => {
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
  return Float32Array.from({ length: count * 3 }, (_, i) => random() * [3, 2, 1][i % 3]);
};
const movedBy = (matrix, points) => {
  const [out, v] = [new Float32Array(points.length), new Vector3()];
  for (let i = 0; i < points.length; i += 3) v.fromArray(points, i).applyMatrix4(matrix).toArray(out, i);
  return out;
};

test('booleanChain does several things in a row', () => {
  const steps = [{ operation: 'union', mesh: at(box, 0.5) }, { operation: 'subtract', mesh: at(box, 0, 0.5, 0) }, { operation: 'intersect', mesh: at(box, 0.25) }];
  const chain = crater.booleanChain(box, steps);
  // 0.75 × 0.5 below the middle, and 0.25 × 1 where the second box is not cut.
  near(volume(chain), 0.625, 1e-5);
  assert.equal(chain.operands.length, chain.indices.length / 3);
  assert.deepEqual([...new Set(chain.operands)].sort(), [0, 1, 2, 3]);
  assert.ok(chain.uvs && chain.normals);
  let step = crater.union(box, at(box, 0.5));
  step = crater.subtract(step, at(box, 0, 0.5, 0));
  step = crater.intersect(step, at(box, 0.25));
  near(volume(step), volume(chain));
  // Cut faces look out of the result.
  assert.ok(chain.normals.length === chain.positions.length);
  const flat = crater.faceNormals(chain);
  chain.indices.forEach((v, i) => {
    const t = Math.floor(i / 3);
    assert.ok([0, 1, 2].reduce((sum, k) => sum + flat[t * 3 + k] * chain.normals[v * 3 + k], 0) > 0.99);
  });
  const alone = crater.booleanChain(at(box, 2), []);
  near(crater.inspect(alone).max[0], 2.5);
  assert.throws(() => crater.booleanChain(box, [{ operation: 'union', mesh: plane }]), { code: 'open-mesh' });
  assert.throws(() => crater.booleanChain(box, [{ operation: 'glue', mesh: box }]), /operation/);
  // Curved shapes in general position.
  const round = crater.booleanChain(ball, [{ operation: 'subtract', mesh: at(ring, 0.51, 0.13, 0.07) }, { operation: 'union', mesh: at(box, 0.91, 0.17, 0.23) }]);
  let same = crater.subtract(ball, at(ring, 0.51, 0.13, 0.07));
  same = crater.union(same, at(box, 0.91, 0.17, 0.23));
  near(volume(round), volume(same), 1e-4);
});

test('a sheet cuts a solid in two', () => {
  const sheet = crater.shape('plane', { width: 4, depth: 4, segments: 1 });
  const up = crater.faceNormals(sheet);
  const matrix = new Matrix4().makeTranslation(0.013, 0.2, 0.017).toArray();
  const below = up[1] > 0 ? 0.7 : 0.3;
  assert.throws(() => crater.subtract(box, { mesh: sheet, matrix }), { code: 'open-mesh' });
  near(volume(crater.intersect(box, { mesh: sheet, matrix }, { sheets: 'others' })), below, 1e-5);
  near(volume(crater.subtract(box, { mesh: sheet, matrix }, { sheets: 'others' })), 1 - below, 1e-5);
  near(volume(crater.booleanChain(box, [{ operation: 'subtract', mesh: { mesh: sheet, matrix }, sheet: true }])), 1 - below, 1e-5);
  near(volume(crater.booleanChain(box, [{ operation: 'subtract', mesh: { mesh: sheet, matrix }, sheet: true }, { operation: 'intersect', mesh: at(box, 0.5) }])), (1 - below) / 2, 1e-5);
  near(volume(crater.intersect({ mesh: sheet, matrix }, box, { sheets: 'first' })), below, 1e-5);
  // A sheet has a back and a front.
  assert.deepEqual([...crater.contains(sheet, [0.1, 0.5, 0.2, 0.1, -0.5, 0.2], { sheet: true })], up[1] > 0 ? [0, 1] : [1, 0]);
  allNear([...crater.signedDistances(sheet, [0.1, 0.5, 0.2, 0.1, -0.5, 0.2], { sheet: true })], up[1] > 0 ? [0.5, -0.5] : [-0.5, 0.5]);
});

test('fieldBoolean comes near the exact one', () => {
  const [a, b] = [ball, at(ball, 0.8)];
  for (const operation of ['union', 'subtract', 'intersect']) near(volume(crater.fieldBoolean(operation, a, b, { resolution: 96 })), volume(crater[operation](a, b)), 0.02);
  const error = (resolution) => Math.abs(volume(crater.fieldBoolean('union', a, b, { resolution })) - volume(crater.union(a, b)));
  assert.ok(error(128) < error(16));
  assert.throws(() => crater.fieldBoolean('union', a, b, { resolution: 4 }), /8 to 512/);
  assert.throws(() => crater.fieldBoolean('union', plane, b), { code: 'open-mesh' });
});

test('flip turns the inside out', () => {
  const turned = crater.flip(box);
  allNear([...crater.faceNormals(turned)], [...crater.faceNormals(box)].map((v) => -v));
  allNear([...turned.normals], [...box.normals].map((v) => -v));
  assert.deepEqual([...turned.uvs], [...box.uvs]);
  assert.equal(crater.orient(turned).flipped, 12);
  allNear([...crater.faceNormals(crater.flip(turned))], [...crater.faceNormals(box)]);
});

test('segmentFrom grows regions from start triangles', () => {
  const { labels } = crater.segmentFrom(box, [0, 4], { labels: [7, 9] });
  assert.equal(labels.filter((label) => label === 7).length, 2);
  assert.equal(labels.filter((label) => label === 9).length, 2);
  assert.equal(labels.filter((label) => label === -1).length, 8);
  assert.equal(labels[0], 7);
  assert.equal(labels[4], 9);
  const rest = crater.segmentFrom(box, [0], { rest: true });
  assert.equal(rest.count, 6);
  assert.ok(rest.labels.every((label) => label >= 0));
  // Without an edge in between, both share the ball.
  const both = crater.segmentFrom(ball, [0, ball.indices.length / 3 - 1], { angle: 60 });
  const first = both.labels.filter((label) => label === 0).length;
  assert.ok(Math.abs(first / both.labels.length - 0.5) < 0.1, `${first} of ${both.labels.length}`);
  assert.throws(() => crater.segmentFrom(box, [99]));
});

test('curvatureDirections follow a cylinder', () => {
  const tube = crater.subdivide(crater.shape('cylinder', { height: 4, segments: 48 }), { levels: 2, smooth: false });
  const { min, max } = crater.curvatureDirections(tube, { rings: 2 });
  let seen = 0;
  for (let v = 0; v < tube.positions.length / 3; v++) {
    const [x, y, z] = tube.positions.subarray(v * 3, v * 3 + 3);
    if (Math.abs(y) > 1 || Math.hypot(x, z) < 0.98) continue;
    // The inside of a flat facet has no direction.
    if (Number.isNaN(min[v * 3])) continue;
    seen++;
    assert.ok(Math.abs(min[v * 3 + 1]) > 0.99, `${min.subarray(v * 3, v * 3 + 3)}`);
    assert.ok(Math.abs(max[v * 3 + 1]) < 0.1);
  }
  assert.ok(seen > 50);
});

test('nearestSources divides the surface', () => {
  const [top, bottom] = [0, ball.positions.length / 3 - 1];
  const found = crater.nearestSources(ball, [top, bottom]);
  found.forEach((source, v) => {
    const y = ball.positions[v * 3 + 1];
    if (Math.abs(y) > 0.1) assert.equal(source, y > 0 ? 0 : 1);
  });
  const two = crater.merge([box, at(box, 3)]);
  assert.deepEqual([...crater.nearestSources(two, [0])], Array.from({ length: 48 }, (_, i) => (i < 24 ? 0 : -1)));
});

test('intersectionNetwork joins the lines of many meshes', () => {
  const net = crater.intersectionNetwork([ball, at(ball, 1), at(ball, 0.5, 0.8)]);
  assert.ok(net.lines.length >= 6, String(net.lines.length));
  assert.equal(net.corners.length, 6);
  const pairs = new Set(net.lines.map(({ meshes }) => [...meshes].join()));
  assert.deepEqual([...pairs].sort(), ['0,1', '0,2', '1,2']);
  // Two balls at a distance of 1 meet in a circle with a radius of √3 / 2.
  near(net.lines.filter(({ meshes }) => [...meshes].join() === '0,1').reduce((sum, line) => sum + length(line.points), 0), Math.PI * Math.sqrt(3), 0.01);
});

test('imprint cuts lines into both meshes and removes nothing', () => {
  const [a, b] = crater.imprint(box, at(box, 0.5, 0.25, 0.125));
  for (const mesh of [a, b]) {
    const report = crater.inspect(mesh);
    near(report.volume, 1);
    near(report.area, 6);
    assert.ok(report.triangles > 12 && mesh.uvs);
    assert.equal(mesh.sources.length, report.triangles);
    assert.ok(mesh.sources.every((t) => t < 12));
    assert.ok(mesh.edges.length && mesh.edges.length % 6 === 0);
  }
  near(crater.inspect(b).min[0], 0);
  const [, corner] = [0, crater.intersectionLines(box, at(box, 0.5, 0.25, 0.125))];
  const whole = corner.reduce((sum, line) => sum + length(line.points) + (line.closed ? length(Float64Array.of(...line.points.slice(-3), ...line.points.slice(0, 3))) : 0), 0);
  const cut = Array.from({ length: a.edges.length / 6 }, (_, i) => length(a.edges.subarray(i * 6, i * 6 + 6))).reduce((x, y) => x + y);
  near(cut, whole);
});

test('imprint and intersectionNetwork also work for shapes that are lined up', () => {
  const round = crater.shape('sphere', { segments: 16, rings: 8 });
  for (const mesh of [box, round, ring]) {
    const { area } = crater.inspect(mesh);
    for (const place of [[0, 0, 0], [0.5, 0, 0], [0.25, 0.25, 0], [1, 0, 0], [1, 1, 0], [0.25, 0.25, 0.25], [0, 0.5, 0.75]]) {
      for (const part of crater.imprint(mesh, at(mesh, ...place))) near(crater.inspect(part).area, area, 1e-4);
      assert.ok(crater.intersectionNetwork([mesh, at(mesh, ...place), at(mesh, 0.25, 0, 0.5)]).lines.length);
    }
  }
  const mirrored = { mesh: ball, matrix: new Matrix4().makeScale(-1, 2, 1).setPosition(0.5, 0, 0).toArray() };
  near(volume(crater.imprint(ball, mirrored)[1]), 2 * volume(ball), 1e-4);
});

test('selfImprint makes every crossing an edge', () => {
  const two = crater.merge([box, at(box, 0.5, 0.25, 0.125)]);
  assert.ok(crater.selfCollisions(two).length);
  const cut = crater.selfImprint(two);
  assert.equal(crater.selfCollisions(cut).length, 0);
  near(crater.inspect(cut).area, 12);
  assert.equal(cut.sources.length, cut.indices.length / 3);
});

test('alignPoints finds a cloud again', () => {
  const [target, matrix] = [cloud(800), new Matrix4().makeRotationFromQuaternion(new Quaternion().setFromAxisAngle(new Vector3(1, 2, 3).normalize(), 0.6)).setPosition(4, 1, -2)];
  const source = movedBy(matrix.clone().invert(), target);
  for (const [options, tolerance] of [[{}, 0.02], [{ method: 'boxes' }, 0.02], [{ method: 'soft', start: matrix.clone().multiply(new Matrix4().makeTranslation(0.03, 0.02, 0)).toArray() }, 0.02]]) {
    const found = crater.alignPoints(source, target, options);
    allNear([...found.matrix], matrix.toArray(), tolerance);
    near(found.scale, 1);
  }
  const small = source.map((v) => v / 2);
  near(crater.alignPoints(small, target, { scale: true }).scale, 2, 0.01);
  assert.throws(() => crater.alignPoints(source, target, { method: 'boxes', neighbors: 3 }), /neighbors/);
  assert.throws(() => crater.alignPoints(source, target, { method: 'soft', scale: true }), /scale/);
  assert.throws(() => crater.alignPoints(source, target, { method: 'magic' }), /method/);
});

test('fitPoints brings pairs together', () => {
  const points = cloud(20);
  const matrix = new Matrix4().makeRotationY(1).scale(new Vector3(3, 3, 3)).setPosition(1, 2, 3);
  const target = movedBy(matrix, points);
  const found = crater.fitPoints(points, target, { scale: true });
  allNear([...found.matrix], matrix.toArray(), 1e-4);
  near(found.scale, 3);
  near(found.rms, 0, 1e-4);
  const spoiled = target.slice();
  spoiled[0] += 50;
  const weights = Float32Array.from({ length: 20 }, (_, i) => (i ? 1 : 0));
  allNear([...crater.fitPoints(points, spoiled, { scale: true, weights }).matrix], matrix.toArray(), 1e-4);
  assert.ok(crater.fitPoints(points, spoiled, { scale: true }).rms > 1);
  const mirrored = points.map((v, i) => (i % 3 ? v : -v));
  assert.throws(() => crater.fitPoints(points, mirrored));
  assert.ok(new Matrix4().fromArray(crater.fitPoints(points, mirrored, { allowMirrored: true }).matrix).determinant() > 0);
});

test('featureLines and their patches', () => {
  const sharp = crater.featureLines(box);
  assert.equal(sharp.lines.length, 12);
  assert.equal(sharp.corners.length, 24);
  assert.equal(sharp.patches.count, 6);
  near(sharp.lines.reduce((sum, line) => sum + length(line.points), 0), 12);
  assert.equal(crater.featureLines(box, { angle: 100 }).lines.length, 0);
  const materials = Uint32Array.from({ length: 12 }, (_, t) => (t < 2 ? 1 : 0));
  const border = crater.featureLines({ ...box, materials }, { kind: 'materials' });
  assert.equal(border.patches.count, 2);
  const around = border.lines.reduce((sum, { points, closed }) => sum + length(points) + (closed ? length(Float64Array.of(...points.slice(-3), ...points.slice(0, 3))) : 0), 0);
  near(around, 4);
  assert.equal(crater.featureLines(box, { kind: 'uvs' }).patches.count, 6);
  assert.equal(crater.featureLines(box, { kind: 'normals' }).patches.count, 6);
  assert.throws(() => crater.featureLines({ positions: box.positions, indices: box.indices }, { kind: 'uvs' }), /uvs/i);
  assert.throws(() => crater.featureLines(box, { kind: 'colours' }));
});

test('edges and triangleNeighbors', () => {
  const lines = crater.edges(box);
  assert.equal(lines.length, 18 * 6);
  near(Array.from({ length: 18 }, (_, i) => length(lines.subarray(i * 6, i * 6 + 6))).reduce((a, b) => a + b), 12 + 6 * Math.SQRT2);
  const next = crater.triangleNeighbors(box);
  assert.equal(next.length, 36);
  next.forEach((other, i) => {
    assert.ok(other >= 0 && other < 12);
    assert.ok(next.subarray(other * 3, other * 3 + 3).includes(Math.floor(i / 3)));
  });
  assert.equal(crater.triangleNeighbors(plane).filter((t) => t < 0).length, 16);
});

test('measure', () => {
  const found = crater.measure({ positions: at(box, 0).mesh.positions.map((v, i) => v + (i % 3 ? 0 : 2)), indices: box.indices });
  allNear([...found.centerOfMass], [2, 0, 0]);
  allNear([...found.vertexCenter], [2, 0, 0]);
  assert.deepEqual([found.vertices, found.edges, found.parts, found.rims, found.tunnels, found.pinchedVertices, found.doubleTriangles.length], [8, 18, 1, 0, 0, 0, 0]);
  near(found.shortestEdge, 1);
  near(found.longestEdge, Math.SQRT2);
  near(found.edgeLength, 12 + 6 * Math.SQRT2);
  near(found.averageEdge, (12 + 6 * Math.SQRT2) / 18);
  near(found.smallestTriangle, 0.5);
  near(found.largestTriangle, 0.5);
  const spread = found.vertexCovariance;
  assert.ok(spread[0] > 0 && Math.abs(spread[1]) < 1e-9);
  near(spread[0], spread[4]);
  assert.equal(crater.measure(ring).tunnels, 1);
  const open = crater.measure(plane);
  assert.deepEqual([open.centerOfMass, open.rims], [null, 1]);
  const twice = crater.measure({ positions: box.positions, indices: Uint32Array.of(...box.indices, ...box.indices.subarray(0, 3)) });
  assert.deepEqual([...twice.doubleTriangles], [0, 12]);
  // Two boxes that share one corner.
  assert.equal(crater.measure(crater.merge([box, at(box, 1, 1, 1)])).pinchedVertices, 1);
});

test('windingNumbers count overlapping parts', () => {
  const two = crater.merge([box, at(box, 0.5)]);
  assert.deepEqual([...crater.windingNumbers(two, [0.25, 0.1, 0.05, -0.3, 0.1, 0.05, 5, 0, 0])], [2, 1, 0]);
  assert.deepEqual([...crater.windingNumbers(crater.flip(box), [0.1, 0.2, 0.05])], [-1]);
});

test('triangulatePoints', () => {
  const triangles = crater.triangulatePoints([0, 0, 1, 0, 1, 1, 0, 1, 0.5, 0.4]);
  assert.equal(triangles.length, 12);
  const area = (a, b, c) => ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
  const places = [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.4]];
  const areas = Array.from({ length: 4 }, (_, t) => area(...[...triangles.subarray(t * 3, t * 3 + 3)].map((i) => places[i])));
  assert.ok(areas.every((value) => value > 0));
  near(areas.reduce((a, b) => a + b), 1);
  // A point that comes twice goes by its first number.
  assert.ok(!crater.triangulatePoints([0, 0, 1, 0, 0, 1, 1, 0]).includes(3));
});

test('fromPolygons', () => {
  const points = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1];
  const cube = { points, sizes: [4, 4, 4, 4, 4, 4], corners: [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7] };
  const mesh = crater.fromPolygons(cube);
  near(volume(mesh), 1);
  assert.deepEqual([...mesh.faces], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
  assert.deepEqual([[...mesh.origin], mesh.scale], [[0, 0, 0], 1]);
  // Far away, 32-bit numbers would lose the shape.
  const far = { ...cube, points: points.map((v) => v + 1e9) };
  const near0 = crater.fromPolygons(far, { recenter: true });
  near(volume(near0) * near0.scale ** 3, 1);
  near(near0.origin[0] + near0.positions[0] * near0.scale, 1e9, 1e-12);
  // An arrowhead has a dent.
  const arrow = { points: [0, 0, 0, 2, 1, 0, 0, 2, 0, 1, 1, 0], sizes: [4], corners: [0, 1, 2, 3] };
  near(crater.inspect(crater.fromPolygons(arrow)).area, 1);
  const bent = { points: [0, 0, 0, 1, 0, 0, 1, 1, 0.1, 0, 1, 0], sizes: [4], corners: [0, 1, 2, 3] };
  assert.equal(crater.fromPolygons(bent).indices.length, 6);
  assert.throws(() => crater.fromPolygons(bent, { bent: false }));
  assert.equal(crater.fromPolygons({ ...cube }, { method: 'fan' }).indices.length, 36);
  assert.throws(() => crater.fromPolygons(cube, { method: 'magic' }));
});

test('comparePoints and measurePoints', () => {
  const a = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
  const b = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 3];
  const found = crater.comparePoints(a, b);
  near(found.max, 2);
  near(found.rmsAToB, 0.5);
  near(found.rmsBToA, 1);
  assert.deepEqual([found.usedA, found.usedB], [4, 4]);
  near(crater.comparePoints(a, b, { share: 0.75 }).max, 0);
  assert.deepEqual([crater.comparePoints(a, b, { maxDistance: 1.5 }).usedB], [3]);
  const report = crater.measurePoints([0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 4, 0]);
  assert.deepEqual([report.points, report.places], [4, 3]);
  allNear([...report.center], [1, 1, 0]);
  allNear([...report.min, ...report.max], [0, 0, 0, 2, 4, 0]);
  allNear([...report.covariance], [1, -1, 0, -1, 3, 0, 0, 0, 0]);
});
