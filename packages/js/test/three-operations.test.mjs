import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import * as crater from '@uverse.dev/crater';
import * as ops from '@uverse.dev/crater/three';
import { shapes } from './shapes.mjs';

const material = new THREE.MeshStandardMaterial();
const near = (value, target, tolerance = 1e-4) => assert.ok(Math.abs(value - target) <= tolerance, `${value} is not ${target}`);
const nearVector = (a, b, tolerance = 1e-4) => assert.ok(a.distanceTo(b) <= tolerance, `${a.toArray()} is not ${b.toArray()}`);
const v = (x, y, z) => new THREE.Vector3(x, y, z);

/** A unit box that stands somewhere in a turned and scaled group. */
function standing(scale = [2, 2, 2], geometry = shapes.box()) {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'box';
  mesh.scale.set(...scale);
  mesh.position.set(1, 2, 3);
  const group = new THREE.Group();
  group.rotation.y = Math.PI / 2;
  group.add(mesh);
  // The group turns (1, 2, 3) to (3, 2, -1).
  return mesh;
}
const middle = v(3, 2, -1);

test('every operation of the package has a three.js helper', () => {
  const others = ['CraterError', 'configure', 'ready', 'release'];
  const missing = Object.keys(crater).filter((name) => !others.includes(name) && !(name in ops));
  assert.deepEqual(missing, []);
});

test('rays, points and distances are in world space, also stretched and mirrored', async () => {
  for (const scale of [[2, 2, 2], [2, 4, 2], [-2, 2, 2], [-2, 4, 2]]) {
    const mesh = standing(scale);
    const height = Math.abs(scale[1]) / 2;
    const down = new THREE.Ray(v(3.1, 12, -1.3), v(0, -1, 0));
    const [hit, miss] = await ops.raycast(mesh, [down, new THREE.Ray(v(30, 12, 0), v(0, -1, 0))]);
    assert.equal(miss, null);
    near(hit.distance, 10 - height);
    nearVector(hit.point, v(3.1, 2 + height, -1.3));
    nearVector(hit.normal, v(0, 1, 0));
    assert.equal(hit.object, mesh);
    assert.deepEqual(await ops.raycast(mesh, down, { maxDistance: 9 - height }), [null]);
    const [through] = await ops.raycastAll(mesh, down);
    assert.equal(through.length, 2);
    near(through[1].distance, 10 + height);
    nearVector(through[1].normal, v(0, -1, 0));
    const above = v(3, 2 + height + 0.5, -1);
    const [place] = await ops.closestPoints(mesh, [above]);
    near(place.distance, 0.5);
    nearVector(place.point, v(3, 2 + height, -1));
    assert.deepEqual(await ops.contains(mesh, [above, middle]), [false, true]);
    const [out, inside] = await ops.signedDistances(mesh, [above, middle]);
    near(out, 0.5);
    near(inside, -1);
    const report = await ops.inspect(mesh);
    near(report.volume, 8 * height);
    near(report.max[1], 2 + height);
    const lengths = await ops.geodesicDistances(mesh, [0], { exact: true });
    assert.ok(Math.max(...lengths) >= 2 * height);
  }
});

test('new meshes keep the place, the name and the material', async () => {
  const mesh = standing();
  const made = [
    await ops.remesh(mesh, { edgeLength: 0.4 }), await ops.smooth(mesh), await ops.subdivide(mesh), (await ops.offset(mesh, 0.1)).mesh, await ops.weld(mesh),
    (await ops.orient(mesh)).mesh, await ops.extract(mesh, [0, 1]), (await ops.separate(mesh))[0], await ops.outerShell(mesh), (await ops.volumes(mesh))[0],
    (await ops.deform(mesh, [0, 5], [v(0, 0, 0), v(1, 1, 1)])).mesh,
  ];
  for (const result of made) {
    assert.ok(result.isMesh && result.geometry.attributes.position.count);
    assert.equal(result.name, 'box');
    assert.equal(result.material, material);
    assert.deepEqual([result.position, result.scale], [mesh.position, mesh.scale]);
  }
  const plate = new THREE.Mesh(await ops.shape('plane', { width: 2, depth: 3 }), material);
  const thick = await ops.thicken(plate, 0.1);
  near(Math.abs((await ops.inspect(thick.mesh)).volume), 0.6);
  assert.equal(thick.crossings.length, 0);
  // A handle's target is a place in the world.
  const { mesh: bent } = await ops.deform(mesh, [0, 6], [v(3, 3, 0), v(4, 5, 0)]);
  mesh.parent.add(bent);
  bent.updateWorldMatrix(true, false);
  nearVector(new THREE.Vector3().fromBufferAttribute(bent.geometry.attributes.position, 0).applyMatrix4(bent.matrixWorld), v(3, 3, 0), 1e-3);
});

test('merge keeps places and materials', async () => {
  const mesh = standing();
  const [red, blue] = [new THREE.MeshBasicMaterial(), new THREE.MeshBasicMaterial()];
  const other = new THREE.Mesh(shapes.box(), [red, material, blue, blue, red, red]);
  other.position.set(10, 0, 0);
  const merged = await ops.merge([mesh, other]);
  assert.deepEqual(merged.material, [material, red, blue]);
  mesh.parent.add(merged);
  const report = await ops.inspect(merged);
  near(report.volume, 9);
  near(report.max[0], 10.5);
  assert.equal(merged.geometry.groups.length, 3);
});

test('lines, planes and pairs', async () => {
  const mesh = standing();
  const layers = await ops.slice(mesh, [1.5, 2.5, 9].map((y) => new THREE.Plane(v(0, 1, 0), -y)));
  assert.deepEqual(layers.map((lines) => lines.length), [1, 1, 0]);
  for (const point of layers[0][0].points) near(point.y, 1.5);
  assert.equal(ops.toLineGeometry(layers[0]).attributes.position.count, layers[0][0].points.length * 2);
  await assert.rejects(ops.slice(mesh, [new THREE.Plane(v(0, 1, 0)), new THREE.Plane(v(1, 0, 0))]), /parallel/);
  const ball = new THREE.Mesh(shapes.sphere(), material);
  ball.position.copy(middle).x += 1;
  assert.ok((await ops.collisions(mesh, ball)).length);
  const [circle] = await ops.intersectionLines(mesh, ball);
  for (const point of circle.points) near(point.x, 4);
  assert.equal((await ops.selfCollisions(mesh)).length, 0);
  assert.equal((await ops.selfIntersectionLines(mesh)).length, 0);
  ball.position.x = 20;
  const apart = await ops.distance(mesh, ball);
  assert.ok(!apart.touching && !apart.overlapping);
  nearVector(apart.pointA, v(4, apart.pointA.y, apart.pointA.z));
  near(apart.distance, apart.pointA.distanceTo(apart.pointB));
  const open = new THREE.Mesh(await ops.shape('plane', { width: 2, depth: 3 }), material);
  open.position.y = 7;
  const [rim] = await ops.openEdges(open);
  assert.ok(rim.closed && rim.points.every((point) => Math.abs(point.y - 7) < 1e-6));
  const heights = Array.from({ length: open.geometry.attributes.position.count }, (_, i) => open.geometry.attributes.position.getX(i));
  const [[line]] = await ops.isolines(open, heights, [0.25]);
  for (const point of line.points) nearVector(point, v(0.25, 7, point.z));
  assert.equal((await ops.isobands(open, heights, [-1, 0, 1])).filter(Boolean).length, 2);
  assert.equal((await ops.sharpEdges(mesh)).attributes.position.count, 24);
  const path = await ops.geodesicPath(mesh, 0, 1);
  near(path.points[0].distanceTo(path.points.at(-1)), 2);
});

test('knowledge about the surface', async () => {
  const mesh = standing();
  assert.equal((await ops.components(mesh)).count, 1);
  assert.equal((await ops.segment(mesh)).count, 6);
  const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 48), material);
  ball.scale.setScalar(2);
  const bend = (await ops.curvature(ball)).mean.filter((value) => !Number.isNaN(value)).sort();
  near(Math.abs(bend[bend.length >> 1]), 0.5, 0.02);
  near((await ops.compare(ball, ball)).max, 0, 1e-5);
  const { geometry, faceIndices } = await ops.sampleSurface(ball, 100);
  assert.equal(faceIndices.length, 100);
  near(new THREE.Vector3().fromBufferAttribute(geometry.attributes.position, 7).length(), 2, 0.02);
  assert.equal((await ops.vertexNeighbors(mesh)).offsets.length, 25);
  assert.equal((await ops.faceNormals(mesh)).length, 36);
  await ops.vertexNormals(mesh);
  near(Math.abs(mesh.geometry.attributes.normal.getX(0)), 1 / Math.sqrt(3), 0.3);
});

test('align finds the movement, moveBy applies it', async () => {
  const target = standing([2, 3, 4], new THREE.TorusKnotGeometry(0.7, 0.2, 120, 16));
  const source = target.clone();
  source.position.x += 0.05;
  source.rotation.z = 0.03;
  target.parent.add(source);
  const before = await ops.compare(source, target, { detail: 1 });
  const { matrix } = await ops.align(source, target);
  ops.moveBy(source, matrix);
  const after = await ops.compare(source, target, { detail: 1 });
  assert.ok(before.max > 0.05 && after.max < 1e-3, `${before.max} to ${after.max}`);
});

test('moving vertices keep what was prepared, and change the answers', async () => {
  const mesh = new THREE.Mesh(shapes.sphere(), material);
  const ray = new THREE.Ray(v(0.01, 10, 0.02), v(0, -1, 0));
  const [first] = await ops.raycast(mesh, ray);
  const { position } = mesh.geometry.attributes;
  for (const height of [2, 3]) {
    for (let i = 0; i < position.count; i++) position.setY(i, position.getY(i) + 1);
    position.needsUpdate = true;
    await ops.moveVertices(mesh);
    const [hit] = await ops.raycast(mesh, ray);
    near(first.distance - hit.distance, height - 1);
  }
});

test('geometries from other things', async () => {
  const mesh = standing();
  const hull = new THREE.Mesh(await ops.convexHull(mesh));
  near((await ops.inspect(new THREE.Mesh(hull.geometry))).max[0], 4);
  const box = await ops.orientedBox(mesh);
  nearVector(box.center, middle);
  assert.deepEqual(box.size.toArray().map((value) => Math.round(value * 1e4) / 1e4), [2, 2, 2]);
  const same = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
  same.applyMatrix4((await ops.orientedBox(standing([1, 2, 3]), { tight: true })).matrix);
  const [a, b] = [await ops.inspect(same), await ops.inspect(standing([1, 2, 3]))];
  for (const key of ['min', 'max']) a[key].forEach((value, i) => near(value, b[key][i], 1e-3));
  const sum = await ops.minkowskiSum(mesh, [v(0, 0, 0), v(1, 0, 0)]);
  near((await ops.inspect(new THREE.Mesh(sum))).max[0], 5);
  await ops.minkowskiDifference(mesh, mesh);
  const field = await ops.distanceField(mesh, { size: [24, 24, 24], padding: 0.5 });
  near((await ops.inspect(new THREE.Mesh(await ops.levelSet(field)))).max[0], 4, 0.02);
  const outline = new THREE.Shape([[0, 0], [4, 0], [4, 4], [0, 4]].map(([x, y]) => new THREE.Vector2(x, y)));
  outline.holes.push(new THREE.Path().absarc(2, 2, 1));
  const flat = await ops.inspect(new THREE.Mesh(await ops.triangulate(outline, { minAngle: 20 })));
  near(flat.area, 16 - Math.PI, 0.15);
  const corners = await ops.convexHull2d([[0, 0], [1, 0], [0.5, 0.2], [1, 1], [0, 1]].map(([x, y]) => new THREE.Vector2(x, y)));
  assert.equal(corners.length, 4);
});

test('point clouds and files', async () => {
  const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 48), material);
  ball.position.x = 5;
  const { geometry } = await ops.sampleSurface(ball, 4000);
  const scan = new THREE.Points(geometry);
  const cloud = await ops.estimateNormals(scan, { awayFrom: v(5, 0, 0) });
  const surface = new THREE.Mesh(await ops.reconstruct(cloud, 32));
  near(Math.abs((await ops.inspect(surface)).volume), (4 / 3) * Math.PI, 0.3);
  const [[nearest]] = await ops.pointNeighbors(scan, [v(20, 0, 0)]);
  near(nearest.distance, 14, 0.02);
  assert.ok((await ops.downsample(scan, 0.5)).attributes.position.count < 200);
  assert.equal((await ops.uniquePoints([v(0, 0, 0), v(1, 0, 0), v(0, 0, 0)])).attributes.position.count, 2);
  const far = Float32Array.from([...geometry.attributes.position.array, 50, 0, 0]);
  assert.ok((await ops.outliers(far)).includes(4000));
  const again = new THREE.Mesh(await ops.readMesh(await ops.writeMesh(ball, 'stl')));
  near((await ops.inspect(again)).max[0], 6, 1e-3);
});
