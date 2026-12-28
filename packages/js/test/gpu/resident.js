/** Results that stay on the GPU: `read` has to give what the CPU gives, and `uploaded` has to say where they were made. */
import * as crater from '@uverse.dev/crater';
import { toMeshData } from '@uverse.dev/crater/three';
import * as THREE from 'three/webgpu';
import { shapes } from '../shapes.mjs';
import { difference, numbers, refused, spread } from './meshes.js';
import { largest, mostly, move, samePartition, sameRows, sameSolid } from './operations.js';

const plain = ({ positions, indices }) => ({ positions, indices });
/** One triangle after another, in any order and with any vertex numbers. */
const corners = ({ positions, indices }) => {
  const rows = [];
  for (let t = 0; t < indices.length; t += 3) {
    const points = [0, 1, 2].map((k) => Array.from(positions.subarray(indices[t + k] * 3, indices[t + k] * 3 + 3), (v) => Math.round(v * 1e4)));
    const first = [0, 1, 2].sort((a, b) => points[a].join().localeCompare(points[b].join()))[0];
    rows.push([0, 1, 2].flatMap((k) => points[(first + k) % 3]));
  }
  return Int32Array.from(rows.sort((a, b) => a.findIndex((v, i) => v !== b[i]) < 0 ? 0 : a[a.findIndex((v, i) => v !== b[i])] - b[a.findIndex((v, i) => v !== b[i])]).flat());
};
const sameTriangles = (got, want) => difference(corners(got), corners(want), 0) && 'other triangles';
const both = (same) => async (got, want, tolerance) => {
  for (const side of ['front', 'back']) {
    if (!got[side] !== !want[side]) return `${side} is ${got[side] ? 'there' : 'missing'}`;
    const wrong = want[side] && (await same(got[side], want[side], tolerance));
    if (wrong) return `${side}: ${wrong}`;
  }
  return '';
};
const poses = (got, want, tolerance) => difference(got.matrix, want.matrix, tolerance) || difference(got.scale, want.scale, tolerance);

export async function compareResident(gpu, problems) {
  const random = numbers(23);
  const [box, sphere, knot] = ['box', 'sphere', 'knot'].map((name) => toMeshData(shapes[name]()));
  const plane = await crater.shape('plane', { width: 2, depth: 2, segments: 12 });
  const full = { ...knot, colors: Float32Array.from({ length: (knot.positions.length / 3) * 4 }, (_, i) => (i % 7) / 7), materials: Uint32Array.from({ length: knot.indices.length / 3 }, (_, t) => t % 3) };
  const large = plain(toMeshData(new THREE.TorusKnotGeometry(0.75, 0.24, 500, 50)));
  const joined = await crater.weld(large);
  const cloud = spread(5000, 2, random);
  const scan = (await crater.sampleSurface(sphere, 4000)).points;
  const all = [];
  /** `where` is 'gpu', 'cpu' for a result that was uploaded, or 'any' where that depends on the numbers. */
  const add = (what, where, onGpu, onCpu, tolerance = 0, same = difference) => all.push({ what, where, onGpu, onCpu, tolerance, same });
  const each = (name, mesh, where, what, args, ...rest) => add(`${what}, ${name}`, where, async () => { const own = gpu.mesh(mesh); try { return await own.resident[what](...args); } finally { own.dispose(); } }, () => crater[what](mesh, ...args), ...rest);

  for (const [name, mesh] of Object.entries({ box, sphere, knot: full, 'plain knot': large, plane })) {
    const size = largest(mesh);
    const bare = !mesh.normals;
    const op = (...rest) => each(name, mesh, ...rest);
    const cut = { point: [0.01, 0.02, 0.013], normal: [0.3, 1, 0.2] };
    op('gpu', 'weld', []);
    op('gpu', 'subdivide', [], 1e-4);
    op('gpu', 'subdivide', [{ levels: 2, smooth: false }], 1e-5);
    op('cpu', 'subdivide', [{ levels: 0 }], 1e-5);
    op(bare ? 'gpu' : 'cpu', 'simplify', [{ ratio: 0.4 }], bare ? 2e-2 : 1e-3, async (got, want, tolerance) => {
      const [a, b] = [await crater.inspect(got), await crater.inspect(want)];
      return Math.abs(a.triangles - b.triangles) > 0.02 * b.triangles ? `${a.triangles} triangles, not ${b.triangles}` : difference([a.area, a.size], [b.area, b.size], tolerance);
    });
    op(bare ? 'any' : 'cpu', 'split', [cut, { cap: false }], 1e-5, both(bare ? sameTriangles : difference));
    if (mesh !== plane) op('cpu', 'split', [cut], 1e-5, both(difference));
    op('cpu', 'slice', [cut], 1e-6);
    op('any', 'offset', [0.01 * size], 1e-6);
    op('gpu', 'separate', [], 1e-6);
    op('gpu', 'nearestSources', [[0, 7, 20]]);
    op('gpu', 'segmentFrom', [[0, 9], { angle: 30 }]);
    op('gpu', 'segmentFrom', [[0, 9], { angle: 30, labels: [4, 2] }]);
    op('cpu', 'segmentFrom', [[0, 9], { angle: 30, rest: true }], 0, samePartition);
    op('gpu', 'edges', [], 0, sameRows(6));
    op('gpu', 'triangleNeighbors', []);
    op('cpu', 'openEdges', []);
    op(mesh === large ? 'cpu' : 'any', 'vertexNeighbors', [{ rings: 2 }]);
    op('cpu', 'vertexNeighbors', [{ distance: 0.06 * size }]);
    op('gpu', 'inspect', [], 1e-5);
    if (mesh !== plane) op('cpu', 'repair', [], 1e-5);
    op('cpu', 'geodesicPath', [0, mesh.positions.length / 3 - 1, { exact: false }], 1e-4);
    if (name !== 'plain knot') op('any', 'deform', [[0, Math.floor(mesh.positions.length / 6)], [0, 1].flatMap((i) => { const v = i * Math.floor(mesh.positions.length / 6); return [0, 1, 2].map((c) => mesh.positions[v * 3 + c] + (i && c === 1 ? 0.2 * size : 0)); })], 2e-3);
    const flipped = { ...mesh, indices: mesh.indices.slice() };
    for (let t = 0; t < 12 && t * 3 < mesh.indices.length; t += 5) flipped.indices.set([mesh.indices[t * 3], mesh.indices[t * 3 + 2], mesh.indices[t * 3 + 1]], t * 3);
    each(name, flipped, 'gpu', 'orient', []);
    add(`ply, ${name}`, bare ? 'gpu' : 'cpu', async () => gpu.mesh(mesh).resident.ply(), () => crater.writeMesh(mesh, 'ply'));
  }
  each('joined knot', joined, 'gpu', 'vertexNeighbors', [{ rings: 2 }]);
  const sheet = await crater.shape('plane', { width: 2, depth: 2, segments: 90 });
  each('large plane', plain(sheet), 'any', 'deform', [[0, 90, 4100], [0, 90, 4100].flatMap((v, i) => [sheet.positions[v * 3], i === 2 ? 0.3 : 0, sheet.positions[v * 3 + 2]])], 5e-3);
  each('plane', plane, 'cpu', 'thicken', [0.1], 1e-6);
  each('sheets', plane, 'gpu', 'subdivide', [{ levels: 3, keepBorders: true }], 1e-4);
  const turned = await crater.merge([{ mesh: knot, matrix: new THREE.Matrix4().makeRotationY(0.03).setPosition(0.01, 0, 0).toArray() }]);
  for (const method of ['planes', 'points', 'scaled']) add(`align by ${method}`, 'gpu', async () => gpu.mesh(knot).resident.align(turned, { method }), () => crater.align(turned, knot, { method }), 5e-3, poses);

  const free = (what, where, args, ...rest) => add(`${what} ${rest[2] ?? args[1]?.keep ?? ''}`, where, () => gpu.resident[what](...args), () => crater[what](...args), ...rest);
  const other = { mesh: sphere, matrix: move(0.3, 0.2, 0.1) };
  for (const [name, mesh] of Object.entries({ box, sphere, knot })) {
    add(`convexHull, ${name}`, 'any', () => gpu.resident.convexHull(mesh), () => crater.convexHull(mesh), 1e-5, sameSolid);
    add(`orientedBox, ${name}`, 'any', () => gpu.resident.orientedBox(mesh), () => crater.orientedBox(mesh), 1e-5);
    add(`compare, ${name}`, 'gpu', () => gpu.resident.compare(mesh, other), () => crater.compare(mesh, other), 1e-4);
    add(`collisions, ${name}`, 'any', () => gpu.resident.collisions(mesh, other), () => crater.collisions(mesh, other), 0, sameRows(2));
  }
  add('convexHull of many points', 'any', () => gpu.resident.convexHull(cloud), () => crater.convexHull(cloud), 1e-5, sameSolid);
  add('orientedBox, tight', 'any', () => gpu.resident.orientedBox(cloud, { tight: true }), () => crater.orientedBox(cloud, { tight: true }), 1e-3, (got, want, tolerance) => difference(got.size[0] * got.size[1] * got.size[2], want.size[0] * want.size[1] * want.size[2], tolerance));
  const [round, long] = [await crater.shape('sphere', { segments: 40, rings: 24 }), await crater.shape('capsule', { segments: 40, rings: 16 })];
  for (const what of ['minkowskiSum', 'minkowskiDifference']) {
    free(what, 'any', [box, sphere], 1e-5, sameSolid);
    free(what, 'any', [plain(round), plain(long)], 1e-5, sameSolid, 'of round shapes');
  }
  const clouds = [spread(90, 2, random), spread(80, 1, random)];
  for (const what of ['minkowskiSum', 'minkowskiDifference']) free(what, 'any', clouds, 1e-5, sameSolid, 'of points');
  // Only clear hits stay on the GPU.
  const tile = (x) => [x - 1, -1, 0, x + 1, -1, 0, x, 1, 0];
  const tiles = { positions: Float32Array.from([...tile(0), ...tile(0.2)]), indices: Uint32Array.of(0, 1, 2, 3, 4, 5) };
  const blade = { positions: Float32Array.of(-0.3, -0.3, -0.5, 0.45, -0.25, 0.5, -0.3, 0.3, 0.5), indices: Uint32Array.of(0, 1, 2) };
  add('collisions, clear', 'gpu', () => gpu.resident.collisions(tiles, blade), () => crater.collisions(tiles, blade), 0, sameRows(2));
  add('collisions, large', 'any', () => gpu.resident.collisions(large, { mesh: large, matrix: move(0.1, 0.1, 0.05) }), () => crater.collisions(large, { mesh: large, matrix: move(0.1, 0.1, 0.05) }), 0, sameRows(2));
  for (const operation of ['union', 'subtract', 'intersect']) {
    for (const resolution of [40, 90]) add(`fieldBoolean ${operation} ${resolution}`, 'gpu', () => gpu.resident.fieldBoolean(operation, box, other, { resolution }), () => crater.fieldBoolean(operation, box, other, { resolution }), 3e-3, sameSolid);
    add(`${operation} of three`, 'gpu', () => gpu.resident[operation](box, [other, { mesh: knot, matrix: move(-0.2, 0.33, 0.11) }]), () => crater[operation](box, [other, { mesh: knot, matrix: move(-0.2, 0.33, 0.11) }]), 1e-4, sameSolid);
  }
  free('downsample', 'gpu', [cloud, 0.2], 1e-5);
  free('downsample', 'gpu', [scan, 0.15, { keep: 'first' }], 1e-5);
  const twice = [...cloud.slice(0, 300), ...cloud.slice(30, 90)];
  free('uniquePoints', 'gpu', [twice]);
  free('outliers', 'gpu', [[...scan, 5, 5, 5]]);
  free('outliers', 'cpu', [[...scan, 5, 5, 5], { neighbors: 3, distance: 0.1 }]);
  free('pointNeighbors', 'cpu', [cloud, undefined, { distance: 0.1 }]);

  let checked = 0;
  for (const { what, where, onGpu, onCpu, tolerance, same } of all) {
    try {
      const want = await onCpu();
      const found = await onGpu();
      const many = Array.isArray(found) || (found && 'front' in found);
      const list = Array.isArray(found) ? found : many ? [found.front, found.back] : [found];
      const values = [];
      for (const one of list) {
        values.push(one && (await one.read()));
        // What `read` made out of the buffers has to be in them a second time.
        if (one && difference(await one.read(), values.at(-1))) problems.push(`${what}: the second read differs`);
      }
      const uploaded = list.find(Boolean)?.uploaded ?? false;
      if (where !== 'any' && list.some(Boolean) && uploaded !== (where === 'cpu')) problems.push(`${what}: uploaded is ${uploaded}`);
      if (uploaded && where === 'any') (compareResident.uploaded ??= []).push(what);
      for (const one of list) one?.dispose();
      const got = Array.isArray(found) ? values : many ? { front: values[0], back: values[1] } : values[0];
      checked++;
      const wrong = await same(got, want, tolerance);
      if (wrong) problems.push(`${what}: ${wrong}`);
    } catch (error) {
      if (refused(what.split(/[ ,]/)[0], error.code)) continue;
      problems.push(`${what}: ${error.message}`);
    }
  }
  return checked;
}
