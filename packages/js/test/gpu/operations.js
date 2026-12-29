/** The operations that came after rays, repair and Booleans, once on the GPU and once on the CPU. */
import * as crater from '@uverse.dev/crater';
import * as three from '@uverse.dev/crater/three';
import * as THREE from 'three/webgpu';
import { shapes } from '../shapes.mjs';
import { difference, numbers, refused, spread } from './meshes.js';

const { toMeshData } = three;
const middle = (values) => values.sort((a, b) => a - b)[values.length >> 1];
export const largest = ({ positions }) => positions.reduce((most, v) => Math.max(most, Math.abs(v)), 0);
export const move = (x, y, z) => new THREE.Matrix4().makeRotationX(0.4).setPosition(x, y, z).toArray();
/** The same rows, whatever their order. */
const rows = (values, width) => {
  const list = [];
  for (let i = 0; i < values.length; i += width) list.push(Array.from(values.slice(i, i + width), (v) => v.toFixed(4).replace('-0.0000', '0.0000')).join());
  return list.sort();
};
export const sameRows = (width) => (got, want) => {
  const [a, b] = [rows(got, width), rows(want, width)];
  if (a.length !== b.length) return `${a.length} rows, not ${b.length}`;
  const at = a.findIndex((row, i) => row !== b[i]);
  return at < 0 ? '' : `row ${at} is ${a[at]}, not ${b[at]}`;
};
/** Different triangles for the same solid. */
export const sameSolid = async (got, want, tolerance) => {
  const [a, b] = [await crater.inspect(got), await crater.inspect(want)];
  return difference([a.closed, a.volume, a.area, a.size], [b.closed, b.volume, b.area, b.size], tolerance);
};
/** The same surface from every mesh and with every material. */
function areasBy(got, want, tolerance) {
  const sums = ({ positions: p, indices, operands, materials }) => {
    const all = {};
    for (let t = 0; t < operands.length; t++) {
      const [a, b, c] = [0, 1, 2].map((k) => p.subarray(indices[t * 3 + k] * 3, indices[t * 3 + k] * 3 + 3));
      const [u, v] = [b, c].map((q) => [0, 1, 2].map((k) => q[k] - a[k]));
      const key = `${operands[t]}/${materials?.[t] ?? 0}`;
      all[key] = (all[key] ?? 0) + Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]);
    }
    return Object.entries(all).sort(([a], [b]) => (a < b ? -1 : 1));
  };
  const [a, b] = [sums(got), sums(want)];
  return a.map(([key]) => key).join() !== b.map(([key]) => key).join() ? `parts ${a.map(([key]) => key)}, not ${b.map(([key]) => key)}` : difference(a.map(([, sum]) => sum), b.map(([, sum]) => sum), tolerance);
}
/** The same division, whatever number each part has. */
export const samePartition = (got, want) => {
  if (got.count !== want.count) return `${got.count} parts, not ${want.count}`;
  const [there, back] = [new Map(), new Map()];
  for (const [t, a] of got.labels.entries()) {
    const b = want.labels[t];
    if ((there.get(a) ?? b) !== b || (back.get(b) ?? a) !== a || (a < 0) !== (b < 0)) return `triangle ${t} is in another part`;
    there.set(a, b);
    back.set(b, a);
  }
  return '';
};
/** Numbers of 32 bits, except for a few at places where the exact answer jumps. */
export const mostly = (part) => (got, want, tolerance) => {
  let wrong = 0;
  for (let i = 0; i < want.length; i++) if (difference(got[i], want[i], tolerance) && !(Number.isNaN(got[i]) && Number.isNaN(want[i]))) wrong++;
  return got.length !== want.length ? 'another length' : wrong > part * want.length ? `${wrong} of ${want.length} numbers differ` : '';
};

/** What `api` and the rest of the arguments mean is the same for the GPU and the CPU. */
export async function compareOperations(gpu, problems) {
  const random = numbers(11);
  const plain = ({ positions, indices }) => ({ positions, indices });
  const names = ['box', 'sphere', 'knot'];
  const meshes = Object.fromEntries(names.map((name) => [name, toMeshData(shapes[name]())]));
  meshes['knot without channels'] = plain(meshes.knot);
  meshes.large = toMeshData(new THREE.TorusKnotGeometry(0.75, 0.24, 700, 70));
  let checked = 0;
  const check = async (what, run, tolerance = 0, same = difference) => {
    const result = (api) => run(api).then((value) => ({ value }), (error) => ({ code: error.code, message: error.message }));
    const [got, want] = [await result(gpu), await result(crater)];
    if (refused(what.split(',')[0], got.code)) return;
    checked++;
    const wrong = got.message || want.message ? (got.code === want.code && got.message && want.message ? '' : `GPU: ${got.message ?? 'worked'}, CPU: ${want.message ?? 'worked'}`) : await same(got.value, want.value, tolerance);
    if (wrong) problems.push(`${what}: ${wrong}`);
  };

  for (const [name, mesh] of Object.entries(meshes)) {
    const size = largest(mesh);
    const triangles = mesh.indices.length / 3;
    const some = Uint32Array.from({ length: Math.min(500, triangles) }, () => Math.floor(random() * triangles));
    const points = spread(2000, 2 * size, random);
    const op = (what, ...rest) => check(`${what}, ${name}`, ...rest);
    await op('smooth', (api) => api.smooth(mesh), 1e-4);
    await op('smooth and shrink', (api) => api.smooth(mesh, { iterations: 3, keepVolume: false }), 1e-4);
    await op('subdivide', (api) => api.subdivide(mesh), 1e-4);
    await op('subdivide without rounding', (api) => api.subdivide(mesh, { levels: 2, smooth: false }), 1e-5);
    await op('offset', (api) => api.offset(mesh, 0.02 * size), 1e-6);
    await op('offset into itself', (api) => api.offset(mesh, -0.4 * size), 1e-6, async (got, want, tolerance) => difference({ ...got, crossings: 0 }, { ...want, crossings: 0 }, tolerance) || sameRows(2)(got.crossings, want.crossings));
    await op('weld', (api) => api.weld(mesh));
    await op('extract', (api) => api.extract(mesh, some), 1e-6);
    await op('separate', (api) => api.separate(mesh));
    await op('components', (api) => api.components(mesh), 0, samePartition);
    await op('segment', (api) => api.segment(mesh, 20), 0, samePartition);
    await op('curvature', (api) => api.curvature(mesh), 2e-3, (got, want, tolerance) => Object.keys(want).map((key) => { const wrong = mostly(0.001)(got[key], want[key], tolerance); return wrong && `${key}: ${wrong}`; }).find(Boolean) ?? '');
    await op('geodesicDistances', (api) => api.geodesicDistances(mesh, [0]), 1e-5);
    await op('sharpEdges', (api) => api.sharpEdges(mesh, 20), 0, sameRows(6));
    await op('vertexNormals', (api) => api.vertexNormals(mesh), 1e-4);
    await op('faceNormals', (api) => api.faceNormals(mesh), 1e-4);
    await op('sampleSurface', (api) => api.sampleSurface(mesh, 5000, 3), 1e-5);
    await op('signedDistances', (api) => api.signedDistances(mesh, points), 1e-4);
    await op('distanceField', (api) => api.distanceField(mesh, { size: [20, 24, 16] }), 1e-4);
    await op('distanceField without sign', (api) => api.distanceField(mesh, { size: [9, 1, 8], padding: 0.3, signed: false }), 1e-4);
    await op('vertexNeighbors', (api) => api.vertexNeighbors(mesh));
    await op('vertexNeighbors, two rings', (api) => api.vertexNeighbors(mesh, { rings: 2 }));
    await op('vertexNeighbors by distance', (api) => api.vertexNeighbors(mesh, { distance: 0.06 * size }));
    await op('convexHull', (api) => api.convexHull(mesh), 1e-5, sameSolid);
    await op('orientedBox', (api) => api.orientedBox(mesh), 1e-5);
    await op('compare', (api) => api.compare(mesh, { mesh: meshes.sphere, matrix: move(0.1, 0, 0) }), 1e-4);
    await op('collisions', (api) => api.collisions(mesh, { mesh: meshes.box, matrix: move(0.3, 0.2, 0.1) }), 0, sameRows(2));
    const turned = await crater.merge([{ mesh, matrix: new THREE.Matrix4().makeRotationY(0.03).setPosition(0.01 * size, 0, 0).toArray() }]);
    if (name !== 'large') for (const method of name === 'sphere' ? ['points'] : ['planes', 'points', 'scaled']) await op(`align by ${method}`, (api) => api.align(turned, mesh, { method }), 5e-3, (got, want, tolerance) => difference(got.matrix, want.matrix, tolerance) || difference(got.scale, want.scale, tolerance));
    const handles = [0, Math.floor(mesh.positions.length / 6)];
    const targets = handles.flatMap((v, i) => [0, 1, 2].map((c) => mesh.positions[v * 3 + c] + (i && c === 1 ? 0.2 * size : 0)));
    if (name !== 'large') await op('deform', (api) => api.deform(mesh, handles, targets), 2e-3);
    // Some faces the wrong way round.
    const flipped = { ...mesh, indices: mesh.indices.slice() };
    for (const t of some.slice(0, 40)) flipped.indices.set([mesh.indices[t * 3], mesh.indices[t * 3 + 2], mesh.indices[t * 3 + 1]], t * 3);
    await op('orient', (api) => api.orient(flipped));
    // Animated: the second move uses what the first one prepared.
    for (const factor of [1.1, 0.8]) {
      const own = [structuredClone(mesh), structuredClone(mesh)];
      let i = 0;
      await op('moveVertices', async (api) => {
        const moving = own[i++];
        for (const scale of [factor, factor * 1.3]) await api.moveVertices(moving, mesh.positions.map((v, c) => v * (c % 3 ? scale : 1)));
        const [near, all] = [await api.closestPoints(moving, points), await api.inspect(moving)];
        gpu.release(moving);
        return { distances: near.distances, volume: all.volume };
      }, 1e-4);
    }
    gpu.release(mesh);
    gpu.release(flipped);
  }

  const [box, sphere] = [meshes.box, meshes.sphere];
  const placed = [box, { mesh: sphere, matrix: move(1, 2, 3) }, { mesh: plain(meshes.knot), matrix: new THREE.Matrix4().makeScale(1, 2, 3).toArray() }];
  for (const options of [undefined, { radius: 2, segments: 100, rings: 60 }]) await check('shape sphere', (api) => api.shape('sphere', options), 1e-6);
  for (const [name, mesh] of Object.entries({ plain: plain(box), full: box, large: plain(meshes.large) })) await check(`writeMesh, ${name}`, (api) => api.writeMesh(mesh, 'ply'));
  await check('merge', (api) => api.merge(placed), 1e-5);
  const plane = await crater.shape('plane', { width: 2, depth: 3, segments: 20 });
  for (const side of ['both', 'front', 'back']) await check(`thicken ${side}`, (api) => api.thicken(plane, 0.1, side), 1e-6);
  await check('minkowskiSum', (api) => api.minkowskiSum(box, sphere), 1e-5, sameSolid);
  await check('minkowskiDifference', (api) => api.minkowskiDifference(box, sphere), 1e-5, sameSolid);
  await check('convexHull of a line', (api) => api.convexHull([0, 0, 0, 1, 1, 1, 2, 2, 2]));
  await check('orientedBox, tight', (api) => api.orientedBox(sphere, { tight: true }), 1e-3, (got, want, tolerance) => difference(got.size[0] * got.size[1] * got.size[2], want.size[0] * want.size[1] * want.size[2], tolerance));
  const field = await crater.distanceField(meshes.knot, { size: [40, 40, 40] });
  for (const level of [0, 0.05]) await check(`levelSet at ${level}`, (api) => api.levelSet(field, level), 1e-4, sameSolid);
  await check('levelSet of nothing', (api) => api.levelSet(field, -5), 0);

  const cloud = spread(5000, 2, random);
  const [queries, scan] = [spread(500, 2, random), (await crater.sampleSurface(sphere, 4000)).points];
  for (const distance of [0, 0.02, 0.15]) await check(`pointNeighbors within ${distance}`, (api) => api.pointNeighbors(cloud, undefined, { distance }), 0);
  await check('pointNeighbors', (api) => api.pointNeighbors(cloud, queries, { count: 6 }), 1e-5, (got, want, tolerance) => difference(got.offsets, want.offsets) || difference(got.distances, want.distances, tolerance));
  await check('estimateNormals', (api) => api.estimateNormals(scan, { awayFrom: [0, 0, 0] }), 5e-3, mostly(0.002));
  await check('estimateNormals without a side', (api) => api.estimateNormals(scan, { neighbors: 9 }), 5e-3, mostly(0.002));
  await check('downsample', (api) => api.downsample(cloud, 0.2), 1e-5);
  await check('uniquePoints', (api) => api.uniquePoints([...cloud.slice(0, 300), ...cloud.slice(30, 90)]));
  await check('outliers', (api) => api.outliers([...scan, 5, 5, 5]));
  await check('outliers by distance', (api) => api.outliers([...scan, 5, 5, 5], { neighbors: 3, distance: 0.1 }));

  // Several Booleans in a row, once back in ordinary memory and once from the GPU.
  const corners = async (got, want, tolerance) => (await sameSolid(got, want, tolerance)) || difference([!!got.materials, new Set(got.operands).size, new Set(got.materials).size], [!!want.materials, new Set(want.operands).size, new Set(want.materials).size]) || areasBy(got, want, tolerance);
  const [ball, ring] = [sphere, toMeshData(shapes.torus())].map((mesh) => ({ mesh, matrix: move(0.31, 0.17, 0.07) }));
  const sheet = { mesh: plane, matrix: new THREE.Matrix4().makeRotationX(0.3).setPosition(0.013, 0.07, 0.021).toArray() };
  const painted = { ...plain(sphere), materials: Uint32Array.from({ length: sphere.indices.length / 3 }, (_, t) => 3 + (t % 2)) };
  const steps = {
    'subtract and union': [{ operation: 'subtract', mesh: ball }, { operation: 'union', mesh: { mesh: meshes.knot, matrix: move(-0.2, 0.33, 0.11) } }],
    'all three': [{ operation: 'union', mesh: ring }, { operation: 'intersect', mesh: { mesh: sphere, matrix: move(0.05, 0.02, 0.01) } }, { operation: 'subtract', mesh: { mesh: painted, matrix: move(0.4, 0.4, 0.41) } }],
    'with a stretch': [{ operation: 'subtract', mesh: { mesh: sphere, matrix: new THREE.Matrix4().makeScale(0.3, 0.9, 0.5).setPosition(0.21, 0.13, 0.09).toArray() } }, { operation: 'subtract', mesh: ball }],
    'one step': [{ operation: 'intersect', mesh: ball }],
    'an open sheet': [{ operation: 'subtract', mesh: ball }, { operation: 'subtract', mesh: sheet, sheet: true }],
  };
  for (const [name, list] of Object.entries(steps)) {
    await check(`booleanChain, ${name}`, (api) => api.booleanChain(box, list), 1e-5, corners);
    await check(`booleanChain on the GPU, ${name}`, async (api) => {
      if (api !== gpu) return api.booleanChain(box, list);
      const cut = await gpu.resident.booleanChain(box, list);
      const got = await cut.read();
      const drawn = cut.groups.reduce((sum, group) => sum + group.count, 0);
      cut.dispose();
      if (drawn !== got.indices.length) throw new Error(`${drawn} indices in groups`);
      return got;
    }, 1e-5, corners);
  }
  await check('booleanChain that moves its last mesh', async (api) => {
    const [first, last] = steps['subtract and union'];
    if (api !== gpu) return api.booleanChain(box, [first, { ...last, mesh: { ...last.mesh, matrix: move(0.3, -0.21, 0.05) } }]);
    const cut = await gpu.resident.booleanChain(box, [first, last]);
    await cut.update(move(0.3, -0.21, 0.05));
    const got = await cut.read();
    cut.dispose();
    return got;
  }, 1e-5, corners);
  await check('booleanChain without steps', (api) => api.booleanChain(ball, []), 1e-5, corners);
  const away = { mesh: sphere, matrix: move(9, 0, 0) };
  await check('booleanChain that loses everything', (api) => api.booleanChain(box, [{ operation: 'intersect', mesh: away }, { operation: 'subtract', mesh: ball }]));
  await check('booleanChain that starts again', (api) => api.booleanChain(box, [{ operation: 'intersect', mesh: away }, { operation: 'union', mesh: ball }]), 1e-5, corners);
  for (const [name, list] of Object.entries({ open: [{ operation: 'union', mesh: plane }], 'unknown operation': [{ operation: 'glue', mesh: box }], 'open at the end': [{ operation: 'subtract', mesh: ball }, { operation: 'union', mesh: plane }] })) await check(`booleanChain, ${name}`, (api) => api.booleanChain(box, list));

  // Results on the GPU: a later call must not write over them.
  const own = gpu.mesh(meshes.knot);
  const first = await own.smooth();
  const later = await own.smooth({ iterations: 1, keepVolume: false });
  for (const [what, found, options] of [['first', first, undefined], ['second', later, { iterations: 1, keepVolume: false }]]) {
    checked++;
    const wrong = difference(await found.read(), await crater.smooth(meshes.knot, options), 1e-4);
    if (wrong) problems.push(`smooth, ${what} of two results: ${wrong}`);
  }
  for (const found of [first, later]) found.dispose();
  own.dispose();
  // What the engine has no GPU form for must not look as if it had.
  checked++;
  for (const name of ['remesh', 'volumes', 'isolines', 'outerShell']) if (name in gpu) problems.push(`${name} exists, but only the CPU has it`);
  return checked;
}

/** Every setting: the GPU has to follow it as the CPU does, or say that it cannot. */
export async function compareSettings(gpu, problems) {
  const random = numbers(17);
  const [box, sphere, knot] = ['box', 'sphere', 'knot'].map((name) => toMeshData(shapes[name]()));
  const plane = await crater.shape('plane', { width: 2, depth: 2, segments: 12 });
  const bare = ({ positions, indices }) => ({ positions, indices });
  const at = (mesh, x, y = 0, z = 0) => ({ mesh, matrix: move(x, y, z) });
  const triangles = (mesh) => mesh.indices.length / 3;
  const vertices = (mesh) => mesh.positions.length / 3;
  const points = spread(1000, 2.5, random);
  const parts = Uint32Array.from({ length: triangles(knot) }, (_, t) => (t % 50 < 25 ? 0 : 1));
  const bends = Float64Array.from({ length: triangles(knot) }, (_, t) => (t % 70 < 30 ? 0 : 5));
  const twoBoxes = await crater.merge([box, { mesh: box, matrix: new THREE.Matrix4().makeTranslation(...[0, 1, 2].map((c) => box.positions.reduce((most, v, i) => (i % 3 === c ? Math.max(most, v) : most), 0) * 2)).toArray() }]);
  const [ends, goals] = [[0, 12, 156, 168], [0, 12, 156, 168].flatMap((v, i) => [plane.positions[v * 3], i * 0.2, plane.positions[v * 3 + 2]])];
  const inner = Array.from({ length: vertices(plane) }, (_, v) => v).filter((v) => !ends.includes(v) && v % 13 < 9);
  const turned = await crater.merge([{ mesh: knot, matrix: new THREE.Matrix4().makeRotationY(0.03).setPosition(0.01, 0, 0).toArray() }]);
  const scan = (await crater.sampleSurface(sphere, 3000)).points;
  const crumbs = await crater.merge([bare(sphere), { mesh: bare(sphere), matrix: new THREE.Matrix4().makeTranslation(0.4, 0.1, 0).toArray() }]);
  const cut = { point: [0, 0.001, 0], normal: [0, 1, 0] };
  const curves = (got, want, tolerance) => Object.keys(want).map((key) => { const wrong = mostly(0.001)(got[key], want[key], tolerance); return wrong && `${key}: ${wrong}`; }).find(Boolean) ?? '';
  const moves = (got, want, tolerance) => difference(got.matrix, want.matrix, tolerance);
  const solid = (got, want, tolerance) => sameSolid(got, want, tolerance);
  const all = [];
  const add = (what, run, tolerance = 0, same = difference) => all.push([what, run, tolerance, same]);

  for (const options of [{ strength: 0.9 }, { strength: 0.2, keepVolume: false }, { borders: 'free' }, { borders: 'slide' }, { weights: 'distance' }, { iterations: 2, borders: 'slide', weights: 'distance', strength: 0.7 }]) add(`smooth ${JSON.stringify(options)}`, (api) => api.smooth(plane, options), 1e-4);
  add('smooth with free borders and holes', (api) => api.smooth({ ...bare(knot), indices: knot.indices.slice(90) }, { borders: 'free', keepVolume: false }), 1e-4);
  for (const options of [{ keepBorders: true }, { levels: 3, keepBorders: true }]) add(`subdivide ${JSON.stringify(options)}`, (api) => api.subdivide(plane, options), 1e-4);
  const folded = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0.5, 0), indices: Uint32Array.of(0, 1, 2, 0, 2, 3) };
  for (const unclear of ['stop', 'stay']) {
    add(`offset, unclear ${unclear}`, (api) => api.offset(folded, 0.1, { unclear }), 1e-6);
    add(`thicken, unclear ${unclear}`, (api) => api.thicken(plane, 0.1, 'both', { unclear }), 1e-6);
  }
  add('thicken with channels', (api) => api.thicken({ ...plane, colors: new Float32Array((plane.positions.length / 3) * 4).fill(0.5) }, 0.1, 'front', { wallMaterial: 4 }), 1e-6);
  add('segment normalAngle', (api) => api.segment(plane, { normalAngle: 10 }), 0);
  const twice = [...plane.positions, ...plane.positions, ...plane.positions];
  const facing = Float32Array.from({ length: twice.length }, (_, i) => { const third = Math.floor(i / plane.positions.length); return i % 3 === 1 ? 1 : i % 3 === 0 ? third * 0.05 : 0; });
  for (const options of [{ normals: facing }, { normals: facing, normalAngle: 4 }, { normals: facing, normalAngle: 10 }]) add(`uniquePoints normals ${options.normalAngle}`, (api) => api.uniquePoints(twice, options), 0);
  add('weld average', (api) => api.weld(knot, 0, { average: true }), 1e-6);
  add('weld by distance', (api) => api.weld(knot, 0.01), 1e-6);
  const wrongWay = { ...bare(box), indices: box.indices.map((_, i, list) => list[i % 3 ? i - (i % 3) + 3 - (i % 3) : i]) };
  for (const outwards of [true, false]) add(`orient, outwards ${outwards}`, (api) => api.orient(wrongWay, { outwards }));
  for (const options of [{ weights: 'length' }, { weights: 'equal' }, { free: inner }, { free: inner, weights: 'length' }]) add(`deform ${Object.keys(options)} ${options.weights ?? ''}`, (api) => api.deform(plane, ends, goals, options), 3e-3);
  for (const connectedBy of ['edges', 'corners']) {
    add(`components by ${connectedBy}`, (api) => api.components(twoBoxes, { connectedBy }), 0, samePartition);
    add(`separate by ${connectedBy}`, (api) => api.separate(twoBoxes, { connectedBy }));
  }
  for (const [name, options] of Object.entries({ materials: { materials: true, angle: 90 }, groups: { groups: parts, angle: 90 }, curvature: { curvature: bends, curvatureStep: 1, angle: 90 }, 'all of them': { materials: true, groups: parts, curvature: bends, curvatureStep: 1, angle: 25 } })) {
    const mesh = { ...knot, materials: Uint32Array.from(parts, (_, t) => (t % 90 < 40 ? 2 : 3)) };
    add(`segment by ${name}`, (api) => api.segment(mesh, options), 0, samePartition);
    add(`segmentFrom by ${name}`, (api) => api.segmentFrom(mesh, [0, 700], options));
  }
  for (const angle of [5, 30, 180]) add(`segmentFrom, angle ${angle}`, (api) => api.segmentFrom(knot, [1, 900, 1500], { angle }));
  for (const areas of ['voronoi', 'barycentric']) add(`curvature, ${areas}`, (api) => api.curvature(knot, { areas }), 2e-3, curves);
  for (const weights of ['area', 'angle', 'equal']) add(`vertexNormals, ${weights}`, (api) => api.vertexNormals(box, { weights }), 1e-4);
  for (const options of [{ pattern: 'strata' }, { pattern: 'halton' }, { minDistance: 0.1 }, { minDistance: 0.05, pattern: 'halton' }]) add(`sampleSurface ${JSON.stringify(options)}`, (api) => api.sampleSurface(knot, 800, 4, options), 1e-5);
  add('contains, sheet', (api) => api.contains(plane, points, { sheet: true }));
  add('signedDistances, sheet', (api) => api.signedDistances(plane, points, { sheet: true }), 1e-4);
  for (const signed of ['winding', 'sheet']) add(`distanceField, ${signed}`, (api) => api.distanceField(signed === 'sheet' ? plane : crumbs, { size: [12, 13, 14], signed, padding: 0.2 }), 1e-4);
  for (const options of [{ rings: 3 }, { rings: 2, only: true }, { rings: 1, only: true }]) add(`vertexNeighbors ${JSON.stringify(options)}`, (api) => api.vertexNeighbors(sphere, options));
  for (const options of [{ tolerance: 0.02 }, { flat: 'ignore' }, { flat: 'touch' }, { flat: 'overlap' }]) for (const [name, other] of Object.entries({ beside: { mesh: box, matrix: new THREE.Matrix4().makeTranslation(0.5, 0, 0).toArray() }, turned: at(sphere, 0.3, 0.2, 0.1) })) add(`collisions ${JSON.stringify(options)}, ${name}`, (api) => api.collisions(box, other, options), 0, sameRows(2));
  for (const options of [{ share: 0.7 }, { maxDistance: 0.05 }, { samples: 500 }, { samples: Infinity }, { robust: 'none' }, { robust: 'cauchy' }, { robust: 'tukey', robustSize: 0.1 }, { normals: 'flat' }, { damping: 0.1 }]) add(`align ${JSON.stringify(options)}`, (api) => api.align(turned, knot, options), 5e-3, moves);
  for (const options of [{ method: 'points', share: 0.6 }, { method: 'points', maxDistance: 0.05 }, { method: 'scaled', minScale: 0.5, maxScale: 2 }, { method: 'scaled', maxScale: 0.5 }, { method: 'points', damping: 1 }]) add(`align ${JSON.stringify(options)}`, (api) => api.align(turned, knot, options), 5e-3, moves);
  const shaded = { ...knot, normals: await crater.vertexNormals(knot) };
  for (const normals of ['smooth', 'either', 'flat']) add(`align with normals, ${normals}`, (api) => api.align(turned, shaded, { normals, iterations: 2 }), 1e-3, moves);
  add('estimateNormals towards', (api) => api.estimateNormals(scan, { towards: [0, 0, 0] }), 5e-3, mostly(0.002));
  for (const options of [{ keep: 'first' }, { keep: 'nearest' }, { keep: 'average' }, { origin: [0.05, 0.02, 0.01] }]) add(`downsample ${JSON.stringify(options)}`, (api) => api.downsample(scan, 0.15, options), 1e-5);
  for (const options of [{ keepBorders: false }, { keepSeams: false }, { maxError: 1e-4 }, { maxTurn: 10 }, { fast: true }, { onEdges: true }]) add(`simplify ${JSON.stringify(options)}`, (api) => api.simplify(plane, { ratio: 0.3, ...options }), 1e-3);
  for (const options of [{ tolerance: 0.01 }, { flatEdges: true }]) add(`slice ${JSON.stringify(options)}`, (api) => api.slice(sphere, cut, options), 1e-5, (got, want, tolerance) => difference(got.map((line) => line.points.length).sort(), want.map((line) => line.points.length).sort(), tolerance));
  for (const cap of [true, false]) add(`split with a tolerance, cap ${cap}`, (api) => api.split(sphere, cut, { tolerance: 0.01, cap }), 1e-5);
  add('repair with stitches', (api) => api.repair(knot, { stitch: 0.001 }), 1e-5);
  for (const holes of ['all', 'flat', 'none']) add(`repair, holes ${holes}`, (api) => api.repair({ ...bare(knot), indices: knot.indices.slice(9) }, { holes }));

  // The operations that came with these settings.
  for (const [name, mesh] of Object.entries({ box, knot, plane, 'with holes': { ...bare(knot), indices: knot.indices.slice(90) } })) {
    add(`edges, ${name}`, (api) => api.edges(mesh), 0, sameRows(6));
    add(`triangleNeighbors, ${name}`, (api) => api.triangleNeighbors(mesh));
    add(`openEdges, ${name}`, (api) => api.openEdges(mesh));
    add(`nearestSources, ${name}`, (api) => api.nearestSources(mesh, [0, 7, 20]));
    add(`geodesicPath, ${name}`, (api) => api.geodesicPath(mesh, 0, vertices(mesh) - 1, { exact: false }), 1e-4);
    add(`geodesicPath, exact, ${name}`, (api) => api.geodesicPath(mesh, 0, vertices(mesh) - 1), 1e-4);
  }
  for (const operation of ['union', 'subtract', 'intersect']) {
    // The grid itself is off by a few percent. Points on its limit may fall to either side.
    add(`fieldBoolean, ${operation}`, (api) => api.fieldBoolean(operation, box, at(sphere, 0.3, 0.2, 0.1), { resolution: 40 }), 3e-3, solid);
    add(`${operation} of sheets`, (api) => api[operation](plane, at(sphere, 0.1, 0.05, 0), { sheets: 'first' }), 1e-4, async (got, want, tolerance) => { const [a, b] = [await crater.inspect(got), await crater.inspect(want)]; return difference([a.area, a.openEdges, a.size], [b.area, b.openEdges, b.size], tolerance); });
  }

  const [onlyCpu, bothRefuse] = [[], []];
  let checked = 0;
  for (const [what, run, tolerance, same] of all) {
    const result = (api) => Promise.resolve().then(() => run(api)).then((value) => ({ value }), (error) => ({ code: error.code, message: error.message ?? String(error) }));
    const [got, want] = [await result(gpu), await result(crater)];
    if (refused(what.split(/[ ,]/)[0], got.code)) continue;
    if (/on the CPU|the CPU takes/.test(got.message ?? '') && !want.message) {
      onlyCpu.push(what);
      continue;
    }
    if (got.message && want.message) bothRefuse.push(`${what} (${want.message})`);
    checked++;
    const wrong = got.message || want.message ? (got.code === want.code && got.message && want.message ? '' : `GPU: ${got.message ?? 'worked'}, CPU: ${want.message ?? 'worked'}`) : await same(got.value, want.value, tolerance);
    if (wrong) problems.push(`${what}: ${wrong}`);
  }
  // Named here, so that a mistake in the test does not look like agreement.
  const refusedByBoth = ['offset, unclear stop', 'align {"method":"scaled","maxScale":0.5}', 'align {"method":"points","damping":1}'];
  problems.push(...bothRefuse.filter((what) => !refusedByBoth.some((name) => what.startsWith(name))).map((what) => `both refuse ${what}`));
  // This list is in the documentation too. Something new on it has to be a decision.
  const known = all.map(([what]) => what).filter((what) => /^(weld (average|by distance)|sampleSurface .*minDistance|vertexNeighbors|simplify|segment normalAngle|uniquePoints normals \d|geodesicPath, exact)/.test(what));
  for (const what of onlyCpu) if (!known.includes(what)) problems.push(`${what}: refused by the GPU`);
  for (const what of known) if (!onlyCpu.includes(what)) problems.push(`${what}: should be refused by the GPU`);
  return checked;
}

/** The three.js helpers with `{ gpu }` must return what they return without. */
export async function compareHelpers(gpu, problems) {
  const material = new THREE.MeshBasicMaterial();
  const mesh = new THREE.Mesh(shapes.knot(), material);
  mesh.position.set(0.3, 0.2, 0.1);
  mesh.scale.set(1, 2, 1);
  const ball = new THREE.Mesh(shapes.sphere(), material);
  const vectors = (values) => Array.from({ length: values.length / 3 }, (_, i) => new THREE.Vector3().fromArray(values, i * 3));
  const random = numbers(5);
  const places = vectors(spread(200, 2, random));
  const rays = places.map((place, i) => new THREE.Ray(place, places[(i + 1) % 200].clone().sub(place).normalize()));
  const field = await three.distanceField(ball, { size: [20, 20, 20] });
  const plate = new THREE.Mesh(await three.shape('plane', { segments: 5 }), material);
  const calls = {
    union: (o) => three.union(mesh, ball, o), subtract: (o) => three.subtract(mesh, ball, o), intersect: (o) => three.intersect(mesh, ball, o),
    simplify: (o) => three.simplify(mesh, { ratio: 0.3, ...o }), repair: (o) => three.repair(mesh, o), split: (o) => three.split(mesh, new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), o),
    slice: (o) => three.slice(mesh, new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), o), raycast: (o) => three.raycast(mesh, rays, o), closestPoints: (o) => three.closestPoints(mesh, places, o),
    contains: (o) => three.contains(mesh, places, o), inspect: (o) => three.inspect(mesh, o), smooth: (o) => three.smooth(mesh, o), subdivide: (o) => three.subdivide(mesh, o),
    offset: (o) => three.offset(mesh, 0.01, o), thicken: (o) => three.thicken(plate, 0.1, o), weld: (o) => three.weld(mesh, 0, o), orient: (o) => three.orient(mesh, o),
    deform: (o) => three.deform(ball, [0, 100], [places[0], places[1]], o), extract: (o) => three.extract(mesh, [1, 2, 3], o), separate: (o) => three.separate(mesh, o),
    merge: (o) => three.merge([mesh, ball], o), signedDistances: (o) => three.signedDistances(mesh, places, o), distanceField: (o) => three.distanceField(mesh, { size: [9, 9, 9], ...o }),
    components: (o) => three.components(mesh, o), segment: (o) => three.segment(plate, 30, o), curvature: (o) => three.curvature(ball, o), geodesicDistances: (o) => three.geodesicDistances(mesh, [0], o),
    collisions: (o) => three.collisions(mesh, ball, o), compare: (o) => three.compare(mesh, ball, o), align: (o) => three.align(mesh, mesh, o), sharpEdges: (o) => three.sharpEdges(mesh, 5, o),
    shape: (o) => three.shape('sphere', { segments: 20 }, o), writeMesh: (o) => three.writeMesh(mesh, 'ply', o), 'pointNeighbors, by distance': (o) => three.pointNeighbors(ball, undefined, { distance: 0.1, ...o }),
    faceNormals: (o) => three.faceNormals(mesh, o), sampleSurface: (o) => three.sampleSurface(mesh, 100, o), vertexNeighbors: (o) => three.vertexNeighbors(mesh, o),
    convexHull: (o) => three.convexHull(mesh, o), minkowskiSum: (o) => three.minkowskiSum(ball, plate, o), minkowskiDifference: (o) => three.minkowskiDifference(ball, plate, o),
    levelSet: (o) => three.levelSet(field, 0, o), orientedBox: (o) => three.orientedBox(mesh, o), pointNeighbors: (o) => three.pointNeighbors(mesh, places, o),
    estimateNormals: (o) => three.estimateNormals(ball, o), downsample: (o) => three.downsample(mesh, 0.2, o), uniquePoints: (o) => three.uniquePoints(mesh, o), outliers: (o) => three.outliers(mesh, o),
    fieldBoolean: (o) => three.fieldBoolean('subtract', ball, mesh, { resolution: 32, ...o }), segmentFrom: (o) => three.segmentFrom(mesh, [0, 9], o), nearestSources: (o) => three.nearestSources(mesh, [0, 50], o),
    geodesicPath: (o) => three.geodesicPath(mesh, 0, 300, { exact: false, ...o }), openEdges: (o) => three.openEdges(plate, o), triangleNeighbors: (o) => three.triangleNeighbors(mesh, o), edges: async (o) => (await three.edges(mesh, o)).attributes.position.count,
    vertexNormals: async (o) => (await three.vertexNormals(mesh, o), mesh), moveVertices: async (o) => (await three.moveVertices(mesh, o), three.raycast(mesh, rays, o)),
  };
  /** Numbers that do not depend on the order of triangles. */
  const seen = (value) => {
    if (value?.isMesh || value?.isBufferGeometry) {
      const { positions, indices } = toMeshData(value.geometry ?? value, false);
      const box = new THREE.Box3().setFromArray(positions);
      return { size: [...box.min, ...box.max], some: indices.length > 0 || positions.length > 0, at: value.isMesh && [...value.position, ...value.scale] };
    }
    if (value?.isVector3 || value?.isMatrix4) return value.toArray();
    if (value?.isQuaternion || value === null || typeof value !== 'object') return value?.isQuaternion ? 0 : value;
    if (ArrayBuffer.isView(value)) return value.length;
    if (Array.isArray(value)) return value.length > 50 ? value.slice(0, 50).map(seen) : value.map(seen);
    return Object.fromEntries(Object.entries(value).filter(([key]) => !['object', 'faceIndex', 'iterations'].includes(key)).map(([key, item]) => [key, seen(item)]));
  };
  for (const [name, call] of Object.entries(calls)) {
    const [got, want] = [await call({ gpu }).catch((error) => (refused(name, error.code) ? null : error.message)), await call({}).catch((error) => error.message)];
    if (got === null) continue;
    const wrong = typeof got === 'string' || typeof want === 'string' ? `${got}, CPU: ${want}` : difference({ all: seen(got) }, { all: seen(want) }, 2e-3);
    if (wrong) problems.push(`three.js, ${name}: ${wrong}`);
  }
  return Object.keys(calls).length;
}

/** When the GPU fails, there must be an error, never a wrong result. */
export async function compareFailures(load, problems) {
  const [knot, ball] = [toMeshData(shapes.knot()), toMeshData(shapes.sphere())];
  const plane = await crater.shape('plane', { segments: 4 });
  const field = await crater.distanceField(ball, { size: [12, 12, 12] });
  const points = spread(500, 1, numbers(9));
  const calls = {
    union: (api) => api.union(knot, ball), subtract: (api) => api.subtract(knot, ball), intersect: (api) => api.intersect(knot, ball), repair: (api) => api.repair(knot),
    simplify: (api) => api.simplify(knot, { ratio: 0.3 }), split: (api) => api.split(knot, { point: [0, 0, 0], normal: [0, 1, 0] }), slice: (api) => api.slice(knot, { point: [0, 0, 0], normal: [0, 1, 0] }),
    raycast: (api) => api.raycast(knot, points.slice(0, 600)), closestPoints: (api) => api.closestPoints(knot, points), contains: (api) => api.contains(knot, points), inspect: (api) => api.inspect(knot),
    smooth: (api) => api.smooth(knot), subdivide: (api) => api.subdivide(knot), offset: (api) => api.offset(knot, 0.01), thicken: (api) => api.thicken(plane, 0.1), weld: (api) => api.weld(knot), orient: (api) => api.orient(knot),
    merge: (api) => api.merge([knot, ball]), extract: (api) => api.extract(knot, [1, 2]), deform: (api) => api.deform(ball, [0, 200], [0, 1, 0, 0, -1, 0]), separate: (api) => api.separate(knot), components: (api) => api.components(knot),
    segment: (api) => api.segment(knot), curvature: (api) => api.curvature(knot), geodesicDistances: (api) => api.geodesicDistances(knot, [0]), collisions: (api) => api.collisions(knot, ball), compare: (api) => api.compare(knot, ball),
    align: (api) => api.align(knot, knot, { method: 'points' }), sharpEdges: (api) => api.sharpEdges(knot, 5), vertexNormals: (api) => api.vertexNormals(knot), faceNormals: (api) => api.faceNormals(knot), sampleSurface: (api) => api.sampleSurface(knot, 50),
    signedDistances: (api) => api.signedDistances(knot, points), distanceField: (api) => api.distanceField(knot, { size: [6, 6, 6] }), vertexNeighbors: (api) => api.vertexNeighbors(knot, { rings: 2 }), convexHull: (api) => api.convexHull(knot),
    minkowskiSum: (api) => api.minkowskiSum(knot, ball), minkowskiDifference: (api) => api.minkowskiDifference(knot, ball), levelSet: (api) => api.levelSet(field), orientedBox: (api) => api.orientedBox(knot), pointNeighbors: (api) => api.pointNeighbors(points, undefined, { count: 3 }),
    'pointNeighbors within': (api) => api.pointNeighbors(points, undefined, { distance: 0.1 }), estimateNormals: (api) => api.estimateNormals(points), downsample: (api) => api.downsample(points, 0.2), uniquePoints: (api) => api.uniquePoints(points),
    fieldBoolean: (api) => api.fieldBoolean('subtract', knot, ball, { resolution: 24 }), segmentFrom: (api) => api.segmentFrom(knot, [0, 9]), nearestSources: (api) => api.nearestSources(knot, [0, 50]),
    geodesicPath: (api) => api.geodesicPath(knot, 0, 300, { exact: false }), openEdges: (api) => api.openEdges(plane), edges: (api) => api.edges(knot), triangleNeighbors: (api) => api.triangleNeighbors(knot),
    outliers: (api) => api.outliers(points), shape: (api) => api.shape('sphere'), writeMesh: (api) => api.writeMesh({ positions: ball.positions, indices: ball.indices }, 'ply'),
    moveVertices: async (api) => { const own = structuredClone(ball); await api.moveVertices(own, own.positions.map((v) => v * 2)); return (await api.closestPoints(own, points)).distances; },
  };
  // What a refusing driver does: the calls return objects that are not valid.
  const faults = {
    shaders: (device) => { device.createComputePipeline = () => GPUDevice.prototype.createComputePipeline.call(device, { layout: 'auto', compute: { module: device.createShaderModule({ code: 'broken' }) } }); },
    bindings: (device) => { device.createBindGroup = (options) => GPUDevice.prototype.createBindGroup.call(device, { ...options, entries: [] }); },
  };
  let refused = 0;
  const { createComputePipeline } = GPUDevice.prototype;
  GPUDevice.prototype.createComputePipeline = function () {
    return createComputePipeline.call(this, { layout: 'auto', compute: { module: this.createShaderModule({ code: 'broken' }) } });
  };
  const start = await load().then(() => 'worked', (error) => error.code);
  GPUDevice.prototype.createComputePipeline = createComputePipeline;
  if (start !== 'no-gpu') problems.push(`starting on a broken GPU: ${start}`);
  for (const [fault, breaks] of Object.entries(faults)) {
    for (const [name, call] of Object.entries(calls)) {
      const gpu = await load();
      breaks(gpu.device);
      const got = await Promise.race([call(gpu).then((value) => ({ value }), (error) => ({ error })), new Promise((done) => setTimeout(done, 30_000, { hangs: true }))]);
      if (got.hangs) problems.push(`${name} hangs with broken ${fault}`);
      else if (got.error?.code === 'gpu-failed') refused++;
      else if (got.error) problems.push(`${name} with broken ${fault}: ${got.error.code}: ${got.error.message.slice(0, 200)}`);
      else {
        const want = await call(crater);
        const wrong = got.value.operands ? await sameSolid(got.value, want, 1e-4) : difference(got.value, want, 1e-3);
        if (wrong) problems.push(`${name} with broken ${fault} is wrong without an error: ${wrong}`);
      }
      gpu.device.destroy();
      await gpu.device.lost;
      if (!got.hangs) {
        const late = await gpu.weld(ball).then(() => 'nothing', (error) => error.code);
        if (late !== 'gpu-failed') problems.push(`after the device was lost: ${late}`);
      }
    }
  }
  return refused;
}

export async function measureOperations(gpu, [name, width, height] = ['200k', 1000, 100]) {
  const random = numbers(3);
  const mesh = (({ positions, indices }) => ({ positions, indices }))(toMeshData(new THREE.TorusKnotGeometry(0.75, 0.24, width, height)));
  const points = spread(100_000, 2, random);
  const field = await crater.distanceField(mesh, { size: [64, 64, 64] });
  const own = gpu.mesh(mesh);
  const some = Uint32Array.from({ length: mesh.indices.length / 6 }, (_, i) => i * 2);
  const far = [0, Math.floor(mesh.positions.length / 6)];
  const targets = far.flatMap((v, i) => [0, 1, 2].map((c) => mesh.positions[v * 3 + c] + (i && !c ? 0.1 : 0)));
  const waited = async (found) => (await gpu.device.queue.onSubmittedWorkDone(), found.dispose());
  const both = (op, ...args) => [(api) => api[op](mesh, ...args), own[op] && !['subdivide', 'offset', 'weld', 'orient', 'deform', 'separate', 'vertexNeighbors'].includes(op) ? async () => waited(await own[op](...args)) : undefined];
  const work = {
    smooth: both('smooth'), subdivide: both('subdivide'), offset: both('offset', 0.01), weld: both('weld'), orient: both('orient'), extract: both('extract', some),
    merge: [(api) => api.merge([mesh, mesh]), async () => waited(await gpu.resident.merge([mesh, mesh]))],
    deform: both('deform', far, targets), separate: both('separate'), components: both('components'), segment: both('segment'), curvature: both('curvature'),
    geodesicDistances: both('geodesicDistances', [0]), sharpEdges: both('sharpEdges'), vertexNormals: both('vertexNormals'), faceNormals: both('faceNormals'),
    'sampleSurface 100k': both('sampleSurface', 100_000), 'signedDistances 100k': both('signedDistances', points), 'distanceField 64³': both('distanceField'), vertexNeighbors: both('vertexNeighbors'),
    collisions: [(api) => api.collisions(mesh, { mesh, matrix: move(0.1, 0, 0) })],
    'compare, detail 1': [(api) => api.compare(mesh, { mesh, matrix: move(0.01, 0, 0) }, 1)],
    'align 100k': [(api) => api.align(points.map((v, i) => mesh.positions[i % mesh.positions.length] + v * 0.005), mesh, { iterations: 10 })],
    convexHull: [(api) => api.convexHull(mesh)], orientedBox: [(api) => api.orientedBox(mesh)],
    'levelSet 64³': [(api) => api.levelSet(field), async () => waited(await gpu.resident.levelSet(field))],
    'pointNeighbors 100k': [(api) => api.pointNeighbors(points, points, { count: 8 }), async () => waited(await gpu.resident.pointNeighbors(points, points, { count: 8 }))],
    'pointNeighbors 100k, within 0.03': [(api) => api.pointNeighbors(points, undefined, { distance: 0.03 })],
    'shape sphere, 200k': [(api) => api.shape('sphere', { segments: 400, rings: 250 }), async () => waited(await gpu.resident.sphere({ segments: 400, rings: 250 }))],
    'writeMesh ply': [(api) => api.writeMesh({ positions: mesh.positions, indices: mesh.indices }, 'ply')],
    'estimateNormals 100k': [(api) => api.estimateNormals(points), async () => waited(await gpu.resident.estimateNormals(points))],
    'downsample 100k': [(api) => api.downsample(points, 0.05)], 'uniquePoints 100k': [(api) => api.uniquePoints(points)], 'outliers 100k': [(api) => api.outliers(points)],
  };
  const list = [];
  const only = new URLSearchParams(location.search).get('operation');
  for (const [op, [run, stay]] of Object.entries(work)) {
    if (only && only !== op) continue;
    const row = { name: `${op} ${name}` };
    for (const [mode, go] of Object.entries({ cpu: () => run(crater), ...(stay && { gpu: stay }), gpuToCpu: () => run(gpu) })) {
      const times = [];
      try {
        for (let round = 0; round < 4 && !(round > 1 && times[1] > 1500); round++) {
          const started = performance.now();
          await go();
          times.push(performance.now() - started);
        }
        const [first, ...rest] = times;
        row[mode] = { first, again: middle(rest) };
      } catch (error) {
        row.error = `${mode}: ${error.message}`;
      }
    }
    list.push(row);
  }
  own.dispose();
  return list;
}
