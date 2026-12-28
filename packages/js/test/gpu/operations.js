/** The operations that came after rays, repair and Booleans, once on the GPU and once on the CPU. */
import * as crater from '@uverse.dev/crater';
import * as three from '@uverse.dev/crater/three';
import * as THREE from 'three/webgpu';
import { shapes } from '../shapes.mjs';
import { difference, numbers, refused, spread } from './meshes.js';

const { toMeshData } = three;
const middle = (values) => values.sort((a, b) => a - b)[values.length >> 1];
const largest = ({ positions }) => positions.reduce((most, v) => Math.max(most, Math.abs(v)), 0);
const move = (x, y, z) => new THREE.Matrix4().makeRotationX(0.4).setPosition(x, y, z).toArray();
/** The same rows, whatever their order. */
const rows = (values, width) => {
  const list = [];
  for (let i = 0; i < values.length; i += width) list.push(Array.from(values.slice(i, i + width), (v) => v.toFixed(4).replace('-0.0000', '0.0000')).join());
  return list.sort();
};
const sameRows = (width) => (got, want) => {
  const [a, b] = [rows(got, width), rows(want, width)];
  if (a.length !== b.length) return `${a.length} rows, not ${b.length}`;
  const at = a.findIndex((row, i) => row !== b[i]);
  return at < 0 ? '' : `row ${at} is ${a[at]}, not ${b[at]}`;
};
/** Different triangles for the same solid. */
const sameSolid = async (got, want, tolerance) => {
  const [a, b] = [await crater.inspect(got), await crater.inspect(want)];
  return difference([a.closed, a.volume, a.area, a.size], [b.closed, b.volume, b.area, b.size], tolerance);
};
/** The same division, whatever number each part has. */
const samePartition = (got, want) => {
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
const mostly = (part) => (got, want, tolerance) => {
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
    checked++;
    const result = (api) => run(api).then((value) => ({ value }), (error) => ({ code: error.code, message: error.message }));
    const [got, want] = [await result(gpu), await result(crater)];
    if (refused(what.split(',')[0], got.code)) return;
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
  for (const name of ['remesh', 'volumes', 'isolines', 'geodesicPath', 'outerShell']) if (name in gpu) problems.push(`${name} exists, but only the CPU has it`);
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
      const got = await Promise.race([call(gpu).then((value) => ({ value }), (error) => ({ error })), new Promise((done) => setTimeout(done, 5000, { hangs: true }))]);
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
