/** Settings on the GPU: the result of the CPU, or an error that says that only the CPU has them. Both ways of calling: `gpu` and `gpu.mesh(…).resident`. */
import * as crater from '@uverse.dev/crater';
import { toMeshData } from '@uverse.dev/crater/three';
import * as THREE from 'three/webgpu';
import { shapes } from '../shapes.mjs';
import { difference, numbers, refused, spread } from './meshes.js';
import { mostly, samePartition, sameRows, sameSolid } from './operations.js';

const bare = ({ positions, indices }) => ({ positions, indices });
const at = (mesh, x, y = 0, z = 0) => ({ mesh, matrix: new THREE.Matrix4().makeTranslation(x, y, z).toArray() });
const moves = (got, want, tolerance) => difference(got.matrix, want.matrix, tolerance);
const curves = (got, want, tolerance) => Object.keys(want).map((key) => { const wrong = mostly(0.002)(got[key], want[key], tolerance); return wrong && `${key}: ${wrong}`; }).find(Boolean) ?? '';

export async function compareEverySetting(gpu, problems) {
  const random = numbers(31);
  const box = bare(await crater.weld(bare(toMeshData(new THREE.BoxGeometry(1, 1, 1))), 1e-6));
  const ball = bare(await crater.weld(bare(toMeshData(shapes.sphere())), 1e-6));
  const plane = await crater.shape('plane', { width: 2, depth: 2, segments: 8 });
  const flat = bare(plane);
  const rough = { ...ball, positions: ball.positions.map((v) => v + (random() - 0.5) * 0.02) };
  const extra = (mesh, ...more) => ({ ...mesh, indices: Uint32Array.of(...mesh.indices, ...more) });
  const fin = { positions: Float32Array.of(...box.positions, 2, 0.2, 0.1), indices: Uint32Array.of(...box.indices, box.indices[0], box.indices[1], box.positions.length / 3) };
  const [first, second, third] = box.indices;
  const doubled = extra(box, second, first, third, first, second, third);
  const line = extra(box, 0, 0, 1);
  const holed = { ...box, indices: box.indices.slice(6), materials: Uint32Array.from({ length: 10 }, (_, t) => (t === 3 ? 1 : 5)) };
  const cloud = spread(500, 2, random);
  const scan = await crater.merge([{ mesh: ball, matrix: new THREE.Matrix4().makeRotationZ(0.05).setPosition(0.02, 0, 0).toArray() }]).then(({ positions }) => positions);
  // Two loose triangles, joined by one without area.
  const bridge = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 3, 1, 0), indices: Uint32Array.of(0, 1, 2, 1, 3, 4, 3, 4, 5) };
  const field = await crater.distanceField(box, { size: [6, 6, 6] });
  const open = { ...box, indices: box.indices.slice(6) };
  const turned = { ...rough, indices: Uint32Array.of(rough.indices[1], rough.indices[0], ...rough.indices.subarray(2)) };

  const all = [];
  const add = (name, args, tolerance = 0, same = difference) => all.push({ name, args, tolerance, same });
  for (const options of [{ branching: 'free' }, { branching: 'fixed' }]) add('smooth', [fin, options], 1e-4);
  for (const options of [{ conflicting: 'free' }, { conflicting: 'fixed' }]) add('smooth', [turned, options], 1e-4);
  const wavy = { ...flat, positions: flat.positions.map((v, i) => (i % 3 === 1 ? (random() - 0.5) * 0.3 : v)) };
  for (const maxBend of [5, 25]) add('smooth', [wavy, { borders: 'slide', maxBend }], 1e-4);
  add('smooth', [rough, { flat: 'free' }], 1e-4);
  add('smooth', [rough, { iterations: 20, stopBelow: 1 }], 1e-4);
  for (const irregular of ['keep', 'stop']) add('subdivide', [fin, { irregular }], 1e-4);
  for (const crossings of ['none', 'boxes', 'exact']) add('offset', [box, -0.8, { crossings }], 1e-6);
  for (const normals of ['layers', 'source', 'none']) {
    add('offset', [plane, 0.1, { normals }], 1e-6);
    add('thicken', [plane, 0.1, 'both', { normals }], 1e-6);
  }
  add('offset', [await crater.merge([box, at(box, 1.05)]).then(bare), 0.1, { stopOnCrossing: true }]);
  add('offset', [box, 0.1, { stopOnCrossing: true }], 1e-6);
  for (const walls of ['sharp', 'shared']) add('thicken', [plane, 0.1, 'both', { walls }], 1e-6);
  for (const duplicates of ['keep', 'same', 'any']) add('weld', [doubled, 0, { duplicates }]);
  for (const flatBelow of [0, -1]) add('weld', [line, 0, { flatBelow }]);
  add('weld', [ball, 0, { flatBelow: 0.001 }]);
  add('weld', [await crater.extract(box, [0], { keepVertices: true }), 0, { keepUnused: true }]);
  add('extract', [box, [3, 5], { keepVertices: true }]);
  for (const holeMaterial of ['common', 'lowest', 'same']) add('repair', [holed, { holes: 'flat', holeMaterial }]);
  add('repair', [holed, { holes: 'flat', maxHoleEdges: 3 }]);
  add('repair', [holed, { holes: 'flat', maxHoleEdges: 3, strict: true }]);
  add('repair', [doubled, { duplicates: 'stop' }]);
  add('repair', [extra(box, first, second, third), { holes: 'none', duplicates: 'keep' }]);
  add('repair', [open, { holes: 'none', join: false }]);
  add('curvature', [rough, { details: true }], 1e-2, curves);
  add('curvature', [rough, { details: true, flatBelow: 10 }], 1e-2, curves);
  for (const options of [{ edgesOnly: true }, { edgesOnly: true, flat: 'skip' }]) {
    for (const mesh of [bridge, flat]) {
      add('geodesicDistances', [mesh, [0], options], 1e-5);
      add('nearestSources', [mesh, [0], options]);
      add('geodesicPath', [mesh, 0, 4, { exact: false, details: true, ...options }], 1e-5);
    }
  }
  add('geodesicPath', [rough, 0, 300, { exact: false, details: true }], 1e-4);
  add('distanceField', [box, { size: [7, 7, 7], triangles: true }], 1e-5, (got, want, tolerance) => difference(got.values, want.values, tolerance) || (got.triangles?.length === want.triangles.length ? '' : 'no triangles'));
  for (const self of [true, false]) add('vertexNeighbors', [ball, { rings: 2, self }]);
  for (const relativeTolerance of [0, 0.01]) add('collisions', [box, at(box, 1.001), { relativeTolerance }], 0, sameRows(2));
  add('convexHull', [[...cloud, NaN, 0, 0], { invalid: 'skip' }], 1e-6, sameSolid);
  add('convexHull', [[...cloud, NaN, 0, 0]]);
  add('convexHull', [[...cloud, ...cloud.slice(0, 9)], { duplicates: 'stop' }]);
  add('estimateNormals', [ball.positions, { neighbors: 8, unoriented: true }], 5e-3, (got, want) => { let off = 0; for (let i = 0; i < want.length; i += 3) if (Math.abs(got[i] * want[i] + got[i + 1] * want[i + 1] + got[i + 2] * want[i + 2]) < 0.999) off++; return off > want.length / 3 / 100 ? `${off} normals differ` : ''; });
  add('deform', [ball, [0, 200], [0, 1.4, 0, ...ball.positions.subarray(600, 603)], { absoluteTolerance: 1e-7, tolerance: 1e-7, iterations: 5000 }], 3e-3);
  for (const options of [{ minPoints: 1e6 }, { degenerate: 0.9999 }, { minMove: 10, minTurn: 180 }, { allowMirrored: true }, { stopBelow: 10 }]) add('align', [scan, ball, { method: 'points', ...options }], 5e-3, moves);
  for (const options of [{ maxTurnStep: 0.001 }, { maxMoveStep: 1e-9 }, { rank: 0.9999 }]) add('align', [scan, ball, options], 5e-3, moves);
  for (const options of [{ minScale: 2, scaleLimit: 'clamp', iterations: 3 }, { minScale: 2 }, { minCorrelation: 0.99999999 }, { minScaleStep: 10, minMove: 10, minTurn: 180 }]) add('align', [scan, ball, { method: 'scaled', ...options }], 5e-3, moves);
  const back = ['rmsBToA', 'maxBToA'];
  const oneWay = (got, want, tolerance) => {
    if (![got, want].every((found) => back.every((name) => Number.isNaN(found[name])))) return 'there is a way back';
    const there = (found) => Object.fromEntries(Object.entries(found).filter(([name]) => !back.includes(name)));
    return difference(there(got), there(want), tolerance);
  };
  add('compare', [ball, at(box, 0.1), 2, { oneWay: true }], 1e-4, oneWay);
  add('compare', [ball, at(box, 0.1), 2, { oneWay: false }], 1e-4);
  for (const limits of [1e-6, 2]) add('orientedBox', [cloud, { tight: true, limits }], 1e-3, (got, want, tolerance) => difference(got.size[0] * got.size[1] * got.size[2], want.size[0] * want.size[1] * want.size[2], tolerance));
  const loose3 = { positions: Float32Array.of(...ball.positions, 9, 9, 9), indices: ball.indices };
  for (const keepUnused of [true, false]) add('simplify', [loose3, { ratio: 0.5, keepUnused }], 1e-4, (got, want) => (got.positions.length === want.positions.length && [got, want].every(({ positions }) => positions.includes(9) === keepUnused) ? '' : 'the unused point'));
  add('contains', [box, [0, 0, 0], { onSurface: 0.1 }]);
  for (const options of [{ branching: 'free' }, { conflicting: 'free' }, { minArea: 0.1 }, { blend: false }]) add('simplify', [ball, { ratio: 0.5, ...options }]);
  const limited = {
    align: [scan, ball], deform: [ball, [0, 9], [0, 1, 0, 0, -1, 0]], distanceField: [box, { size: [4, 4, 4] }], downsample: [cloud, 0.3], extract: [box, [1]], levelSet: [field, 0], merge: [[box, ball]], minkowskiSum: [box, ball],
    offset: [box, 0.1], repair: [box], segment: [box], segmentFrom: [box, [0]], thicken: [plane, 0.1, 'both'], uniquePoints: [cloud], vertexNeighbors: [ball], compare: [box, ball, 2], outliers: [cloud], subdivide: [box],
  };
  const same = { segment: samePartition, minkowskiSum: sameSolid, align: moves, levelSet: sameSolid };
  for (const limits of [0, 1e-12, 2]) for (const [name, args] of Object.entries(limited)) add(name, name === 'distanceField' ? [args[0], { ...args[1], limits }] : [...args, { limits }], 5e-3, same[name]);

  const outcome = (work) => Promise.resolve().then(work).then((value) => ({ value }), (error) => ({ code: error.code, message: error.message ?? String(error) }));
  const loose = new Set(['downsample', 'uniquePoints', 'outliers', 'convexHull', 'minkowskiSum', 'levelSet', 'merge', 'align', 'collisions', 'estimateNormals', 'compare', 'orientedBox']);
  const onlyCpu = new Set();
  let checked = 0;
  for (const { name, args, tolerance, same } of all) {
    const settings = args.find((arg) => arg && typeof arg === 'object' && Object.getPrototypeOf(arg) === Object.prototype && !arg.positions && !arg.mesh && !arg.values) ?? {};
    const what = `${name} ${JSON.stringify(settings)}`;
    const want = await outcome(() => crater[name](...args));
    const resident = async () => {
      const own = loose.has(name) ? undefined : gpu.mesh(args[0]);
      const place = own ? own.resident : gpu.resident;
      if (!place[name]) return own?.dispose();
      try {
        const found = await place[name](...(own ? args.slice(name === 'weld' ? 2 : 1) : args));
        const value = found && (await found.read());
        found?.dispose();
        return { value };
      } finally { own?.dispose(); }
    };
    for (const [where, work] of [['gpu', () => gpu[name](...args).then((value) => ({ value }))], ['resident', resident]]) {
      const found = await outcome(work);
      if (!found.message && !found.value) continue;
      const got = found.message ? found : found.value;
      if (refused(name, got.code)) continue;
      checked++;
      if (/on the CPU only/.test(got.message ?? '')) onlyCpu.add(`${name} ${Object.keys(settings)}`);
      else if (got.message || want.message) { if (!got.message || !want.message) problems.push(`${where}, ${what}: GPU: ${got.message ?? 'worked'}, CPU: ${want.message ?? 'worked'}`); }
      else { const wrong = await same(got.value, want.value, tolerance); if (wrong) problems.push(`${where}, ${what}: ${wrong}`); }
    }
  }
  if (String([...onlyCpu].sort()) !== 'compare limits,contains onSurface,estimateNormals neighbors,unoriented,outliers limits,simplify ratio,blend,simplify ratio,branching,simplify ratio,conflicting,simplify ratio,minArea') problems.push(`only on the CPU: ${[...onlyCpu].sort()}`);

  // `reject` looks at the mesh before the GPU starts, whatever it is asked to do.
  const values = [-1, 0, 0];
  const calls = {
    union: [open, box], subtract: [open, box], intersect: [open, box], booleanChain: [open, [{ operation: 'union', mesh: box }]], fieldBoolean: ['union', open, box], boolean: ['union', open, box], repair: [open], simplify: [open, { ratio: 0.5 }], split: [open, { point: [0, 0, 0], normal: [0, 1, 0] }, { cap: false }],
    slice: [open, { point: [0, 0, 0], normal: [0, 1, 0] }], raycast: [open, [0, 5, 0, 0, -1, 0], undefined], closestPoints: [open, values], contains: [open, values], signedDistances: [open, values], inspect: null, smooth: [open], subdivide: [open], offset: [open, 0.1],
    thicken: [open, 0.1, undefined], weld: [open, 0], orient: [open, { outwards: false }], merge: [[open, box]], extract: [open, [0]], deform: [open, [0], [0, 0, 0]], separate: [open], components: [open], segment: [open], segmentFrom: [open, [0]], curvature: [open], geodesicDistances: [open, [0]],
    geodesicPath: [open, 0, 1, { exact: false }], nearestSources: [open, [0]], collisions: [open, box], compare: [open, box, undefined], align: [scan, open], sharpEdges: [open, undefined], edges: [open], triangleNeighbors: [open], openEdges: [open], vertexNormals: [open], faceNormals: [open],
    sampleSurface: [open, 3, undefined], distanceField: [open, { signed: false, size: [3, 3, 3] }], vertexNeighbors: [open], writeMesh: [open, 'ply'], ply: [open],
  };
  const points = ['convexHull', 'minkowskiSum', 'minkowskiDifference', 'levelSet', 'orientedBox', 'shape', 'pointNeighbors', 'estimateNormals', 'downsample', 'uniquePoints', 'outliers'];
  const inner = ['fieldSurface', 'merger', 'pair', 'release', 'chained', 'cache', 'queue', 'alone', 'handle', 'cut', 'sphere'];
  const tools = [...inner, 'constructor', 'mesh', 'dispose', 'toMesh', 'live', 'moveVertices', 'prepare', 'inspect', 'read', 'update'];
  const withOwn = { simplify: 1, split: 2, orient: 1, distanceField: 1, geodesicPath: 3 };
  const methods = (object) => { const names = Object.getOwnPropertyNames(Object.getPrototypeOf(object)); return names.filter((name) => !['device', 'resident'].includes(name) && !Object.getOwnPropertyDescriptor(Object.getPrototypeOf(object), name).get); };
  const own = gpu.mesh(open);
  for (const [where, object] of Object.entries({ gpu, 'gpu.resident': gpu.resident, 'gpu.mesh': own, 'gpu.mesh.resident': own.resident })) {
    for (const name of methods(object)) {
      if (tools.includes(name) || points.includes(name)) continue;
      if (!calls[name]) { problems.push(`${where}.${name}: no test for reject`); continue; }
      const i = withOwn[name];
      const list = i ? [...calls[name].slice(0, i), { ...calls[name][i], reject: ['open'] }] : [...calls[name], { reject: ['open'] }];
      // A prepared Boolean looks at its meshes with the first cut.
      const got = await outcome(() => (name === 'boolean' ? object.boolean(...list).update() : object[name](...(where.startsWith('gpu.mesh') ? list.slice(name === 'weld' ? 2 : 1) : list))));
      if (refused(name, got.code)) continue;
      checked++;
      if (!/open edges/.test(got.message ?? '')) problems.push(`${where}.${name}: reject gives ${got.message ?? 'no error'}`);
    }
  }
  own.dispose();
  return checked;
}
