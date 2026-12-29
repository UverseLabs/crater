/** Every setting has an effect or a clear error, and `reject` works for every operation. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { BoxGeometry, Matrix4, SphereGeometry } from 'three';
import { SETTINGS } from '../dist/settings.js';
import { load } from '../dist/sync.js';
import { toMeshData } from '../dist/three.js';
import { settingsOf } from './settings-of.mjs';

const crater = await load();
const at = (mesh, x, y = 0, z = 0) => ({ mesh, matrix: new Matrix4().makeTranslation(x, y, z).toArray() });
const bare = ({ positions, indices }) => ({ positions, indices });
const box = bare(crater.weld(bare(toMeshData(new BoxGeometry(1, 1, 1))), 1e-6));
const ball = bare(crater.weld(bare(toMeshData(new SphereGeometry(1, 32, 16))), 1e-6));
const flat = bare(crater.shape('plane', { width: 2, depth: 2, segments: 8 }));
const without = (mesh, ...gone) => ({ ...mesh, indices: mesh.indices.filter((_, i) => !gone.includes(Math.floor(i / 3))) });
const sheet = bare(crater.shape('plane', { width: 1, depth: 1 }));
const open = without(box, 0, 1);
const small = crater.merge([{ mesh: ball, matrix: new Matrix4().makeScale(0.3, 0.3, 0.3).toArray() }]);
const count = (mesh) => mesh.indices.length / 3;
const vertices = (mesh) => mesh.positions.length / 3;
const fails = (work, about) => assert.throws(work, { name: 'CraterError', message: about });
const differ = (work, a, b) => assert.notDeepEqual(work(a), work(b));
const random = (seed) => () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
const noise = random(7);
const rough = { ...ball, positions: ball.positions.map((v) => v + noise() * 0.02) };
const cloud = Float32Array.from({ length: 900 }, noise);
const twice = Float32Array.of(...cloud, ...cloud.slice(0, 30));
const heights = Float64Array.from({ length: vertices(ball) }, (_, v) => ball.positions[v * 3 + 1]);
const turned = (degrees, x = 0) => new Matrix4().makeRotationZ((degrees * Math.PI) / 180).setPosition(x, 0, 0).toArray();
const moved = (points, matrix) => crater.merge([{ mesh: { positions: Float32Array.from(points), indices: Uint32Array.of(0, 1, 2) }, matrix }]).positions;
const lumpy = Float32Array.from(ball.positions, (v, i) => v * [1, 0.7, 0.4][i % 3] + (ball.positions[i - (i % 3)] > 0.5 ? 0.2 : 0));
const lump = { ...ball, positions: lumpy };
const scan = moved(lumpy, turned(8, 0.05));
/** Two squares that share an edge, folded back on each other. */
const fold = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 2, 0, 0.001), indices: Uint32Array.of(0, 1, 2, 0, 2, 3) };
const bow = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0), indices: Uint32Array.of(0, 1, 2, 0, 3, 4) };
const fin = { positions: Float32Array.of(...box.positions, 2, 0.2, 0.1), indices: Uint32Array.of(...box.indices, box.indices[0], box.indices[1], vertices(box)) };
const text = (words) => new TextEncoder().encode(words);

/** Too small limits stop every operation that has them, and larger ones change nothing. */
const limited = (work) => () => {
  fails(() => work({ limits: 1e-12 }), /./);
  fails(() => work({ limits: 0 }), /limits/);
  assert.deepEqual(work({ limits: 2 }), work({}));
};
const box2 = at(box, 0.5, 0.3, 0.2);
/** Close to `box`, but apart. */
const beside = at(box, 1.001);
const meeting = (work) => ({
  tolerance: () => differ(work, {}, { tolerance: 0.01 }),
  relativeTolerance: () => differ(work, {}, { relativeTolerance: 0.01 }),
});
const icp = (align) => ({
  minPoints: () => fails(() => align({ minPoints: 1e6 }), /./),
  minMove: () => assert.ok(align({ minMove: 10, minTurn: 180 }).iterations < align({}).iterations),
  minTurn: () => assert.ok(align({ minMove: 10, minTurn: 180 }).iterations < align({ minMove: 10, minTurn: 1e-9 }).iterations),
  stopBelow: () => assert.ok(align({ stopBelow: 10 }).iterations < align({}).iterations),
  degenerate: () => fails(() => align({ degenerate: 0.9999 }), /./),
  allowMirrored: () => align({ allowMirrored: true }),
});

/** For each operation and setting: what shows that it does something. */
const shown = {
  align: {
    ...icp((options) => crater.align(scan, lump, { method: 'points', ...options })),
    maxTurnStep: () => fails(() => crater.align(scan, lump, { maxTurnStep: 0.001 }), /./),
    maxMoveStep: () => fails(() => crater.align(scan, lump, { maxMoveStep: 1e-9 }), /./),
    rank: () => fails(() => crater.align(scan, lump, { rank: 0.9999 }), /./),
    scaleLimit: () => {
      const grown = scan.map((v) => v * 1.3);
      fails(() => crater.align(grown, lump, { method: 'scaled', minScale: 0.95 }), /./);
      const { scale } = crater.align(grown, lump, { method: 'scaled', minScale: 0.95, scaleLimit: 'clamp' });
      assert.ok(scale >= 0.9499, `${scale}`);
    },
    minScaleStep: () => assert.ok(crater.align(scan, lump, { method: 'scaled', minMove: 10, minTurn: 180, minScaleStep: 10 }).iterations < crater.align(scan, lump, { method: 'scaled', minMove: 10, minTurn: 180, minScaleStep: 1e-12 }).iterations),
    minCorrelation: () => fails(() => crater.align(scan, lump, { method: 'scaled', minCorrelation: 0.99999999 }), /./),
    limits: limited((options) => crater.align(scan, lump, options)),
  },
  alignPoints: {
    ...icp((options) => crater.alignPoints(scan, lumpy, { method: 'soft', ...options })),
    robust: () => differ((robust) => crater.alignPoints(scan, lumpy, { method: 'soft', iterations: 3, robustSize: 0.01, robust }).matrix, 'none', 'tukey'),
    robustSize: () => differ((robustSize) => crater.alignPoints(scan, lumpy, { method: 'soft', iterations: 3, robustSize }).matrix, 0.001, 1),
    samples: () => differ((samples) => crater.alignPoints(scan, lumpy, { method: 'soft', iterations: 3, samples }).matrix, 50, Infinity),
    minScale: () => fails(() => crater.alignPoints(scan, lumpy.map((v) => v / 2), { scale: true, minScale: 0.9 }), /./),
    maxScale: () => fails(() => crater.alignPoints(scan, lumpy.map((v) => v * 2), { scale: true, maxScale: 1.1 }), /./),
    limits: limited((options) => crater.alignPoints(scan, lumpy, { method: 'soft', ...options })),
  },
  booleanChain: {
    limits: () => fails(() => crater.booleanChain(box, [{ operation: 'union', mesh: box2 }], { limits: 1e-12 }), /./),
    tolerance: () => crater.booleanChain(box, [{ operation: 'union', mesh: box2 }], { tolerance: 1e-9 }),
    relativeTolerance: () => crater.booleanChain(box, [{ operation: 'union', mesh: box2 }], { relativeTolerance: 1e-9 }),
    flat: () => {
      const above = at(box, 0, 1);
      assert.ok(crater.inspect(crater.booleanChain(box, [{ operation: 'union', mesh: above }], { flat: 'areas' })).closed);
      fails(() => crater.booleanChain(box, [{ operation: 'union', mesh: above }], { flat: 'nothing' }), /flat/);
    },
  },
  collisions: { relativeTolerance: () => differ((options) => crater.collisions(box, beside, options), {}, { relativeTolerance: 0.01 }) },
  contacts: { first: () => assert.equal(crater.contacts(box, other, { first: true }).flat.length, 1), relativeTolerance: () => differ((options) => crater.contacts(box, beside, options), {}, { relativeTolerance: 0.01 }) },
  compare: {
    limits: limited((options) => crater.compare(box, ball, 2, options)),
    oneWay: () => {
      const [both, there] = [false, true].map((oneWay) => crater.compare(box, ball, 2, { oneWay }));
      assert.deepEqual([there.rms, there.max, there.rmsAToB, there.maxAToB], [both.rmsAToB, both.maxAToB, both.rmsAToB, both.maxAToB]);
      assert.ok(Number.isNaN(there.rmsBToA) && Number.isNaN(there.maxBToA) && there.maxAtMost >= there.max && there.mean !== both.mean);
    },
  },
  comparePoints: {
    samples: () => assert.ok(crater.comparePoints(cloud, scan, { samples: 20 }).usedA <= 20),
    pairs: () => {
      const { pairsAToB, pairsBToA } = crater.comparePoints(cloud, scan, { pairs: true, share: 0.5 });
      assert.equal(pairsAToB.points.length, 600);
      assert.equal(pairsBToA.distances.length, scan.length / 3);
      const used = pairsAToB.used.reduce((sum, used) => sum + used, 0);
      assert.ok(used >= 145 && used <= 155, `${used}`);
      const [a, b] = pairsAToB.points;
      assert.ok(Math.abs(Math.hypot(...[0, 1, 2].map((k) => cloud[a * 3 + k] - scan[b * 3 + k])) - pairsAToB.distances[0]) < 1e-5);
      assert.equal(crater.comparePoints(cloud, scan).pairsAToB, undefined);
    },
    limits: limited((options) => crater.comparePoints(cloud, scan, options)),
  },
  contains: {
    sheet: () => assert.deepEqual([...crater.contains(sheet, [0, -1, 0, 0, 1, 0], { sheet: true })], [1, 0]),
    onSurface: () => {
      const points = [0, 0, 0, 0.5, 0, 0, 0.4995, 0, 0, 0.5005, 0, 0, 2, 0, 0];
      const at = (onSurface) => [...crater.contains(box, points, { onSurface })];
      assert.deepEqual([at(0), at(0.001)], [[1, 2, 1, 0, 0], [1, 2, 2, 2, 0]]);
      assert.ok(!at(undefined).includes(2));
      fails(() => at(-1), /onSurface/);
    },
  },
  convexHull: {
    invalid: () => {
      const broken = Float32Array.of(...cloud, NaN, 0, 0);
      fails(() => crater.convexHull(broken), /./);
      assert.deepEqual(crater.convexHull(broken, { invalid: 'skip' }), crater.convexHull(cloud));
    },
    duplicates: () => (fails(() => crater.convexHull(twice, { duplicates: 'stop' }), /./), crater.convexHull(twice)),
  },
  convexHull2d: {
    invalid: () => {
      const square = [0, 0, 1, 0, 1, 1, 0, 1];
      fails(() => crater.convexHull2d([...square, NaN, 0]), /./);
      assert.equal(crater.convexHull2d([...square, NaN, 0], { invalid: 'skip' }).length, 4);
    },
    duplicates: () => {
      fails(() => crater.convexHull2d([0, 0, 1, 0, 1, 1, 0, 0], { duplicates: 'stop' }), /./);
      assert.equal(crater.convexHull2d([0, 0, 1, 0, 1, 1, 0, 0]).length, 3);
    },
  },
  curvature: {
    details: () => {
      const { kinds, shapeIndex, curvedness } = crater.curvature(ball, { details: true });
      assert.ok(kinds.filter((kind) => kind === 2).length > vertices(ball) * 0.9, 'a ball is a bump everywhere');
      assert.ok(shapeIndex.every((v) => v > 0.8 && v <= 1) && curvedness.every((v) => v > 0.8 && v < 1.3));
      assert.equal(crater.curvature(ball).kinds, undefined);
      assert.ok(crater.curvature({ ...ball, indices: ball.indices.toReversed() }, { details: true }).kinds.filter((kind) => kind === 3).length > vertices(ball) * 0.9);
    },
    flatBelow: () => {
      assert.ok(crater.curvature(ball, { details: true, flatBelow: 10 }).kinds.every((kind) => kind === 1));
      fails(() => crater.curvature(ball, { flatBelow: 10 }), /details/);
    },
  },
  curvatureDirections: {
    areas: () => differ((options) => crater.curvatureDirections(rough, options), { areas: 'voronoi' }, { areas: 'barycentric' }),
    roundBelow: () => differ((options) => crater.curvatureDirections(rough, options), {}, { roundBelow: 10 }),
    limits: limited((options) => crater.curvatureDirections(rough, options)),
  },
  deform: Object.fromEntries(Object.entries({
    iterations: { iterations: 1 }, tolerance: { tolerance: 0.5 }, absoluteTolerance: { absoluteTolerance: 100 },
  }).map(([name, options]) => [name, () => differ((options) => crater.deform(ball, [0, 1, 40], [0, 2, 0, 0, 1.2, 0.3, ...ball.positions.subarray(120, 123)], options).positions, {}, options)])),
  distance: {
    limits: limited((options) => crater.distance(box, at(ball, 3), options)),
    exact: () => {
      const places = Array.from({ length: 20 }, (_, i) => ({ mesh: ball, matrix: turned(20 * i + 7, 2.3 + i / 100) }));
      const [usual, exact] = [false, true].map((exact) => places.map((place) => crater.distance(ball, place, { exact }).distance));
      assert.ok(exact.every((distance, i) => Math.abs(distance - usual[i]) < 1e-12), 'the same place');
      assert.notDeepEqual(exact, usual, 'the last digits differ');
      // This distance is a sum of powers of two, so it has to come out exactly.
      assert.equal(crater.distance(box, at(box, 1.375), { exact: true }).distance, 0.375);
    },
    tolerance: () => {
      assert.equal(crater.distance(box, beside).touching, false);
      assert.equal(crater.distance(box, beside, { tolerance: 0.01 }).touching, true);
    },
  },
  distanceField: {
    triangles: () => {
      const { triangles, values } = crater.distanceField(box, { size: [5, 5, 5], triangles: true });
      assert.equal(triangles.length, values.length);
      assert.ok(triangles.every((t) => t < 12));
      assert.equal(crater.distanceField(box, { size: [5, 5, 5] }).triangles, undefined);
    },
    limits: limited((options) => crater.distanceField(box, { size: [4, 4, 4], ...options })),
  },
  downsample: { limits: limited((options) => crater.downsample(cloud, 0.3, options)) },
  estimateNormals: { unoriented: () => differ((options) => crater.estimateNormals(ball.positions, { neighbors: 8, ...options }), {}, { unoriented: true }) },
  extract: {
    keepVertices: () => {
      const part = crater.extract(box, [3, 5], { keepVertices: true });
      assert.deepEqual(part.positions, box.positions);
      assert.deepEqual([...part.indices], [...box.indices.subarray(9, 12), ...box.indices.subarray(15, 18)]);
      assert.ok(vertices(crater.extract(box, [3, 5])) < vertices(box));
    },
    limits: limited((options) => crater.extract(box, [1], options)),
  },
  fitPoints: {
    allowMirrored: () => {
      const mirrored = lumpy.map((v, i) => (i % 3 === 0 ? -v : v));
      fails(() => crater.fitPoints(lumpy, mirrored), /./);
      assert.ok(crater.fitPoints(lumpy, mirrored, { allowMirrored: true }).rms > 0.01);
    },
    degenerate: () => fails(() => crater.fitPoints(lumpy, scan, { degenerate: 0.9999 }), /./),
    minScale: () => fails(() => crater.fitPoints(lumpy, scan, { scale: true, minScale: 2 }), /./),
    maxScale: () => fails(() => crater.fitPoints(lumpy, scan, { scale: true, maxScale: 0.5 }), /./),
    scaleLimit: () => assert.ok(Math.abs(crater.fitPoints(lumpy, scan, { scale: true, minScale: 2, scaleLimit: 'clamp' }).scale - 2) < 1e-6),
    minCorrelation: () => fails(() => crater.fitPoints(lumpy, cloud.slice(0, lumpy.length).length === lumpy.length ? cloud.slice(0, lumpy.length) : Float32Array.from(lumpy, noise), { scale: true, minCorrelation: 0.99 }), /./),
    limits: () => {
      limited((options) => crater.fitPoints(lumpy, scan, { scale: true, ...options }))();
      fails(() => crater.fitPoints(lumpy, scan, { limits: 2 }), /needs `scale`/);
    },
  },
  fromPolygons: {
    maxDent: () => {
      const bent = { points: [0, 0, 0, 1, 0, 0, 1, 1, 0.01, 0, 1, 0], sizes: [4], corners: [0, 1, 2, 3] };
      fails(() => crater.fromPolygons(bent, { bent: false }), /./);
      assert.equal(count(crater.fromPolygons(bent, { bent: false, maxDent: 0.1 })), 2);
    },
    limits: limited((options) => crater.fromPolygons({ points: [0, 0, 0, 1, 0, 0, 1, 1, 0], sizes: [3], corners: [0, 1, 2] }, options)),
  },
  geodesicDistances: {
    edgesOnly: () => {
      const [across, along] = [false, true].map((edgesOnly) => crater.geodesicDistances(flat, [0], { edgesOnly }));
      assert.ok(along.every((d, v) => d >= across[v] - 1e-6) && along.some((d, v) => d > across[v] + 1e-3));
    },
    flat: () => {
      // A flat triangle joins two loose squares.
      const two = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 3, 1, 0), indices: Uint32Array.of(0, 1, 2, 1, 3, 4, 3, 4, 5) };
      assert.equal(crater.geodesicDistances(two, [0], { edgesOnly: true, flat: 'skip' })[4], Infinity);
      assert.equal(crater.geodesicDistances(two, [0], { edgesOnly: true })[4], 3);
    },
  },
  geodesicPath: {
    edgesOnly: () => {
      const path = (options) => crater.geodesicPath(flat, 0, 50, { exact: false, details: true, ...options });
      assert.ok(path({ edgesOnly: true }).kinds.every((kind) => kind === 0));
      assert.ok(path({ edgesOnly: true }).distance >= path().distance);
    },
    flat: () => {
      const line = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 3, 1, 0), indices: Uint32Array.of(0, 1, 2, 1, 3, 4, 3, 4, 5) };
      assert.equal(crater.geodesicPath(line, 0, 4, { exact: false, edgesOnly: true, flat: 'skip' }), null);
      assert.ok(crater.geodesicPath(line, 0, 4, { exact: false, edgesOnly: true }));
    },
  },
  nearestSources: {
    exact: () => assert.equal(crater.nearestSources(flat, [0, 80], { exact: true }).length, 81),
    edgesOnly: () => assert.equal(crater.nearestSources(flat, [0, 80], { edgesOnly: true }).length, 81),
    flat: () => {
      const line = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 3, 1, 0), indices: Uint32Array.of(0, 1, 2, 1, 3, 4, 3, 4, 5) };
      assert.equal(crater.nearestSources(line, [0], { edgesOnly: true, flat: 'skip' })[4], -1);
    },
  },
  imprint: { ...meeting((options) => crater.imprint(box, beside, options)), flat: () => differ((flat) => crater.imprint(box, at(box, 0.5, 1), { flat }), 'ignore', 'areas'), limits: limited((options) => crater.imprint(box, box2, options)) },
  intersectionLines: {
    ...meeting((options) => crater.intersectionLines(box, at(box, 0.5, 1.001), options)),
    flat: () => {
      differ((flat) => crater.intersectionLines(box, at(box, 0.5, 1), { flat }), 'ignore', 'all');
      fails(() => crater.intersectionLines(box, box2, { flat: 'areas' }), /flat/);
    },
    limits: limited((options) => crater.intersectionLines(box, box2, options)),
  },
  intersectionNetwork: { ...meeting((options) => crater.intersectionNetwork([box, at(box, 0.5, 1.001)], options)), flat: () => {
    const net = (flat) => crater.intersectionNetwork([sheet, at(sheet, 0.5, 0, 0.5)], { flat });
    assert.deepEqual(net('ignore').areas, []);
    const areas = net('areas').areas;
    assert.ok(areas.length > 0 && areas.every(({ meshes, points }) => String(meshes) === '0,1' && points.length >= 9));
    differ(net, 'areas', 'all');
  }, limits: limited((options) => crater.intersectionNetwork([box, box2], options)) },
  isolines: {
    flatEdges: () => differ((flatEdges) => crater.isolines(flat, new Float64Array(81), [0], { flatEdges }), false, true),
    tolerance: () => differ((tolerance) => crater.isolines(ball, heights, [heights[40] + 1e-4], { tolerance }), 0, 1e-3),
    limits: limited((options) => crater.isolines(ball, heights, [0.1], options)),
  },
  isobands: {
    limits: limited((options) => crater.isobands(ball, heights, [-2, 0.1, 2], options)),
  },
  levelSet: { limits: limited((options) => crater.levelSet(crater.distanceField(box, { size: [6, 6, 6] }), 0, options)) },
  measure: {
    crossings: () => {
      const both = crater.merge([box, box2]);
      const { crossings, crossingKinds } = crater.measure(both, { crossings: true });
      assert.ok(crossings.length > 0 && crossingKinds.length * 2 === crossings.length && crossingKinds.includes(0) && crossingKinds.every((kind) => [0, 1, 2].includes(kind)));
      assert.equal(crater.measure(box, { crossings: true }).crossings.length, 0);
      assert.equal(crater.measure(both).crossings, undefined);
    },
    limits: limited((options) => crater.measure(box, { crossings: true, ...options })),
  },
  merge: { limits: limited((options) => crater.merge([box, ball], options)) },
  minkowski: { limits: limited((options) => crater.minkowskiSum(box, ball, options)) },
  offset: {
    crossings: () => {
      const inwards = (crossings) => crater.offset(box, -0.8, { crossings });
      assert.equal(inwards('none').crossings.length, 0);
      assert.ok(inwards('boxes').crossings.length > 0);
      assert.ok(inwards('boxes').crossingKinds.every((kind) => kind === 255));
      assert.equal(inwards('exact').crossingKinds.length * 2, inwards('exact').crossings.length);
    },
    stopOnCrossing: () => {
      const thin = crater.merge([box, at(box, 1.05)]);
      fails(() => crater.offset(thin, 0.1, { stopOnCrossing: true }), /./);
      assert.ok(crater.offset(thin, 0.1).crossings.length > 0);
      crater.offset(box, 0.1, { stopOnCrossing: true });
    },
    normals: () => {
      const smooth = { ...ball, normals: crater.vertexNormals(ball) };
      assert.equal(crater.offset(smooth, 0.1, { normals: 'none' }).normals, undefined);
      assert.ok(crater.offset(smooth, 0.1, { normals: 'source' }).normals);
    },
    limits: limited((options) => crater.offset(box, 0.1, options)),
  },
  thicken: {
    crossings: () => assert.equal(crater.thicken(open, 3, 'both', { crossings: 'none' }).crossings.length, 0),
    stopOnCrossing: () => fails(() => crater.thicken(open, 3, 'both', { stopOnCrossing: true }), /./),
    normals: () => assert.equal(crater.thicken({ ...flat, normals: crater.vertexNormals(flat) }, 0.1, 'both', { normals: 'none' }).normals, undefined),
    walls: () => assert.ok(vertices(crater.thicken({ ...flat, normals: crater.vertexNormals(flat) }, 0.1, 'both', { walls: 'shared' })) < vertices(crater.thicken({ ...flat, normals: crater.vertexNormals(flat) }, 0.1))),
    limits: limited((options) => crater.thicken(flat, 0.1, 'both', options)),
  },
  orientedBox: {
    limits: () => {
      fails(() => crater.orientedBox(ball, { tight: true, limits: 1e-6 }), /limit/);
      assert.deepEqual(crater.orientedBox(ball, { tight: true, limits: 2 }), crater.orientedBox(ball, { tight: true }));
      fails(() => crater.orientedBox(ball, { limits: 2 }), /needs `tight`/);
    },
  },
  outerShell: {
    fill: () => {
      const nested = crater.merge([box, { mesh: box, matrix: new Matrix4().makeScale(0.5, 0.5, 0.5).toArray() }]);
      const volume = (fill) => crater.inspect(crater.outerShell(nested, { fill })).volume;
      assert.ok(Math.abs(volume('winding') - 1) < 1e-5);
      assert.ok(Math.abs(volume('parity') - 0.875) < 1e-5);
    },
    flat: () => {
      crater.outerShell(crater.merge([box, box2]), { fill: 'winding', flat: 'all' });
      fails(() => crater.outerShell(crater.merge([box, box2]), { fill: 'winding', flat: 'nothing' }), /flat/);
    },
    tolerance: () => crater.outerShell(crater.merge([box, box2]), { fill: 'winding', tolerance: 1e-9 }),
    relativeTolerance: () => crater.outerShell(crater.merge([box, box2]), { fill: 'winding', relativeTolerance: 1e-9 }),
    limits: () => {
      limited((options) => crater.outerShell(crater.merge([box, box2]), { fill: 'winding', ...options }))();
      fails(() => crater.outerShell(box, { limits: 2 }), /needs `fill`/);
    },
  },
  outliers: { limits: limited((options) => crater.outliers(cloud, options)) },
  readMesh: {
    polygons: () => {
      const dart = text('v 0 0 0\nv 2 -1 0\nv 0.5 0 0\nv 2 1 0\nf 1 2 3 4\n');
      fails(() => crater.readMesh(dart, { polygons: 'stop' }), /./);
      assert.equal(count(crater.readMesh(dart)), 2);
      const area = (options) => crater.inspect(crater.readMesh(dart, options)).area;
      assert.ok(area({ polygons: 'cut' }) <= area({ polygons: 'fan' }));
    },
    weld: () => assert.ok(vertices(crater.readMesh(crater.writeMesh(box, 'stl'), { weld: true })) === 8 && vertices(crater.readMesh(crater.writeMesh(box, 'stl'))) === 36),
    strict: () => {
      const half = text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\nf 2 4 3\n');
      fails(() => crater.readMesh(half, { strict: true }), /./);
      assert.equal(count(crater.readMesh(half)), 2);
    },
    ignoreTrailing: () => {
      const longer = Uint8Array.of(...crater.writeMesh(box, 'stl'), 1, 2, 3);
      fails(() => crater.readMesh(longer), /./);
      assert.equal(count(crater.readMesh(longer, { ignoreTrailing: true })), 12);
    },
    limits: limited((options) => crater.readMesh(crater.writeMesh(box, 'stl'), options)),
  },
  reconstruct: {
    duplicates: () => {
      const [points, normals] = [twiceBall, twiceBall];
      fails(() => crater.reconstruct(points, normals, 16, { duplicates: 'stop' }), /./);
      crater.reconstruct(points, normals, 16);
      crater.reconstruct(points, normals, 16, { duplicates: 'keep' });
    },
    details: () => {
      const { sources, rms, max, positions } = crater.reconstruct(ball.positions, ball.positions, 24, { details: true });
      assert.equal(sources.offsets.length, positions.length / 3 + 1);
      // The weighted middle of its points lies near each vertex.
      for (let v = 0; v < positions.length / 3; v++) {
        const middle = [0, 0, 0];
        let sum = 0;
        for (let i = sources.offsets[v]; i < sources.offsets[v + 1]; i++) {
          sum += sources.weights[i];
          for (let k = 0; k < 3; k++) middle[k] += sources.weights[i] * ball.positions[sources.points[i] * 3 + k];
        }
        assert.ok(Math.hypot(...middle.map((m, k) => m / sum - positions[v * 3 + k])) < 0.3);
      }
      assert.ok(rms > 0 && rms <= max && max < 0.1, `${rms} ${max}`);
      assert.equal(crater.reconstruct(ball.positions, ball.positions, 24).sources, undefined);
    },
    level: () => {
      const size = (level) => crater.inspect(crater.reconstruct(ball.positions, ball.positions, 24, { level })).volume;
      assert.ok(size(0.1) > size(0) * 1.1, `${size(0.1)} ${size(0)}`);
    },
    degenerateScale: () => differ((degenerateScale) => crater.reconstruct([0, 0, 0], [0, 1, 0], 8, { degenerateScale }), 1, 3),
    limits: limited((options) => crater.reconstruct(ball.positions, ball.positions, 16, options)),
  },
  remesh: {
    creases: () => assert.ok(crater.inspect(crater.remesh(box, { edgeLength: 0.2, creases: 'ignore' })).volume < crater.inspect(crater.remesh(box, { edgeLength: 0.2 })).volume - 1e-3),
    flips: () => differ((flips) => crater.remesh(rough, { edgeLength: 0.3, flips }), 'close', 'free'),
    splitAbove: () => differ((splitAbove) => crater.remesh(ball, { edgeLength: 0.2, splitAbove }), 1.3, 2),
    collapseBelow: () => differ((collapseBelow) => crater.remesh(ball, { edgeLength: 0.2, collapseBelow }), 0.3, 0.8),
    maxTurn: () => differ((maxTurn) => crater.remesh(rough, { edgeLength: 0.4, maxTurn }), 1, 90),
    strength: () => differ((strength) => crater.remesh(ball, { edgeLength: 0.2, strength }), 0.1, 0.9),
    limits: () => {
      limited((options) => crater.remesh(ball, { edgeLength: 0.3, protect: [0], ...options }))();
      fails(() => crater.remesh(ball, { edgeLength: 0.3, limits: 2 }), /needs `protect` or `regions`/);
    },
  },
  repair: {
    join: () => {
      const { front, back } = crater.split(box, { point: [0, 0, 0], normal: [1, 0, 0] }, { cap: false });
      const halves = bare(crater.merge([front, back]));
      assert.ok(crater.repair(halves, { holes: 'none' }).closed);
      fails(() => crater.repair(halves, { join: false, stitch: 0.1 }), /join/);
      crater.repair(halves, { holes: 'none', join: false });
    },
    maxHoleEdges: () => {
      const { front } = crater.split(ball, { point: [0, 0, 0], normal: [0, 1, 0] }, { cap: false });
      assert.equal(crater.repair(front, { holes: 'flat' }).closed, true);
      assert.equal(crater.repair(front, { holes: 'flat', maxHoleEdges: 8 }).closed, false);
      fails(() => crater.repair(front, { maxHoleEdges: 8 }), /flat/);
    },
    strict: () => {
      const { front } = crater.split(ball, { point: [0, 0, 0], normal: [0, 1, 0] }, { cap: false });
      fails(() => crater.repair(front, { holes: 'flat', strict: true, maxHoleEdges: 8 }), /./);
    },
    holeMaterial: () => {
      const paint = Uint32Array.from({ length: 10 }, (_, t) => (t === 3 ? 1 : 5));
      const filled = (holeMaterial) => { const { mesh, sources } = crater.repair({ ...open, materials: paint }, { holes: 'flat', holeMaterial }); return mesh.materials.filter((_, t) => sources[t] < 0); };
      assert.deepEqual([...filled('common')], [5, 5]);
      assert.deepEqual([...filled('lowest')], [1, 1]);
      assert.deepEqual([...filled('same')], [], 'the hole stays open');
      fails(() => crater.repair({ ...open, materials: paint }, { holes: 'flat', holeMaterial: 'same', strict: true }), /./);
    },
    duplicates: () => {
      const double = { ...box, indices: Uint32Array.of(...box.indices, ...box.indices.subarray(0, 3)) };
      fails(() => crater.repair(double, { duplicates: 'stop' }), /./);
      assert.equal(count(crater.repair(double, { holes: 'none', duplicates: 'keep' }).mesh), 13);
      assert.equal(count(crater.repair(double).mesh), 12);
      fails(() => crater.repair(double, { duplicates: 'keep' }), /flat/);
    },
    limits: limited((options) => crater.repair(box, options)),
  },
  sampleSurface: {
    attempts: () => differ((attempts) => crater.sampleSurface(box, 500, 0, { minDistance: 0.12, attempts }), 1, 32),
    exactCount: () => {
      fails(() => crater.sampleSurface(box, 5000, 0, { minDistance: 0.2, exactCount: true }), /./);
      fails(() => crater.sampleSurface(box, 5, 0, { exactCount: true }), /minDistance/);
    },
  },
  segment: { limits: limited((options) => crater.segment(box, options)) },
  segmentFrom: { limits: limited((options) => crater.segmentFrom(box, [0], options)) },
  selfCollisions: {
    skip: () => assert.ok(crater.selfCollisions(box, { skip: 'none' }).length > crater.selfCollisions(box, { skip: 'edge' }).length),
    flat: () => differ((flat) => crater.selfCollisions(crater.merge([box, at(box, 0.5, 1)]), { flat }), 'ignore', 'touch'),
    ...meeting((options) => crater.selfCollisions(crater.merge([box, beside]), options)),
  },
  selfIntersectionLines: {
    skip: () => differ((skip) => crater.selfIntersectionLines(box, { skip }), 'corner', 'none'),
    flat: () => differ((flat) => crater.selfIntersectionLines(crater.merge([box, at(box, 0.5, 1)]), { flat }), 'ignore', 'all'),
    ...meeting((options) => crater.selfIntersectionLines(crater.merge([box, at(box, 0.5, 1.001)]), options)),
    limits: limited((options) => crater.selfIntersectionLines(crater.merge([box, box2]), options)),
  },
  selfImprint: {
    skip: () => crater.selfImprint(crater.merge([box, box2]), { skip: 'edge' }),
    flat: () => differ((flat) => crater.selfImprint(crater.merge([box, at(box, 0.5, 1)]), { flat }), 'ignore', 'areas'),
    ...meeting((options) => crater.selfImprint(crater.merge([box, beside]), options)),
    limits: limited((options) => crater.selfImprint(crater.merge([box, box2]), options)),
  },
  smooth: {
    branching: () => differ((branching) => crater.smooth(fin, { branching }), 'fixed', 'free'),
    conflicting: () => differ((conflicting) => crater.smooth({ ...rough, indices: Uint32Array.of(rough.indices[1], rough.indices[0], ...rough.indices.subarray(2)) }, { conflicting }), 'fixed', 'free'),
    flat: () => {
      // The third corner of one triangle moves onto the line between the others.
      const [a, b, c] = [...rough.indices.subarray(300, 303)].map((v) => v * 3);
      const positions = rough.positions.slice();
      for (let k = 0; k < 3; k++) (positions[a + k] = Math.round(positions[a + k] * 64) / 64), (positions[b + k] = Math.round(positions[b + k] * 64) / 64);
      for (let k = 0; k < 3; k++) positions[c + k] = (positions[a + k] + positions[b + k]) / 2;
      differ((flat) => crater.smooth({ ...rough, positions }, { flat }), 'fixed', 'free');
    },
    maxBend: () => differ((maxBend) => crater.smooth({ ...flat, positions: flat.positions.map((v, i) => (i % 3 === 1 ? noise() * 0.3 : v)) }, { borders: 'slide', maxBend }), 0.01, 90),
    stopBelow: () => differ((stopBelow) => crater.smooth(rough, { iterations: 20, stopBelow }), 0, 1),
  },
  subdivide: {
    irregular: () => (fails(() => crater.subdivide(fin, { irregular: 'stop' }), /./), crater.subdivide(fin)),
    limits: () => fails(() => crater.subdivide(box, { limits: 0 }), /limits/),
  },
  triangulate: {
    maxPoints: () => assert.ok(crater.triangulate([0, 0, 1, 0, 1, 1, 0, 1], [], { maxArea: 0.001, maxPoints: 5 }).points.length / 2 <= 9),
    strict: () => {
      fails(() => crater.triangulate([0, 0, 1, 0, 1, 1, 0, 1], [], { maxArea: 0.001, maxPoints: 5, strict: true }), /./);
      fails(() => crater.triangulate([0, 0, 1, 0, 1, 1, 0, 1], [], { strict: true }), /minAngle/);
    },
    limits: limited((options) => crater.triangulate([0, 0, 1, 0, 1, 1, 0, 1], [], options)),
  },
  triangulatePoints: {
    duplicates: () => (fails(() => crater.triangulatePoints([0, 0, 1, 0, 1, 1, 0, 0], { duplicates: 'stop' }), /./), assert.equal(crater.triangulatePoints([0, 0, 1, 0, 1, 1, 0, 0]).length, 3)),
    limits: limited((options) => crater.triangulatePoints([0, 0, 1, 0, 1, 1, 0, 1], options)),
  },
  uniquePoints: { limits: limited((options) => crater.uniquePoints(twice, options)) },
  vertexNeighbors: {
    self: () => {
      const { offsets, vertices: near, hops } = crater.vertexNeighbors(ball, { rings: 2, self: true });
      for (let v = 0; v < offsets.length - 1; v++) assert.ok(near.subarray(offsets[v], offsets[v + 1]).includes(v));
      assert.equal(hops.filter((hop) => hop === 0).length, offsets.length - 1);
      assert.deepEqual([...new Set(crater.vertexNeighbors(ball, { rings: 2 }).hops)].sort(), [1, 2]);
    },
    limits: limited((options) => crater.vertexNeighbors(ball, options)),
  },
  volumes: {
    outside: () => {
      const [inner, outer] = [undefined, true].map((outside) => crater.volumes(box, { outside }));
      assert.equal(outer.length, inner.length + 1);
      assert.ok(outer.some((mesh) => crater.inspect(mesh).volume < 0));
    },
    keepStacks: () => {
      // Two pyramids on the two sides of one triangle.
      const two = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1), indices: Uint32Array.of(0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3, 0, 1, 2, 1, 0, 4, 2, 1, 4, 0, 2, 4) };
      differ((keepStacks) => crater.volumes(two, { keepStacks, open: 'ignore' }).map(count), false, true);
    },
    limits: limited((options) => crater.volumes(box, options)),
  },
  weld: {
    duplicates: () => {
      const [first, second, third] = box.indices;
      const back = { ...box, indices: Uint32Array.of(...box.indices, second, first, third, first, second, third) };
      assert.deepEqual(['keep', 'same', 'any'].map((duplicates) => count(crater.weld(back, 0, { duplicates }))), [14, 13, 12]);
    },
    flatBelow: () => {
      const line = { ...box, indices: Uint32Array.of(...box.indices, 0, 0, 1) };
      assert.equal(count(crater.weld(line)), 12);
      assert.equal(count(crater.weld(line, 0, { flatBelow: -1 })), 13);
      assert.ok(count(crater.weld(ball, 0, { flatBelow: 0.01 })) < count(ball));
      fails(() => crater.weld(ball, 0, { flatBelow: 10 }), /every/);
    },
    keepUnused: () => assert.equal(vertices(crater.weld(crater.extract(box, [0], { keepVertices: true }), 0, { keepUnused: true })), 8),
  },
};
const twiceBall = Float32Array.of(...ball.positions, ...ball.positions.subarray(0, 60));

for (const [operation, settings] of Object.entries(shown))
  for (const [name, show] of Object.entries(settings)) test(`${operation}: ${name}`, () => {
    assert.ok(SETTINGS[operation].split(' ').includes(name), 'not a setting');
    show();
  });

/** The names in Rust where they are not the same. */
const inRust = { geodesicDistances: 'geodesics', readMesh: 'read', sampleSurface: 'sample', vertexNeighbors: 'neighbors', intersectionLines: 'crossing_lines', selfIntersectionLines: 'self_crossing_lines', convexHull: 'hull', convexHull2d: 'hull_2d' };
const snake = (name) => name.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`);

test('the list of settings is what the Rust side reads', () => {
  const read = settingsOf();
  for (const [operation, names] of Object.entries(SETTINGS)) {
    const own = { merge: 'finish', booleanChain: 'chain', intersectionNetwork: 'lines' }[operation] ?? inRust[operation] ?? snake(operation);
    const found = ['lib', 'ops', 'more'].map((file) => read.get(`${file}:${own}`)).find(Boolean);
    assert.ok(found, `${operation}: no function ${own}`);
    assert.deepEqual(names.split(' ').filter((name) => !found.includes(name)), [], `${operation} does not read`);
    assert.deepEqual(found.filter((name) => !names.split(' ').includes(name)), [], `${operation} is missing`);
  }
});

test('the GPU reads every setting too, or says that only the CPU has it', () => {
  const read = settingsOf();
  const refused = (file, fn) => {
    const text = readFileSync(new URL(`../../../crates/crater-bind/src/${file}.rs`, import.meta.url), 'utf8');
    const body = text.split(new RegExp(`fn ${fn}\\b`))[1].split(/\n    }\n/)[0];
    const names = [...body.matchAll(/refuse\(&\[([^\]]*)\]/g)].flatMap(([, list]) => [...list.matchAll(/"(\w+)"/g)].map((m) => m[1]));
    return /refuse_simplify\(/.test(body) ? [...names, ...SETTINGS.simplify.split(' ')] : names;
  };
  const names = { geodesics: 'geodesicDistances', geodesic_path: 'geodesicPath', sample: 'sampleSurface', neighbors: 'vertexNeighbors', hull: 'convexHull', convex_hull: 'convexHull' };
  let checked = 0;
  for (const [place, found] of read) {
    const [file, fn] = place.split(':');
    if (!file.startsWith('gpu')) continue;
    const plain = fn.replace(/_on_gpu$/, '');
    const operation = names[plain] ?? plain.replace(/_(\w)/g, (_, letter) => letter.toUpperCase());
    assert.ok(SETTINGS[operation], `${place}: no operation ${operation}`);
    // `exact` for `nearestSources` is refused in gpu-mesh.ts, where the other two are, too.
    const all = new Set([...found, ...refused(file, fn), ...(operation === 'nearestSources' ? ['exact'] : [])]);
    assert.deepEqual([...all].sort(), SETTINGS[operation].split(' ').sort(), place);
    checked++;
  }
  assert.ok(checked > 45, `${checked}`);
});

const mesh = { ...open };
const [other, plane] = [at(box, 0.2), { point: [0, 0, 0], normal: [0, 1, 0] }];
const values = new Float64Array(vertices(open));
/** Every operation that works on the surface of a mesh, with what it needs. */
const calls = {
  union: [mesh, other], subtract: [mesh, other], intersect: [other, mesh], booleanChain: [mesh, [{ operation: 'union', mesh: other }]], fieldBoolean: ['union', mesh, other],
  repair: [mesh], simplify: [mesh, { ratio: 0.5 }], split: [mesh, plane, { cap: false }], slice: [mesh, plane], raycast: [mesh, [0, 5, 0, 0, -1, 0], undefined], raycastAll: [mesh, [0, 5, 0, 0, -1, 0], undefined],
  closestPoints: [mesh, [0, 0, 0]], contains: [mesh, [0, 0, 0]], signedDistances: [mesh, [0, 0, 0]], windingNumbers: [mesh, [0, 0, 0]], remesh: [mesh, { edgeLength: 0.5 }], smooth: [mesh], subdivide: [mesh],
  offset: [mesh, 0.1], thicken: [mesh, 0.1, undefined], weld: [mesh, 0], orient: [mesh, { outwards: false }], flip: [mesh], merge: [[mesh, box]], extract: [mesh, [0]], deform: [mesh, [0], [0, 0, 0]], outerShell: [mesh], separate: [mesh],
  volumes: [mesh], isobands: [mesh, values, [-1, 1]], isolines: [mesh, values, [1]], components: [mesh], segment: [mesh], segmentFrom: [mesh, [0]], curvature: [mesh], curvatureDirections: [mesh], geodesicDistances: [mesh, [0]],
  geodesicPath: [mesh, 0, 1], nearestSources: [mesh, [0]], collisions: [mesh, other], contacts: [mesh, other], selfCollisions: [mesh], intersectionLines: [mesh, other], selfIntersectionLines: [mesh], intersectionNetwork: [[mesh, other]],
  imprint: [mesh, other], selfImprint: [mesh], distance: [mesh, other], compare: [mesh, other, undefined], align: [ball, mesh], sharpEdges: [mesh, undefined], featureLines: [mesh], edges: [mesh], triangleNeighbors: [mesh], measure: [mesh],
  openEdges: [mesh], vertexNormals: [mesh], faceNormals: [mesh], sampleSurface: [mesh, 3, undefined], distanceField: [mesh, { signed: false, size: [3, 3, 3] }], vertexNeighbors: [mesh], writeMesh: [mesh, 'stl'],
};
/** These only take the points of a mesh, make one, or tell everything that `reject` could. */
const exempt = ['inspect', 'moveVertices', 'release', 'alignPoints', 'fitPoints', 'convexHull', 'convexHull2d', 'minkowskiSum', 'minkowskiDifference', 'levelSet', 'reconstruct', 'orientedBox', 'triangulate', 'triangulatePoints', 'fromPolygons', 'shape', 'pointNeighbors', 'estimateNormals', 'downsample', 'uniquePoints', 'outliers', 'comparePoints', 'measurePoints', 'readMesh'];

test('reject works for every operation', () => {
  const all = Object.getOwnPropertyNames(Object.getPrototypeOf(crater)).filter((name) => name !== 'constructor');
  assert.deepEqual(all.filter((name) => !(name in calls) && !exempt.includes(name)), []);
  const takesOptions = { simplify: 1, remesh: 1, split: 2, orient: 1, distanceField: 1 };
  for (const [name, args] of Object.entries(calls)) {
    const i = takesOptions[name];
    const call = (options) => crater[name](...(i ? [...args.slice(0, i), { ...args[i], ...options }] : [...args, options]));
    assert.throws(() => call({ reject: ['open'] }), { name: 'CraterError', message: /open edges/ }, name);
    if (!['union', 'subtract', 'intersect', 'booleanChain', 'fieldBoolean', 'contains', 'signedDistances', 'windingNumbers', 'outerShell', 'offset'].includes(name)) call({ reject: ['crossing', 'branching'] });
  }
});

test('reject: every defect', () => {
  const defects = {
    open: [open, box], branching: [fin, box], conflicting: [{ ...box, indices: Uint32Array.of(box.indices[1], box.indices[0], ...box.indices.subarray(2)) }, box],
    flat: [{ ...box, indices: Uint32Array.of(...box.indices, 0, 1, 1) }, box], duplicate: [{ ...box, indices: Uint32Array.of(...box.indices, ...box.indices.subarray(0, 3)) }, box],
    pinched: [bow, box], unused: [{ ...box, positions: Float32Array.of(...box.positions, 9, 9, 9) }, box], separate: [crater.merge([box, at(box, 3)]), box],
    crossing: [crater.merge([box, box2]), box], creases: [box, ball], materials: [{ ...box, materials: Uint32Array.from({ length: 12 }, (_, t) => t % 2) }, { ...box, materials: new Uint32Array(12) }],
  };
  for (const [defect, [bad, good]] of Object.entries(defects)) {
    assert.throws(() => crater.faceNormals(bad, { reject: [defect] }), { name: 'CraterError', message: /the mesh was rejected/ }, defect);
    crater.faceNormals(good, { reject: [defect] });
  }
  crater.faceNormals(box, { reject: ['creases'], creaseAngle: 100 });
  assert.throws(() => crater.faceNormals(box, { reject: ['ugly'] }), /reject takes/);
});

test('a setting of another operation is an error', () => {
  fails(() => crater.orientedBox(ball, { reject: ['open'] }), /orientedBox has no setting/);
  fails(() => crater.smooth(box, { edgeLength: 1 }), /smooth has no setting "edgeLength"/);
  fails(() => crater.faceNormals(box, { weights: 'area' }), /faceNormals has no setting/);
  fails(() => crater.split(box, plane, { flatEdges: true }), /split has no setting/);
  fails(() => crater.convexHull(cloud, { reject: ['open'] }), /convexHull has no setting/);
  fails(() => crater.align(scan, lump, { minScale: 1 }), /"minScale" is not a setting of the method "planes"/);
  fails(() => crater.alignPoints(scan, lumpy, { minScale: 1 }), /scale/);
  fails(() => crater.fitPoints(lumpy, scan, { minScale: 1 }), /needs `scale`/);
});
