/** Every setting: what it does, and that a wrong value is an error. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { BoxGeometry, Matrix4, SphereGeometry } from 'three';
import { load } from '../dist/sync.js';
import { toMeshData } from '../dist/three.js';

const crater = await load();
const near = (actual, expected, tolerance = 1e-5) => assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)), `${actual} is not ${expected}`);
const at = (mesh, x, y = 0, z = 0) => ({ mesh, matrix: new Matrix4().makeTranslation(x, y, z).toArray() });
const move = (mesh, x, y = 0, z = 0) => crater.merge([at(mesh, x, y, z)]);
const box = toMeshData(new BoxGeometry(1, 1, 1));
const ball = toMeshData(new SphereGeometry(1, 48, 24));
const bare = ({ positions, indices }) => ({ positions, indices });
const plane = (options) => crater.shape('plane', { width: 2, depth: 2, segments: 8, ...options });
const count = (mesh) => mesh.indices.length / 3;
const point = (mesh, v) => [...mesh.positions.subarray(v * 3, v * 3 + 3)];
const border = (mesh) => crater.openEdges(mesh).flatMap(({ points }) => Array.from({ length: points.length / 3 }, (_, i) => [...points.subarray(i * 3, i * 3 + 3)]));
const random = (seed) => () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
const refuses = (work, about) => assert.throws(work, about ? { message: about } : undefined);

test('repair: stitch', () => {
  // Two halves of a box with a gap of 0.01 between them.
  const { front, back } = crater.split(bare(box), { point: [0, 0, 0], normal: [1, 0, 0] }, { cap: false });
  const gap = bare(crater.merge([at(front, 0.01), back]));
  const loose = crater.repair(gap, { holes: 'none' });
  assert.equal(loose.closed, false);
  const joined = crater.repair(gap, { holes: 'none', stitch: 0.02 });
  assert.equal(joined.closed, true);
  near(crater.inspect(joined.mesh).volume, 1, 0.02);
  assert.equal(crater.repair(gap, { holes: 'none', stitch: 0.001 }).closed, false);
});

test('simplify: keepBorders, keepSeams, maxError, maxTurn, fast', () => {
  const flat = bare(plane());
  assert.deepEqual(new Set(border(crater.simplify(flat, { triangles: 2 })).map(String)), new Set(border(flat).map(String)));
  assert.ok(count(crater.simplify(flat, { triangles: 2, keepBorders: false })) < count(crater.simplify(flat, { triangles: 2 })));
  const seamed = { ...bare(ball), materials: Uint32Array.from({ length: count(ball) }, (_, t) => t % 7 ? 0 : 1) };
  const [kept, free] = [true, false].map((keepSeams) => crater.simplify(seamed, { triangles: 100, keepSeams }));
  assert.ok(count(free) < count(kept), `${count(free)} ${count(kept)}`);
  const [fine, coarse, all] = [1e-7, 1e-4, undefined].map((maxError) => count(crater.simplify(bare(ball), { triangles: 20, maxError })));
  assert.ok(fine > coarse && coarse > all, `${fine} ${coarse} ${all}`);
  const [gentle, steep] = [5, 80].map((maxTurn) => count(crater.simplify(bare(ball), { triangles: 20, maxTurn })));
  assert.ok(gentle > steep, `${gentle} ${steep}`);
  const fast = crater.simplify(bare(ball), { ratio: 0.3, fast: true });
  assert.ok(crater.inspect(fast).closed && count(fast) < count(ball) * 0.5);
  assert.notDeepEqual(fast.indices, crater.simplify(bare(ball), { ratio: 0.3 }).indices);
  refuses(() => crater.simplify(ball, { ratio: 0.5, maxError: 'a lot' }), /maxError/);
  refuses(() => crater.simplify(ball, { ratio: 0.5, fast: 1 }), /fast/);
});

test('simplify: branching, conflicting, minArea, blend, keepUnused', () => {
  // Three sheets that meet in one line.
  const { front } = crater.split(bare(plane()), { point: [0, 0, 0], normal: [1, 0, 0] }, { cap: false });
  const leaves = [0, 2.1, 4.2].map((angle) => ({ mesh: bare(front), matrix: new Matrix4().makeRotationZ(angle).toArray() }));
  const book = bare(crater.weld(bare(crater.merge(leaves)), 1e-5));
  assert.equal(crater.inspect(book).nonManifoldEdges, 8);
  const few = (mesh, options) => count(crater.simplify(mesh, { triangles: 2, keepBorders: false, ...options }));
  assert.equal(few(book, { branching: 'fixed' }), few(book));
  assert.ok(few(book, { branching: 'free' }) < few(book));
  refuses(() => few(book, { branching: 'stop' }), /non-manifold/);
  assert.ok(few(bare(plane()), { branching: 'stop' }) > 0);
  // Half of the triangles of a sheet face the other way.
  const mixed = bare(plane());
  mixed.indices = mixed.indices.map((v, i, all) => (i < all.length / 2 ? all[i - (i % 3) + 2 - (i % 3)] : v));
  assert.equal(crater.inspect(mixed).flippedEdges, 8);
  assert.equal(few(mixed, { conflicting: 'fixed' }), few(mixed));
  assert.ok(few(mixed, { conflicting: 'free' }) < few(mixed));
  refuses(() => few(mixed, { conflicting: 'stop' }), /orientation conflict/);
  refuses(() => few(mixed, { fast: true, conflicting: 'free' }), /only the Preserve/);

  const round = bare(crater.weld(bare(ball), 1e-6));
  const smallest = (minArea) => crater.measure(crater.simplify(round, { triangles: 300, minArea })).smallestTriangle;
  const area = smallest(0) * 1.2;
  assert.notEqual(smallest(area), smallest(0));
  refuses(() => smallest(-1), /minimum triangle area/);

  const painted = { ...round, colors: Float32Array.from({ length: (round.positions.length / 3) * 4 }, (_, i) => (i % 4 === 3 ? 1 : (i % 7) / 7)) };
  const rows = ({ colors }) => Array.from({ length: colors.length / 4 }, (_, v) => String(colors.subarray(v * 4, v * 4 + 4)));
  const old = new Set(rows(painted));
  const own = (options) => rows(crater.simplify(painted, { triangles: 200, keepSeams: false, ...options })).filter((row) => old.has(row)).length;
  assert.equal(own({ blend: false }), 102);
  assert.ok(own() < 20);

  for (const mesh of [round, painted, { ...painted, normals: round.positions }]) {
    const all = Object.fromEntries(Object.entries(mesh).map(([name, values]) => [name, name === 'indices' ? values : Float32Array.of(...values, ...(name === 'colors' ? [0.1, 0.2, 0.3, 0.4] : [9, 8, 7]))]));
    for (const fast of [false, true]) {
      const [without, kept] = [false, true].map((keepUnused) => crater.simplify(all, { ratio: 0.5, fast, keepUnused }));
      assert.equal(kept.positions.length, without.positions.length + 3);
      assert.deepEqual([...kept.positions.slice(-3)], [9, 8, 7]);
      assert.deepEqual(kept.indices, without.indices);
      if (mesh.colors) assert.deepEqual(kept.colors.slice(-4), Float32Array.of(0.1, 0.2, 0.3, 0.4));
      if (mesh.normals) assert.deepEqual([...kept.normals.slice(-3)], [9, 8, 7]);
    }
  }
});

test('split and slice: tolerance, flatEdges', () => {
  // A ring of vertices lies just above the middle, so a plane there finds crumbs.
  const middle = { point: [0, 0, 0], normal: [0, 1, 0] };
  const rough = crater.subdivide(bare(box), { smooth: false });
  rough.positions = rough.positions.map((v, i) => (i % 3 === 1 && v === 0 ? 1e-4 : v));
  const pieces = (options) => { const { front, back } = crater.split(rough, middle, { cap: false, ...options }); return count(front) + count(back); };
  assert.ok(pieces() > count(rough));
  assert.equal(pieces({ tolerance: 1e-3 }), count(rough));
  refuses(() => pieces({ tolerance: -1 }));
  const top = { point: [0, 0.5, 0], normal: [0, 1, 0] };
  const length = (lines) => lines.reduce((sum, { points, closed }) => {
    const n = points.length / 3;
    for (let i = 0; i < n - (closed ? 0 : 1); i++) sum += Math.hypot(...[0, 1, 2].map((k) => points[i * 3 + k] - points[((i + 1) % n) * 3 + k]));
    return sum;
  }, 0);
  near(length(crater.slice(box, top)), 4);
  near(length(crater.slice(box, top, { flatEdges: true })), 4 + Math.SQRT2);
  const corners = (lines) => lines.reduce((sum, { points }) => sum + points.length / 3, 0);
  assert.equal(corners(crater.slice(rough, middle, { tolerance: 1e-3 })), 8);
  assert.ok(corners(crater.slice(rough, middle)) > 8);
});

test('remesh: keepBorders, protect, regions', () => {
  const flat = bare(plane());
  const [kept, even] = [true, false].map((keepBorders) => crater.remesh(flat, { edgeLength: 0.1, keepBorders }));
  const lost = (mesh) => { const have = new Set(border(mesh).map(String)); return border(flat).filter((p) => !have.has(String(p))).length; };
  assert.equal(lost(kept), 0);
  assert.ok(lost(even) > 0);
  near(crater.inspect(kept).area, 4);
  const vertex = 40;
  const place = point(ball, vertex);
  const has = (mesh) => Array.from({ length: mesh.positions.length / 3 }, (_, v) => point(mesh, v)).some((p) => p.every((x, k) => x === place[k]));
  assert.ok(has(crater.remesh(bare(ball), { edgeLength: 0.3, protect: [vertex] })));
  assert.ok(!has(crater.remesh(bare(ball), { edgeLength: 0.3 })));
  refuses(() => crater.remesh(bare(ball), { edgeLength: 0.3, protect: [99999] }));
  // The border between two regions of a flat plate stays a straight line.
  const regions = Uint32Array.from({ length: count(flat) }, (_, t) => ([0, 1, 2].reduce((sum, k) => sum + flat.positions[flat.indices[t * 3 + k] * 3], 0) > 0 ? 1 : 0));
  const onLine = (mesh) => crater.edges(mesh).reduce((sum, _, i, e) => (i % 6 === 0 && Math.abs(e[i]) < 1e-6 && Math.abs(e[i + 3]) < 1e-6 ? sum + Math.abs(e[i + 2] - e[i + 5]) : sum), 0);
  near(onLine(crater.remesh(flat, { edgeLength: 0.17, regions })), 2);
  assert.ok(onLine(crater.remesh(flat, { edgeLength: 0.17 })) < 1.9);
  refuses(() => crater.remesh(flat, { edgeLength: 0.17, regions: [1, 2] }));
});

test('smooth: strength, borders, weights', () => {
  const noise = random(5);
  const rough = bare(plane());
  rough.positions = rough.positions.map((v) => v + noise() * 0.1);
  const height = (mesh) => Math.sqrt(mesh.positions.reduce((sum, v, i) => (i % 3 === 1 ? sum + v * v : sum), 0));
  const smooth = (options) => crater.smooth(rough, { iterations: 5, keepVolume: false, ...options });
  assert.ok(height(smooth({ strength: 0.9 })) < height(smooth({ strength: 0.1 })));
  assert.deepEqual(smooth({ strength: 0.5 }).positions, smooth().positions);
  const rim = (mesh) => border(mesh).map(String).sort();
  assert.deepEqual(rim(smooth()), rim(rough));
  assert.notDeepEqual(rim(smooth({ borders: 'free' })), rim(rough));
  const [free, slide] = ['free', 'slide'].map((borders) => crater.inspect(smooth({ borders, iterations: 30 })).area);
  assert.ok(slide > free, `${slide} ${free}`);
  assert.notDeepEqual(smooth({ weights: 'distance' }).positions, smooth().positions);
  assert.ok(height(smooth({ weights: 'distance' })) < height(rough));
  refuses(() => smooth({ strength: 2 }), /strength/);
  refuses(() => smooth({ borders: 'melt' }), /fixed, free, slide/);
});

test('subdivide: keepBorders', () => {
  const flat = bare(plane({ segments: 1 }));
  near(crater.inspect(crater.subdivide(flat, { levels: 3, keepBorders: true })).area, 4);
  assert.ok(crater.inspect(crater.subdivide(flat, { levels: 3 })).area < 3.9);
});

test('offset and thicken: unclear', () => {
  // Folded flat: along the fold, the two normals cancel each other out.
  const sandwich = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0.5, 0), indices: Uint32Array.of(0, 1, 2, 0, 2, 3) };
  refuses(() => crater.offset(sandwich, 0.1));
  const kept = crater.offset(sandwich, 0.1, { unclear: 'stay' });
  const places = Array.from({ length: kept.positions.length / 3 }, (_, v) => String(point(kept, v)));
  assert.ok(places.includes('0,0,0') && places.includes('0,1,0') && !places.includes('1,0,0'));
  refuses(() => crater.thicken(sandwich, 0.1));
  refuses(() => crater.offset(box, 0.1, { unclear: 'guess' }), /stop, stay/);
  const plate = crater.thicken(plane(), 0.5, 'both', { unclear: 'stay' });
  near(crater.inspect(plate).volume, 2);
});

test('weld: average', () => {
  const pair = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0), indices: Uint32Array.of(0, 1, 2, 3, 4, 5), uvs: Float32Array.of(0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1) };
  const uvAtOrigin = (mesh) => Array.from({ length: mesh.positions.length / 3 }, (_, v) => v).filter((v) => point(mesh, v).every((x) => x === 0)).map((v) => mesh.uvs[v * 2]);
  assert.deepEqual(uvAtOrigin(crater.weld(pair, 0.001)), [0]);
  assert.deepEqual(uvAtOrigin(crater.weld(pair, 0.001, { average: true })), [0.5]);
});

test('orient: outwards', () => {
  const inside = crater.flip(bare(box));
  assert.equal(crater.orient(inside).flipped, 12);
  assert.equal(crater.orient(inside, { outwards: false }).flipped, 0);
  const one = { ...inside, indices: inside.indices.slice() };
  [one.indices[16], one.indices[17]] = [one.indices[17], one.indices[16]];
  assert.equal(crater.orient(one, { outwards: false }).flipped, 1);
  assert.ok(crater.inspect(crater.orient(one, { outwards: false })).volume < 0);
});

test('deform: free, weights', () => {
  const flat = bare(plane());
  const vertices = Array.from({ length: flat.positions.length / 3 }, (_, v) => v);
  const [left, right] = [-1, 1].map((x) => vertices.filter((v) => point(flat, v)[0] === x));
  const targets = [...left, ...right].flatMap((v) => { const [x, y, z] = point(flat, v); return [x, x > 0 ? 1 : y, z]; });
  const inner = vertices.filter((v) => Math.abs(point(flat, v)[0]) < 0.3);
  const some = crater.deform(flat, [...left, ...right], targets, { free: inner });
  for (const v of vertices) if (!inner.includes(v) && !right.includes(v) && !left.includes(v)) assert.deepEqual(point(some, v), point(flat, v));
  assert.notDeepEqual(crater.deform(flat, [...left, ...right], targets).positions, some.positions);
  // On a grid with uneven steps, a rubber sheet rises evenly only when short edges hold tighter.
  const uneven = { ...flat, positions: flat.positions.map((v, i) => (i % 3 === 0 ? Math.sign(v) * v * v : v)) };
  const lift = (weights) => {
    const goals = [...left, ...right].flatMap((v) => { const [x, y, z] = point(uneven, v); return [x, x > 0 ? 1 : y, z]; });
    const found = crater.deform(uneven, [...left, ...right], goals, { weights });
    return Math.max(...vertices.map((v) => Math.abs(point(found, v)[1] - (point(uneven, v)[0] + 1) / 2)));
  };
  assert.ok(lift('length') < lift('equal'), `${lift('length')} ${lift('equal')}`);
  refuses(() => crater.deform(flat, left, targets.slice(0, left.length * 3), { free: [9999] }));
});

test('separate and components: connectedBy; volumes: open', () => {
  const touching = crater.merge([box, at(box, 1, 1, 1)]);
  assert.equal(crater.components(touching).count, 2);
  assert.equal(crater.components(touching, { connectedBy: 'corners' }).count, 1);
  assert.equal(crater.separate(touching).length, 2);
  assert.equal(crater.separate(touching, { connectedBy: 'corners' }).length, 1);
  refuses(() => crater.components(box, { connectedBy: 'glue' }), /edges, corners/);
  const withSheet = crater.merge([bare(box), at(bare(plane({ width: 0.2, depth: 0.2, segments: 1 })), 3)]);
  assert.equal(crater.volumes(withSheet, { open: 'ignore' }).length, 1);
  refuses(() => crater.volumes(withSheet, { open: 'stop' }));
  near(crater.inspect(crater.volumes(withSheet, { open: 'ignore' })[0]).volume, 1);
});

test('segment: materials, groups, curvature', () => {
  const materials = Uint32Array.from({ length: 12 }, (_, t) => t % 2);
  assert.equal(crater.segment({ ...box, materials }).count, 6);
  assert.equal(crater.segment({ ...box, materials }, { materials: true }).count, 12);
  assert.equal(crater.segment(box, 100).count, 1);
  assert.equal(crater.segment(box, { angle: 100, groups: Uint32Array.from({ length: 12 }, (_, t) => (t < 6 ? 0 : 1)) }).count, 2);
  const curvature = Float64Array.from({ length: 12 }, (_, t) => (t < 2 ? 5 : 0));
  assert.equal(crater.segment(box, { angle: 100, curvature, curvatureStep: 1 }).count, 2);
  assert.equal(crater.segment(box, { angle: 100, curvature, curvatureStep: 10 }).count, 1);
  refuses(() => crater.segment(box, { curvature: [1], curvatureStep: 1 }));
  refuses(() => crater.segment(box, { groups: [1] }));
  const grown = crater.segmentFrom({ ...box, materials }, [0], { angle: 100, materials: true });
  assert.ok(grown.labels.every((label, t) => label === -1 || materials[t] === 0));
});

test('curvature: areas', () => {
  const [voronoi, barycentric] = ['voronoi', 'barycentric'].map((areas) => crater.curvature(ball, { areas }));
  assert.deepEqual(crater.curvature(ball).mean, voronoi.mean);
  assert.notDeepEqual(voronoi.mean, barycentric.mean);
  const middle = ball.positions.findIndex((v, i) => i % 3 === 1 && Math.abs(v) < 1e-6 && i > 3);
  near(barycentric.gaussian[Math.floor(middle / 3)], 1, 0.05);
});

test('geodesicPath: exact', () => {
  const length = (path) => { let sum = 0; for (let i = 3; i < path.length; i++) if (i % 3 === 2) sum += Math.hypot(path[i] - path[i - 3], path[i - 1] - path[i - 4], path[i - 2] - path[i - 5]); return sum; };
  const flat = bare(plane());
  const last = flat.positions.length / 3 - 1;
  const straight = Math.hypot(...point(flat, last).map((v, k) => v - point(flat, 0)[k]));
  near(length(crater.geodesicPath(flat, 0, last)), straight);
  const rough = length(crater.geodesicPath(flat, 0, last, { exact: false }));
  assert.ok(rough >= straight * 0.99999 && rough < straight * 1.1, String(rough));
  const two = crater.merge([box, at(box, 3)]);
  assert.equal(crater.geodesicPath(two, 0, 30, { exact: false }), null);
});

test('collisions: tolerance, flat', () => {
  assert.equal(crater.collisions(box, at(box, 1.01)).length, 0);
  assert.ok(crater.collisions(box, at(box, 1.01), { tolerance: 0.02 }).length > 0);
  // The right side of the one lies in the left side of the other.
  const pairs = (flat) => crater.collisions(box, at(box, 1), { flat }).length / 2;
  assert.ok(pairs('ignore') < pairs('overlap') && pairs('overlap') <= pairs('touch'), `${pairs('ignore')} ${pairs('overlap')} ${pairs('touch')}`);
  assert.equal(crater.collisions(box, at(box, 1)).length / 2, pairs('overlap'));
});

test('align: share, maxDistance, samples, robust, normals, damping, minScale, maxScale', () => {
  const torus = crater.shape('torus', { segments: 48, tubeSegments: 24 });
  const uneven = { ...bare(torus), positions: torus.positions.map((v, i) => v * [1, 1.4, 0.8][i % 3]) };
  const matrix = new Matrix4().makeRotationZ(0.08).setPosition(0.03, 0.02, 0.01);
  const back = matrix.clone().invert().toArray();
  const source = crater.merge([{ mesh: uneven, matrix: back }]).positions;
  // Every tenth point is wrong.
  const spoiled = source.slice();
  for (let i = 0; i < spoiled.length; i += 30) spoiled[i] += 0.8;
  const error = (points, options) => {
    const { matrix: found } = crater.align(points, uneven, options);
    return Math.max(...matrix.toArray().map((v, i) => Math.abs(v - found[i])));
  };
  for (const method of ['planes', 'points']) assert.ok(error(source, { method, iterations: 200 }) < 0.02, method);
  assert.ok(error(spoiled, { share: 0.85, robust: 'none' }) < error(spoiled, { share: 1, robust: 'none' }) / 3);
  assert.ok(error(spoiled, { share: 1, robust: 'none', maxDistance: 0.3 }) < error(spoiled, { share: 1, robust: 'none' }));
  for (const robust of ['huber', 'cauchy', 'tukey']) assert.ok(error(spoiled, { share: 1, robust, robustSize: 0.05 }) < error(spoiled, { share: 1, robust: 'none' }), robust);
  assert.notEqual(error(source, { samples: 50, iterations: 3 }), error(source, { samples: Infinity, iterations: 3 }));
  assert.ok(error(source, { normals: 'flat' }) < 0.02);
  refuses(() => crater.align(source, uneven, { normals: 'smooth' }));
  assert.ok(error(source, { damping: 1e3, iterations: 2 }) > error(source, { damping: 0, iterations: 2 }));
  const small = crater.merge([{ mesh: uneven, matrix: new Matrix4().makeScale(0.9, 0.9, 0.9).toArray() }]).positions;
  near(crater.align(small, uneven, { method: 'scaled', iterations: 300 }).scale, 1 / 0.9, 0.02);
  refuses(() => crater.align(small, uneven, { method: 'scaled', maxScale: 1.01 }));
  refuses(() => crater.align(small, uneven, { method: 'scaled', minScale: 3 }));
  refuses(() => crater.align(small, uneven, { minScale: 1 }), /minScale/);
  refuses(() => crater.align(small, uneven, { method: 'points', damping: 1 }), /damping/);
  refuses(() => crater.align(small, uneven, { robust: 'yes' }), /tukey/);
});

test('vertexNormals: weights', () => {
  // A corner where one side has two triangles and a large area.
  const wedge = { positions: Float32Array.of(0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 3, 0, 1, 3), indices: Uint32Array.of(0, 1, 2, 0, 2, 3, 0, 3, 5, 0, 5, 4) };
  const [area, angle, equal] = ['area', 'angle', 'equal'].map((weights) => crater.vertexNormals(wedge, { weights }).subarray(0, 3));
  assert.deepEqual(crater.vertexNormals(wedge).subarray(0, 3), area);
  near(area[0] / area[2], 3);
  near(angle[0] / angle[2], 1);
  near(equal[0] / equal[2], 1);
  const lopsided = { ...wedge, indices: Uint32Array.of(0, 1, 2, 0, 2, 3, 0, 3, 4) };
  near(crater.vertexNormals(lopsided, { weights: 'equal' })[0] / crater.vertexNormals(lopsided, { weights: 'equal' })[2], 0.5);
  near(crater.vertexNormals(lopsided, { weights: 'angle' })[0] / crater.vertexNormals(lopsided, { weights: 'angle' })[2], 1);
});

test('sampleSurface: pattern, minDistance', () => {
  const flat = plane();
  const [strata, halton] = ['strata', 'halton'].map((pattern) => crater.sampleSurface(flat, 512, 1, { pattern }));
  assert.deepEqual(strata, crater.sampleSurface(flat, 512, 1));
  assert.notDeepEqual(strata.points, halton.points);
  for (const { points } of [strata, halton]) {
    // Each quarter of the plate gets its share.
    const quarter = Array.from({ length: 512 }, (_, i) => points[i * 3] > 0 && points[i * 3 + 2] > 0).filter(Boolean).length;
    assert.ok(Math.abs(quarter - 128) < 15, String(quarter));
  }
  const apart = crater.sampleSurface(flat, 300, 2, { minDistance: 0.15 });
  const { distances } = crater.pointNeighbors(apart.points, undefined, { count: 2 });
  for (let i = 1; i < distances.length; i += 2) assert.ok(distances[i] >= 0.15 - 1e-6, String(distances[i]));
  assert.ok(apart.triangles.length > 50 && apart.triangles.length <= 300);
  refuses(() => crater.sampleSurface(flat, 10, 0, { pattern: 'dots' }), /strata, halton/);
});

test('distanceField: signed by winding and by sheet', () => {
  // Where two boxes overlap, counting surfaces says outside, and counting turns says inside.
  const two = crater.merge([box, at(box, 0.5)]);
  const value = (signed) => {
    const field = crater.distanceField(two, { size: [31, 31, 31], signed });
    const cell = [0.25, 0, 0].map((v, k) => Math.round(((v - field.min[k]) / (field.max[k] - field.min[k])) * 30));
    return field.values[cell[0] + 31 * (cell[1] + 31 * cell[2])];
  };
  assert.ok(value(true) > 0 && value('winding') < 0 && value(false) > 0, `${value(true)} ${value('winding')}`);
  const sheet = crater.distanceField(plane(), { size: [5, 5, 5], signed: 'sheet', padding: 0.5 });
  const [low, high] = [sheet.values[2 + 5 * (0 + 5 * 2)], sheet.values[2 + 5 * (4 + 5 * 2)]];
  assert.ok(low * high < 0, `${low} ${high}`);
  refuses(() => crater.distanceField(plane(), { signed: 'winding' }));
});

test('vertexNeighbors: only', () => {
  const { offsets: all } = crater.vertexNeighbors(ball, { rings: 2 });
  const { offsets: one } = crater.vertexNeighbors(ball, { rings: 1 });
  const { offsets: only } = crater.vertexNeighbors(ball, { rings: 2, only: true });
  for (let v = 0; v + 1 < all.length; v += 37) assert.equal(only[v + 1] - only[v], all[v + 1] - all[v] - (one[v + 1] - one[v]));
});

test('reconstruct: neighbors, radius, falloff, padding', () => {
  const { points, normals } = crater.sampleSurface(ball, 3000, 1);
  const make = (options) => crater.reconstruct(points, normals, 24, options);
  const usual = make();
  near(crater.inspect(usual).volume, (4 / 3) * Math.PI, 0.05);
  for (const options of [{ neighbors: 40 }, { falloff: 0.5 }, { padding: 6 }]) {
    const other = make(options);
    near(crater.inspect(other).volume, (4 / 3) * Math.PI, 0.1);
    assert.notDeepEqual(other.positions, usual.positions, JSON.stringify(options));
  }
  assert.ok(crater.inspect(make({ radius: 0.3 })).triangles > 100);
  refuses(() => make({ radius: -1 }));
  refuses(() => make({ neighbors: 0 }));
});

test('estimateNormals: towards', () => {
  const { points } = crater.sampleSurface(ball, 500, 1);
  const dot = (normals, i) => normals[i] * points[i] + normals[i + 1] * points[i + 1] + normals[i + 2] * points[i + 2];
  const [away, towards] = [crater.estimateNormals(points, { awayFrom: [0, 0, 0] }), crater.estimateNormals(points, { towards: [0, 0, 0] })];
  for (let i = 0; i < points.length; i += 3) assert.ok(dot(away, i) > 0.9 && dot(towards, i) < -0.9);
});

test('downsample: keep, origin', () => {
  const points = [0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.9, 0.9, 0.9];
  const down = (options) => [...crater.downsample(points, 1, options).points];
  near(down()[0], 0.4);
  near(down({ keep: 'average' })[0], 0.4);
  near(down({ keep: 'nearest' })[0], 0.2);
  near(down({ keep: 'first' })[0], 0.1);
  assert.equal(down({ origin: [0.5, 0.5, 0.5] }).length, 6);
  refuses(() => down({ origin: [1] }), /origin/);
});

test('triangulate: lines', () => {
  const square = [0, 0, 4, 0, 4, 4, 0, 4];
  const has = ({ points, indices }) => {
    const id = (x, y) => Array.from({ length: points.length / 2 }, (_, i) => i).find((i) => points[i * 2] === x && points[i * 2 + 1] === y);
    const [a, b] = [id(1, 1), id(3, 2)];
    return a !== undefined && b !== undefined && Array.from({ length: indices.length / 3 }, (_, t) => [...indices.subarray(t * 3, t * 3 + 3)]).some((t) => t.includes(a) && t.includes(b));
  };
  assert.ok(has(crater.triangulate(square, [], { lines: [1, 1, 3, 2] })));
  assert.ok(!has(crater.triangulate(square)));
  refuses(() => crater.triangulate(square, [], { lines: [1, 1, 3] }));
});

test('files: big-endian PLY and Crater’s own format', () => {
  for (const format of ['ply-big-endian', 'crater']) {
    const again = crater.readMesh(crater.writeMesh(ball, format));
    near(crater.inspect(again).volume, crater.inspect(ball).volume);
    assert.equal(count(again), count(ball));
  }
  const full = { ...box, materials: Uint32Array.from({ length: 12 }, (_, t) => t) };
  const own = crater.readMesh(crater.writeMesh(full, 'crater'));
  for (const name of ['positions', 'normals', 'uvs', 'indices', 'materials']) assert.deepEqual([...own[name]], [...full[name]], name);
});

test('a wrong name or value is an error', () => {
  const flat = plane();
  const points = ball.positions;
  const pair = [box, at(ball, 0.5)];
  const wrong = {
    repair: () => crater.repair(box, { holes: 'some' }),
    sheets: () => crater.union(...pair, { sheets: 'one' }),
    'two sheets': () => crater.union(...pair, { sheets: 'all' }),
    'a Boolean of no kind': () => crater.fieldBoolean('minus', ...pair),
    'a step of no kind': () => crater.booleanChain(box, [{ operation: 'minus', mesh: ball }]),
    'smooth weights': () => crater.smooth(box, { weights: 'much' }),
    'deform weights': () => crater.deform(ball, [0], [0, 2, 0], { weights: 'much' }),
    side: () => crater.thicken(flat, 0.1, 'left'),
    open: () => crater.volumes(box, { open: 'maybe' }),
    areas: () => crater.curvature(ball, { areas: 'all' }),
    kind: () => crater.featureLines(box, { kind: 'round' }),
    'normal weights': () => crater.vertexNormals(box, { weights: 'much' }),
    flat: () => crater.collisions(...pair, { flat: 'maybe' }),
    signed: () => crater.distanceField(ball, { signed: 'maybe', size: [4, 4, 4] }),
    method: () => crater.align(points, ball, { method: 'magic' }),
    normals: () => crater.align(points, ball, { normals: 'round' }),
    'method for points': () => crater.alignPoints(points, points, { method: 'magic' }),
    'method for polygons': () => crater.fromPolygons([0, 0, 0, 1, 0, 0, 0, 1, 0], [3], [0, 1, 2], { method: 'magic' }),
    keep: () => crater.downsample(points, 1, { keep: 'last' }),
    format: () => crater.writeMesh(box, 'dwg'),
    shape: () => crater.shape('teapot'),
  };
  for (const [name, work] of Object.entries(wrong)) assert.throws(work, { name: 'CraterError' }, name);
  // Misspelled, or a setting of nothing at all.
  refuses(() => crater.contains(box, points, { fill: 'odd' }), /no setting "fill"/);
  refuses(() => crater.smooth(box, { strenght: 1 }), /no setting "strenght"/);
});

test('sheets: gently curved ones cut, steep and short ones are an error', () => {
  const hill = (height, width = 2) => {
    const sheet = bare(plane({ width, depth: width, segments: 16 }));
    sheet.positions = sheet.positions.map((v, i, all) => (i % 3 === 1 ? height * (1 - (all[i - 1] / (width / 2)) ** 2) * (1 - (all[i + 1] / (width / 2)) ** 2) : v));
    return sheet;
  };
  for (const height of [0, 0.1, 0.3]) {
    const [below, above] = ['intersect', 'subtract'].map((name) => crater.inspect(crater[name](box, hill(height), { sheets: 'others' })));
    assert.ok(below.closed && above.closed);
    near(below.volume + above.volume, 1);
    // The volume under the hill inside the box.
    near(below.volume, 0.5 + height * (11 / 12) ** 2, 0.005);
  }
  refuses(() => crater.subtract(box, hill(1.2), { sheets: 'others' }), /sheet/);
  refuses(() => crater.subtract(box, hill(0, 0.5), { sheets: 'others' }), /sheet/);
});

test('openEdges follows the triangles', () => {
  // Seen from above, the plate's triangles go around to the left, and its hole to the right.
  const flat = bare(plane());
  flat.indices = flat.indices.filter((_, i) => ![60, 61].includes(Math.floor(i / 3)));
  const area = ({ points }) => {
    let sum = 0;
    for (let i = 0, n = points.length / 3; i < n; i++) sum += points[i * 3 + 2] * points[((i + 1) % n) * 3] - points[i * 3] * points[((i + 1) % n) * 3 + 2];
    return sum / 2;
  };
  const areas = crater.openEdges(flat).map(area).sort((a, b) => a - b);
  assert.equal(areas.length, 2);
  near(areas[0], -1 / 16);
  near(areas[1], 4);
  const turned = crater.openEdges(crater.flip(flat)).map(area).sort((a, b) => a - b);
  near(turned[0], -4);
});

const painted = (mesh) => ({
  ...mesh,
  colors: Float32Array.from({ length: (mesh.positions.length / 3) * 4 }, (_, i) => (i % 4 === 3 ? 1 : mesh.positions[Math.floor(i / 4) * 3 + (i % 4)] / 4 + 0.5)),
  materials: Uint32Array.from({ length: mesh.indices.length / 3 }, (_, t) => t % 3),
});
/** The colours are the positions, so every vertex tells whether its values belong to it. */
const paintedRight = (mesh, tolerance = 1e-4) => {
  for (let v = 0; v < mesh.positions.length / 3; v++) for (let k = 0; k < 3; k++) near(mesh.colors[v * 4 + k], mesh.positions[v * 3 + k] / 4 + 0.5, tolerance);
};
/** The normals point the same way as the triangles. */
const normalsRight = (mesh, least = 0.9) => {
  const flat = crater.faceNormals(mesh);
  mesh.indices.forEach((v, i) => {
    const t = Math.floor(i / 3);
    const dot = [0, 1, 2].reduce((sum, k) => sum + flat[t * 3 + k] * mesh.normals[v * 3 + k], 0);
    assert.ok(dot > least, `triangle ${t}: ${dot}`);
  });
};

test('thicken, volumes and isobands keep the channels', () => {
  const flat = painted(plane({ segments: 4 }));
  for (const [side, thickness] of [['both', 0.001], ['front', 0.001], ['back', 0.001], ['both', 0.3]]) {
    const plate = crater.thicken(flat, thickness, side);
    const report = crater.inspect(plate);
    assert.ok(report.closed);
    near(report.volume, 4 * thickness, 1e-4);
    normalsRight(plate);
    if (thickness < 0.01) paintedRight(plate, 1e-3);
    assert.equal(plate.uvs.length, (plate.positions.length / 3) * 2);
    assert.deepEqual([...plate.materials.subarray(0, 32)], [...flat.materials]);
  }
  const walls = crater.thicken(flat, 0.1, 'both', { wallMaterial: 9 });
  assert.equal(walls.materials.filter((id) => id === 9).length, 32);
  assert.equal(crater.thicken(bare(plane({ segments: 4 })), 0.1, 'both', { wallMaterial: 2 }).materials.filter((id) => id === 2).length, 32);
  assert.equal(crater.thicken(bare(plane()), 0.1).normals, undefined);
  refuses(() => crater.thicken(flat, 0.1, 'both', { wallMaterial: -1 }), /wallMaterial/);

  // A ball inside of a box: two spaces, and the outer one shows the ball from outside.
  const small = crater.merge([{ mesh: painted(ball), matrix: new Matrix4().makeScale(0.3, 0.3, 0.3).toArray() }]);
  const nested = crater.merge([painted(box), small]);
  const spaces = crater.volumes(nested).sort((a, b) => crater.inspect(b).volume - crater.inspect(a).volume);
  assert.equal(spaces.length, 2);
  for (const space of spaces) {
    assert.ok(crater.inspect(space).closed && space.uvs && space.colors && space.materials);
    normalsRight(space, 0.8);
  }
  near(crater.inspect(spaces[0]).volume + crater.inspect(spaces[1]).volume, 1);

  const wave = painted(plane());
  const bands = crater.isobands(wave, Float64Array.from({ length: wave.positions.length / 3 }, (_, v) => wave.positions[v * 3]), [-1, -0.33, 0.4, 1]);
  assert.equal(bands.length, 3);
  for (const band of bands) paintedRight(band), normalsRight(band);
  near(bands.reduce((sum, band) => sum + crater.inspect(band).area, 0), 4);
});

test('contacts: the points where two meshes meet', () => {
  const other = at(ball, 0.7, 0.1, 0.2);
  const found = crater.contacts(box, other);
  assert.deepEqual(found.triangles, crater.collisions(box, other));
  assert.equal(found.offsets.length, found.flat.length + 1);
  assert.equal(found.offsets.at(-1) * 3, found.points.length);
  const moved = move(ball, 0.7, 0.1, 0.2);
  for (const mesh of [box, moved]) for (const distance of crater.closestPoints(mesh, found.points).distances) assert.ok(distance < 1e-3, String(distance));
  // Side by side, the contacts are areas.
  const beside = crater.contacts(box, at(box, 1));
  const areas = Array.from(beside.flat, (flat, i) => flat && beside.offsets[i + 1] - beside.offsets[i]);
  assert.ok(areas.some((corners) => corners >= 3));
  for (let i = 0; i < beside.points.length; i += 3) near(beside.points[i], 0.5);
  assert.equal(crater.contacts(box, at(box, 3)).offsets.length, 1);
  assert.ok(crater.contacts(box, at(box, 1.01), { tolerance: 0.02 }).flat.length);
});

test('compare: each direction', () => {
  // Half a plate lies on the whole one, but not the other way round.
  const [whole, half] = [plane(), crater.split(plane(), { point: [0, 0, 0], normal: [1, 0, 0] }, { cap: false }).front];
  const found = crater.compare(half, whole);
  near(found.maxAToB, 0);
  assert.ok(found.maxBToA > 0.9 && found.maxBToA <= 1);
  assert.equal(found.max, found.maxBToA);
  assert.ok(found.rmsAToB < 1e-6 && found.rmsBToA > 0.3);
});

test('shapes: single caps and rows of segments', () => {
  const rims = (kind, options) => crater.openEdges(crater.shape(kind, options)).map(({ points }) => points);
  const outline = [0, 0, 1, 0, 1, 1, 0, 1];
  const start = { cylinder: {}, cone: { topRadius: 0.5 }, tube: { path: [0, -1, 0, 0, 0, 0.2, 0, 1, 0], radius: 0.3 }, extrude: { outline }, revolve: { profile: [1, 0, 0.5, 1] } };
  for (const [kind, options] of Object.entries(start)) {
    assert.equal(rims(kind, { ...options, caps: true }).length, 0, kind);
    assert.equal(rims(kind, options).length, 0, kind);
    assert.equal(rims(kind, { ...options, caps: false }).length, 2, kind);
    const [low, high] = ['end', 'start'].map((caps) => rims(kind, { ...options, caps }));
    assert.deepEqual([low.length, high.length], [1, 1], kind);
    // Without the start's cap the lower rim is open.
    assert.ok(low[0][1] < high[0][1], `${kind}: ${low[0][1]} ${high[0][1]}`);
  }
  refuses(() => crater.shape('cylinder', { caps: 'top' }), /start or end/);
  assert.equal(count(crater.shape('plane', { segments: 3, depthSegments: 5 })), 30);
  const [short, long] = [1, 4].map((heightSegments) => count(crater.shape('cylinder', { segments: 10, heightSegments })));
  assert.equal(long - short, 60);
  for (const kind of ['cone', 'capsule']) assert.ok(count(crater.shape(kind, { heightSegments: 4 })) > count(crater.shape(kind)), kind);
});

test('segment by vertex normals, simplify along edges', () => {
  // A ball bends evenly: a small limit divides it, a large one does not.
  assert.equal(crater.segment(ball, { angle: 180, normalAngle: 179 }).count, 1);
  assert.ok(crater.segment(ball, { angle: 180, normalAngle: 1 }).count > 10);
  // The normals count, and not the shape: turned normals divide a flat plate.
  const plate = plane({ segments: 4 });
  const turned = { ...plate, normals: plate.normals.map((value, i) => (plate.positions[i - (i % 3)] > 0.6 ? [1, 0, 0][i % 3] : value)) };
  assert.equal(crater.segment(plate, { angle: 10, normalAngle: 10 }).count, 1);
  assert.ok(crater.segment(turned, { angle: 10, normalAngle: 10 }).count > 1);
  assert.equal(crater.segment(turned, { angle: 10 }).count, 1);
  refuses(() => crater.segment(bare(ball), { normalAngle: 10 }), /normals/);
  assert.ok(crater.segmentFrom(turned, [0], { angle: 10, normalAngle: 10 }).labels.includes(-1) || crater.segmentFrom(turned, [0], { angle: 10, normalAngle: 10 }).labels.includes(0xffffffff));

  // Points on the edges of a ball stay inside of it. The best places may lie outside.
  const radius = (mesh) => Math.max(...Array.from({ length: mesh.positions.length / 3 }, (_, v) => Math.hypot(...mesh.positions.subarray(v * 3, v * 3 + 3))));
  const old = radius(ball);
  const [free, along] = [false, true].map((onEdges) => crater.simplify(bare(ball), { ratio: 0.2, onEdges }));
  assert.ok(radius(along) <= old + 1e-5 && radius(free) > old + 1e-4, `${radius(along)} ${radius(free)} ${old}`);
  assert.ok(crater.inspect(along).closed);
});

test('uniquePoints with normals', () => {
  const points = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0];
  const normals = [0, 1, 0, 0.05, 1, 0, 1, 0, 0, 0, 1, 0];
  const count = (options) => crater.uniquePoints(points, options).points.length / 3;
  assert.equal(count(), 2);
  assert.equal(count({ normals }), 4);
  assert.equal(count({ normals, normalAngle: 5 }), 3);
  assert.equal(count({ normals, normalAngle: 90 }), 2);
  refuses(() => count({ normals: [0, 1, 0] }), /every point needs a normal/);
  refuses(() => count({ normalAngle: 5 }), /needs normals/);
});
