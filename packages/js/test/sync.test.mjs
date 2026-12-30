import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BoxGeometry, CylinderGeometry, Matrix4, SphereGeometry, TorusGeometry, TorusKnotGeometry, Vector3 } from 'three';
import { load, CraterError } from '@uverse.dev/crater/sync';
import { toMeshData } from '@uverse.dev/crater/three';
import { shapes, worstNormal } from './shapes.mjs';

const crater = await load();
const data = (name) => toMeshData(shapes[name](), false);
const near = (value, target, tolerance = 1e-5) => assert.ok(Math.abs(value - target) <= tolerance, `${value} is not ${target}`);
const solid = (mesh) => {
  const report = crater.inspect(mesh);
  assert.ok(report.closed, JSON.stringify(report));
  return report;
};
const matrix = new Matrix4().makeRotationX(0.7).setPosition(0.31, 0.27, 0.13).toArray();

test('Booleans of three.js shapes are closed, add up and keep normals and UVs', () => {
  const names = Object.keys(shapes);
  for (const a of names) {
    for (const b of names) {
      const [x, y] = [data(a), { mesh: data(b), matrix }];
      const [union, subtract, intersect] = ['union', 'subtract', 'intersect'].map((operation) => crater[operation](x, y));
      const [u, s, i] = [union, subtract, intersect].map((mesh) => solid(mesh).volume);
      const [va, vb] = [x, y.mesh].map((mesh) => crater.inspect(mesh).volume);
      near(u, va + vb - i);
      near(s, va - i);
      for (const mesh of [union, subtract, intersect]) {
        assert.ok(worstNormal(mesh) > 0.5, `${a} ${b}: ${worstNormal(mesh)}`);
        assert.equal(mesh.uvs.length / 2, mesh.positions.length / 3);
        // three.js moves the UVs at the poles of a sphere a little past 0 and 1.
        assert.ok(mesh.uvs.every((v) => v > -0.03 && v < 1.03));
        assert.equal(mesh.operands.length, mesh.indices.length / 3);
      }
    }
  }
});

test('a cut-away box keeps the exact UVs of its corners', () => {
  const box = data('box');
  const cut = crater.subtract(box, { mesh: data('sphere'), matrix: new Matrix4().makeTranslation(0.5, 0.5, 0.5).toArray() });
  const key = (mesh, v) => [...mesh.positions.subarray(v * 3, v * 3 + 3), ...mesh.normals.subarray(v * 3, v * 3 + 3), ...mesh.uvs.subarray(v * 2, v * 2 + 2)].map((n) => (n + 0).toFixed(6)).join();
  const have = new Set(Array.from({ length: cut.positions.length / 3 }, (_, v) => key(cut, v)));
  const corners = Array.from({ length: 24 }, (_, v) => v).filter((v) => !box.positions.subarray(v * 3, v * 3 + 3).every((n) => n > 0));
  assert.equal(corners.length, 21);
  for (const v of corners) assert.ok(have.has(key(box, v)), key(box, v));
});

test('several cutters at once, and which mesh each triangle comes from', () => {
  const at = (x) => ({ mesh: data('cylinder'), matrix: new Matrix4().makeScale(0.5, 1, 0.5).setPosition(x, 0, 0).toArray() });
  const cut = crater.subtract(data('box'), [at(-0.25), at(0.25)]);
  solid(cut);
  assert.deepEqual([...new Set(cut.operands)].sort(), [0, 1, 2]);
  const drilled = Math.PI * 0.15 ** 2;
  near(crater.inspect(cut).volume, 1 - 2 * drilled, 1e-3);
});

test('stretched and mirrored placements', () => {
  for (const [x, y, z] of [[2, 1, 0.5], [-1, 1, 1], [-2, 1, 3]]) {
    const mesh = data('cone');
    const placed = { mesh, matrix: new Matrix4().makeScale(x, y, z).toArray() };
    const alone = crater.union(placed, []);
    near(solid(alone).volume, crater.inspect(mesh).volume * Math.abs(x * y * z), 1e-5);
    assert.ok(worstNormal(alone) > 0.5);
    const cut = crater.subtract(data('box'), placed);
    solid(cut);
    assert.ok(worstNormal(cut) > 0.5);
  }
});

test('meshes that do not touch, and results without triangles', () => {
  const far = { mesh: data('sphere'), matrix: new Matrix4().makeTranslation(9, 0, 0).toArray() };
  assert.equal(crater.intersect(data('box'), far).indices.length, 0);
  assert.equal(crater.intersect(data('box'), [far, data('cone')]).indices.length, 0);
  assert.equal(crater.subtract(data('box'), far).indices.length, 36);
  near(crater.inspect(crater.union(data('box'), far)).volume, 1 + crater.inspect(data('sphere')).volume);
  const same = data('box');
  assert.equal(crater.subtract(same, same).indices.length, 0);
  near(crater.inspect(crater.union(same, same)).volume, 1);
});

test('materials follow their triangles', () => {
  const box = toMeshData(shapes.box());
  assert.deepEqual([...new Set(box.materials)], [0, 1, 2, 3, 4, 5]);
  const cut = crater.subtract(box, { mesh: data('sphere'), matrix: new Matrix4().makeTranslation(0.5, 0, 0).toArray() });
  cut.materials.forEach((material, t) => {
    if (cut.operands[t] !== 0) return assert.equal(material, 0);
    // three.js gives the sides +x, -x, +y, -y, +z, -z the numbers 0 to 5.
    const axis = material >> 1;
    const side = material & 1 ? -0.5 : 0.5;
    for (let k = 0; k < 3; k++) near(cut.positions[cut.indices[t * 3 + k] * 3 + axis], side, 1e-6);
  });
});

test('open meshes are refused with a clear reason, unless allowed', () => {
  const open = data('box');
  open.indices = open.indices.slice(0, 30);
  assert.throws(() => crater.subtract(open, data('sphere')), (error) => error instanceof CraterError && error.code === 'open-mesh' && /4 of its edges/.test(error.message));
  assert.throws(() => crater.subtract(data('sphere'), open), /second mesh is not closed/);
  assert.ok(crater.subtract(open, data('sphere'), { allowOpen: true }).indices.length);
  assert.throws(() => crater.split(open, { point: [0, 0, 0], normal: [1, 0, 0] }), { code: 'open-mesh' });
});

test('wrong input', () => {
  const mesh = data('box');
  assert.throws(() => crater.inspect({ ...mesh, indices: new Uint32Array([0, 1, 99]) }), /only 24 exist/);
  assert.throws(() => crater.inspect({ positions: [0, 0, 0], indices: [0, 0, 0] }), /Float32Array/);
  assert.throws(() => crater.inspect({ ...mesh, uvs: new Float32Array(3) }), CraterError);
  assert.throws(() => crater.simplify(mesh, {}), /ratio/);
  assert.throws(() => crater.simplify(mesh, { ratio: 2 }), /ratio/);
  assert.throws(() => crater.raycast(mesh, [0, 0, 0, 0, 0, 0]), CraterError);
  assert.throws(() => crater.raycast(mesh, [0, 0, 0]), /6 numbers/);
  assert.throws(() => crater.closestPoints(mesh, [NaN, 0, 0]), /finite/);
  assert.throws(() => crater.subtract(mesh, { mesh, matrix: [1] }), /16 numbers/);
  assert.throws(() => crater.split(mesh, { point: [0, 0], normal: [1, 0, 0] }), /three numbers/);
  assert.throws(() => crater.readMesh(new Uint8Array([1, 2, 3])), CraterError);
  // The engine still works after errors.
  assert.equal(crater.inspect(mesh).triangles, 12);
});

test('repair closes flat and curved holes', () => {
  const whole = data('sphere');
  // Without the faces around one spot on the side.
  const beside = (t) => whole.positions[whole.indices[t * 3] * 3] < 0.5;
  const holed = { positions: whole.positions, indices: whole.indices.filter((_, i) => beside(Math.floor(i / 3))) };
  assert.equal(crater.inspect(holed).closed, false);
  const fixed = crater.repair(holed);
  assert.ok(fixed.closed && fixed.holesFilled >= 1);
  // The hole is a circle; the ball loses the cap above it.
  near(solid(fixed.mesh).volume, crater.inspect(whole).volume - (Math.PI * 0.1 ** 2 * (3 * 0.6 - 0.1)) / 3, 0.01);
  assert.equal(crater.repair(holed, { holes: 'none' }).closed, false);

  const lid = data('box');
  const flat = crater.repair({ positions: lid.positions, indices: lid.indices.slice(6) }, { holes: 'flat' });
  assert.ok(flat.closed);
  near(crater.inspect(flat.mesh).volume, 1);

  const inside = data('box');
  inside.indices = inside.indices.toReversed();
  const turned = crater.repair(inside);
  assert.equal(turned.trianglesFlipped, 12);
  near(crater.inspect(turned.mesh).volume, 1);
});

test('simplify keeps the shape, the UVs and sharp edges', () => {
  for (const [name, ratio] of [['sphere', 0.3], ['torus', 0.3], ['knot', 0.3]]) {
    const mesh = data(name);
    const before = crater.inspect(mesh);
    const after = crater.simplify(mesh, { ratio });
    const report = solid(after);
    assert.ok(report.triangles <= before.triangles * ratio * 1.1, `${name}: ${report.triangles}`);
    near(report.volume / before.volume, 1, 0.03);
    assert.ok(worstNormal(after) > 0.5, `${name}: ${worstNormal(after)}`);
    assert.ok(after.uvs);
  }
  // The rims of a cylinder hold its shape, so only the rings between them go.
  const tube = toMeshData(new CylinderGeometry(0.3, 0.3, 2, 48, 32), false);
  const fewer = crater.simplify(tube, { ratio: 0.1 });
  near(crater.inspect(fewer).volume / crater.inspect(tube).volume, 1, 0.005);
  assert.ok(worstNormal(fewer) > 0.95);
  const shape = { positions: data('torus').positions, indices: data('torus').indices };
  assert.ok(Math.abs(crater.inspect(crater.simplify(shape, { triangles: 500 })).triangles - 500) <= 4);
});

test('split halves add up and are closed', () => {
  for (const name of ['box', 'sphere', 'knot']) {
    const mesh = data(name);
    const { front, back } = crater.split(mesh, { point: [0.05, 0, 0], normal: [1, 0.3, 0.1] });
    near(solid(front).volume + solid(back).volume, crater.inspect(mesh).volume);
    assert.ok(worstNormal(front) > 0.5 && worstNormal(back) > 0.5);
  }
  const { front, back } = crater.split(data('box'), { point: [5, 0, 0], normal: [1, 0, 0] });
  assert.equal(front, null);
  assert.equal(back.indices.length, 36);
});

test('slice returns closed outlines, per layer', () => {
  const [ring] = crater.slice(data('cylinder'), { point: [0, 0.1, 0], normal: [0, 1, 0] });
  assert.ok(ring.closed);
  for (let i = 0; i < ring.points.length; i += 3) {
    near(ring.points[i + 1], 0.1);
    near(Math.hypot(ring.points[i], ring.points[i + 2]), 0.3, 1e-3);
  }
  const layers = crater.slice(data('torus'), { points: [[0, 0, 0], [0, 0, 0.1], [0, 0, 9]], normal: [0, 0, 1] });
  assert.deepEqual(layers.map((layer) => layer.length), [2, 2, 0]);
});

test('rays, nearest points and inside', () => {
  const box = data('box');
  const hits = crater.raycast(box, [0.1, 0.2, 5, 0, 0, -2, 5, 5, 5, 0, 1, 0]);
  assert.deepEqual([...hits.distances], [4.5, Infinity]);
  assert.equal(hits.triangles[1], -1);
  assert.deepEqual([...hits.normals.subarray(0, 3)].map((n) => n + 0), [0, 0, 1]);
  assert.equal(box.materials, undefined);
  assert.equal(Math.floor(hits.triangles[0] / 2), 4, 'the +z side');
  assert.equal(crater.raycast(box, [0, 0, 5, 0, 0, -1], 4).triangles[0], -1);
  const nearest = crater.closestPoints(box, [2, 0, 0, 0, 0, 0.4]);
  near(nearest.distances[0], 1.5);
  near(nearest.distances[1], 0.1);
  assert.deepEqual([...nearest.points.subarray(0, 3)], [0.5, 0, 0]);
  assert.deepEqual([...crater.contains(box, [0, 0, 0, 0.6, 0, 0])], [1, 0]);
});

test('files', () => {
  const box = data('box');
  for (const format of ['stl', 'stl-ascii', 'obj', 'ply', 'ply-ascii']) {
    const mesh = crater.readMesh(crater.writeMesh(box, format));
    near(solid(mesh).volume, 1);
    if (format !== 'stl' && format !== 'stl-ascii') assert.equal(mesh.uvs.length, 48);
  }
});

test('changed arrays are read again after release', () => {
  const box = data('box');
  near(crater.inspect(box).volume, 1);
  box.positions.forEach((v, i) => (box.positions[i] = v * 2));
  near(crater.inspect(box).volume, 1);
  crater.release(box);
  near(crater.inspect(box).volume, 8);
});

test('every plane can cut: through dense meshes, along faces and rows of vertices, and where it only touches', () => {
  const at = (y) => ({ point: [0, y, 0], normal: [0, 1, 0] });
  const plain = (geometry) => (({ positions, indices }) => ({ positions, indices }))(toMeshData(geometry, false));
  const cases = [
    [plain(new TorusKnotGeometry(0.75, 0.24, 1000, 100)), Array.from({ length: 30 }, (_, i) => ({ point: [0.001 * i, 0, 0], normal: [1, 0.2, 0.1] }))],
    [toMeshData(new BoxGeometry(1, 1, 1, 4, 4, 4)), [-0.5, -0.25, 0, 0.25, 0.5].map(at)],
    [toMeshData(new SphereGeometry(1, 32, 16)), [-1, 0, 1].map(at)],
    [toMeshData(new TorusGeometry(0.5, 0.2, 16, 48)), [0.3, 0.7, -0.3, 0].map(at)],
  ];
  for (const [mesh, planes] of cases) {
    const { volume } = crater.inspect(mesh);
    for (const plane of planes) {
      const { front, back } = crater.split(mesh, plane);
      const sum = [front, back].reduce((sum, part) => sum + (part ? solid(part).volume : 0), 0);
      near(sum, volume, 1e-5);
    }
  }
});

test('a plane through vertices leaves no triangles without area', () => {
  const mesh = toMeshData(new SphereGeometry(1, 176, 89), false);
  const flat = ({ positions, indices }) => {
    const [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
    let count = 0;
    for (let i = 0; i < indices.length; i += 3) {
      [a, b, c].forEach((corner, j) => corner.fromArray(positions, 3 * indices[i + j]));
      if (b.sub(a).cross(c.sub(a)).length() < 1e-12) count++;
    }
    return count;
  };
  for (const normal of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
    for (const cap of [true, false]) {
      const { front, back } = crater.split(mesh, { point: [0, 0, 0], normal }, { cap });
      for (const part of [front, back]) assert.equal(flat(part), 0, `${normal} ${cap}`);
    }
  }
});

test('a large flat triangle takes thousands of cut points', () => {
  const mesh = toMeshData(new TorusKnotGeometry(0.75, 0.24, 2000, 170), false);
  const box = toMeshData(new BoxGeometry(8, 8, 8), false);
  const cut = crater.subtract(mesh, { mesh: box, matrix: new Matrix4().makeRotationZ(0.2).setPosition(3.9, 0.8, 0).toArray() });
  assert.ok(cut.indices.length > 100_000);
  solid(cut);
});
