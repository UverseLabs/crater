import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import * as crater from '@uverse.dev/crater';
import { intersect, repair, simplify, split, subtract, toGeometry, toMeshData, union } from '@uverse.dev/crater/three';
import { shapes, worstNormal } from './shapes.mjs';

const [red, blue, green] = ['red', 'blue', 'green'].map((color) => new THREE.MeshStandardMaterial({ color, name: color }));
const volume = async (mesh) => {
  const report = await crater.inspect(toMeshData(mesh.geometry));
  assert.ok(report.closed, JSON.stringify(report));
  return report.volume;
};
const near = (value, target, tolerance = 1e-4) => assert.ok(Math.abs(value - target) <= tolerance, `${value} is not ${target}`);

test('a door in a wall: scaled meshes in groups, two materials', async () => {
  const wall = new THREE.Mesh(shapes.box(), red);
  wall.scale.set(4, 3, 0.2);
  wall.position.set(1, 1.5, 0);
  const door = new THREE.Mesh(shapes.box(), blue);
  door.scale.set(1, 2, 1);
  door.position.set(1, 1, 0);
  const house = new THREE.Group();
  house.rotation.y = 0.5;
  house.add(wall, door);
  const result = await subtract(wall, door);
  // The result is in the wall's own space, which is a unit cube.
  near((await volume(result)) * 4 * 3 * 0.2, 4 * 3 * 0.2 - 1 * 2 * 0.2);
  assert.deepEqual(result.material, [red, blue]);
  assert.deepEqual(result.position, wall.position);
  assert.deepEqual(result.scale, wall.scale);
  assert.equal(result.geometry.groups.length, 2);
  assert.ok(result.geometry.attributes.uv && result.geometry.attributes.normal);
  assert.equal(result.geometry.groups.reduce((sum, group) => sum + group.count, 0), result.geometry.index.count);
  assert.ok(worstNormal(toMeshData(result.geometry)) > 0.99);
});

test('one shared material stays one, several cutters, material arrays', async () => {
  const ball = new THREE.Mesh(shapes.sphere(), red);
  const [left, right] = [-0.4, 0.4].map((x) => {
    const mesh = new THREE.Mesh(shapes.cylinder(), red);
    mesh.position.x = x;
    return mesh;
  });
  const drilled = await subtract(ball, [left, right]);
  assert.equal(drilled.material, red);
  assert.equal(drilled.geometry.groups.length, 0);
  await volume(drilled);
  const dice = new THREE.Mesh(shapes.box(), [red, red, blue, blue, green, green]);
  const cut = await intersect(dice, ball);
  assert.deepEqual(cut.material, [red, blue, green]);
  await volume(cut);
  const { positions, indices, materials } = toMeshData(cut.geometry);
  materials.forEach((material, t) => {
    // The flat remains of the dice sit at ±0.5 on the axis of their colour.
    const on = (axis) => [0, 1, 2].every((k) => Math.abs(Math.abs(positions[indices[t * 3 + k] * 3 + axis]) - 0.5) < 1e-6);
    if (material) assert.ok(on(material));
  });
});

test('into reuses a mesh, and an edited geometry is read again', async () => {
  const shown = new THREE.Mesh(new THREE.BufferGeometry(), red);
  const box = new THREE.Mesh(shapes.box(), red);
  const ball = new THREE.Mesh(shapes.sphere(), blue);
  ball.position.set(0.3, 0.3, 0.3);
  assert.equal(await subtract(box, ball, { into: shown }), shown);
  const before = await volume(shown);
  box.geometry.scale(2, 2, 2);
  await subtract(box, ball, { into: shown });
  near(await volume(shown), 8 - (await volume(ball)));
  assert.ok(before < 1);
});

test('union, simplify, repair and split', async () => {
  const [box, ball] = [new THREE.Mesh(shapes.box(), red), new THREE.Mesh(shapes.sphere(), blue)];
  near((await volume(await union(box, ball))) + (await volume(await intersect(box, ball))), 1 + (await volume(ball)));
  const small = await simplify(ball, { ratio: 0.3 });
  assert.ok(small.geometry.index.count < ball.geometry.index.count * 0.35);
  const open = new THREE.Mesh(shapes.box(), red);
  open.geometry.setIndex([...open.geometry.index.array].slice(6));
  await assert.rejects(subtract(open, ball), { code: 'open-mesh' });
  const fixed = await repair(open);
  assert.ok(fixed.closed && fixed.mesh.geometry.attributes.normal);
  near(await volume(fixed.mesh), 1);

  box.position.x = 10;
  const { front, back } = await split(box, new THREE.Plane(new THREE.Vector3(1, 0, 0), -10.25), { cap: green });
  near(await volume(front), 0.25);
  near(await volume(back), 0.75);
  assert.deepEqual(front.material, [red, green]);
  const caps = front.geometry.groups.find((group) => group.materialIndex === 1);
  for (let i = 0; i < caps.count; i++) near(front.geometry.attributes.position.getX(front.geometry.index.getX(caps.start + i)), 0.25);
  const uncapped = await split(box, new THREE.Plane(new THREE.Vector3(1, 0, 0), -10), { cap: false });
  assert.equal((await crater.inspect(toMeshData(uncapped.front.geometry))).closed, false);
});

test('odd attribute layouts', async () => {
  const geometry = shapes.box();
  const packed = new THREE.InterleavedBuffer(new Float32Array(24 * 5), 5);
  const [position, uv] = [new THREE.InterleavedBufferAttribute(packed, 3, 0), new THREE.InterleavedBufferAttribute(packed, 2, 3)];
  for (let i = 0; i < 24; i++) {
    position.setXYZ(i, ...new THREE.Vector3().fromBufferAttribute(geometry.attributes.position, i));
    uv.setXY(i, geometry.attributes.uv.getX(i), geometry.attributes.uv.getY(i));
  }
  const odd = new THREE.BufferGeometry().setIndex(geometry.index);
  odd.setAttribute('position', position).setAttribute('uv', uv);
  odd.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(24 * 3).fill(51), 3, true));
  const mesh = toMeshData(odd);
  assert.deepEqual(mesh.positions, toMeshData(geometry).positions);
  assert.deepEqual(mesh.uvs, toMeshData(geometry).uvs);
  near(mesh.colors[0], 0.2);
  assert.equal(mesh.colors[3], 1);
  assert.equal(toMeshData(toGeometry(mesh)).positions.length, 72);
});
