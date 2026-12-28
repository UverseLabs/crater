import { Matrix4 } from 'three';
import { toMeshData } from '@uverse.dev/crater/three';
import { shapes } from './shapes.mjs';

/** The same work everywhere. Returns one checksum per step, so that a difference names its step. */
export async function work(crater) {
  const sums = {};
  const note = (name, value) => (sums[name] = checksum(value));
  const data = (name) => toMeshData(shapes[name]());
  const matrix = new Matrix4().makeRotationX(0.7).setPosition(0.31, 0.27, 0.13).toArray();
  for (const [a, b] of [['box', 'sphere'], ['knot', 'cone'], ['loose', 'cylinder'], ['torus', 'capsule']]) {
    for (const operation of ['union', 'subtract', 'intersect']) note(`${operation} ${a} ${b}`, await crater[operation](data(a), { mesh: data(b), matrix }));
  }
  const knot = data('knot');
  note('simplify', await crater.simplify(knot, { ratio: 0.2 }));
  note('repair', await crater.repair({ positions: knot.positions, indices: knot.indices.slice(300) }));
  note('split', await crater.split(knot, { point: [0, 0, 0], normal: [1, 1, 0] }));
  note('slice', await crater.slice(knot, { points: [[0, 0, 0], [0, 0, 0.1]], normal: [0, 0, 1] }));
  const rays = Float32Array.from({ length: 6000 }, (_, i) => [((i * 7) % 100) / 100 - 0.5, ((i * 13) % 100) / 100 - 0.5, 3, 0, 0, -1][i % 6]);
  note('raycast', await crater.raycast(knot, rays));
  note('closestPoints', await crater.closestPoints(knot, rays));
  note('contains', await crater.contains(knot, rays));
  note('inspect', await crater.inspect(knot));
  note('file', await crater.readMesh(await crater.writeMesh(knot, 'stl')));
  return sums;
}

function checksum(value) {
  let hash = 2166136261;
  const byte = (b) => (hash = Math.imul(hash ^ b, 16777619));
  const visit = (item) => {
    if (ArrayBuffer.isView(item)) new Uint8Array(item.buffer, item.byteOffset, item.byteLength).forEach(byte);
    else if (item && typeof item === 'object') for (const key of Object.keys(item).sort()) visit(key), visit(item[key]);
    else for (const char of String(item)) byte(char.charCodeAt(0));
  };
  visit(value);
  return (hash >>> 0).toString(16);
}
