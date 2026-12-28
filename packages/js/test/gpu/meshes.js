import * as crater from '@uverse.dev/crater';
import { toMeshData } from '@uverse.dev/crater/three';
import * as THREE from 'three/webgpu';
import { shapes } from '../shapes.mjs';

/** The same numbers every time. */
export function numbers(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const spread = (count, size, random) => Float32Array.from({ length: count * 3 }, () => (random() - 0.5) * size);
function raysAt(count, random) {
  const [from, to] = [spread(count, 4, random), spread(count, 1, random)];
  return Float32Array.from({ length: count * 6 }, (_, i) => (i % 6 < 3 ? from : to)[Math.floor(i / 6) * 3 + (i % 3)] - (i % 6 < 3 ? 0 : from[Math.floor(i / 6) * 3 + (i % 3)]));
}

/** `--may-refuse=inspect,…` names what a weak driver may refuse. It has to do so with an error; a wrong result is never fine. */
const mayRefuse = new URLSearchParams(location.search).get('may-refuse')?.split(',') ?? [];
export const refusals = new Set();
export function refused(what, code) {
  if (code !== 'gpu-failed' || !mayRefuse.includes(what)) return false;
  refusals.add(what);
  return true;
}

/** What is different between two results, down to `tolerance` relative to 1. */
export function difference(got, want, tolerance = 0, path = 'the result') {
  if (ArrayBuffer.isView(want) || Array.isArray(want)) {
    if (got?.length !== want.length) return `${path} has ${got?.length} entries, not ${want.length}`;
    if (Array.isArray(want) && typeof want[0] === 'object') return want.map((item, i) => difference(got[i], item, tolerance, `${path}[${i}]`)).find(Boolean) ?? '';
    for (let i = 0; i < want.length; i++) if (got[i] !== want[i] && !(Math.abs(got[i] - want[i]) <= tolerance * Math.max(1, Math.abs(want[i])))) return `${path}[${i}] is ${got[i]}, not ${want[i]}`;
    return '';
  }
  if (typeof want === 'object' && want !== null) {
    if (typeof got !== 'object' || got === null) return `${path} is ${got}`;
    return [...new Set([...Object.keys(got), ...Object.keys(want)])].map((key) => difference(got[key], want[key], tolerance, `${path}.${key}`)).find(Boolean) ?? '';
  }
  return got === want || Math.abs(got - want) <= tolerance * Math.max(1, Math.abs(want)) ? '' : `${path} is ${got}, not ${want}`;
}

/** Every operation on one mesh, once on the GPU and once on the CPU. */
export async function compareMeshes(gpu, problems) {
  const random = numbers(7);
  const plain = ({ positions, indices }) => ({ positions, indices });
  const large = toMeshData(new THREE.TorusKnotGeometry(0.75, 0.24, 700, 70));
  const holes = plain(toMeshData(shapes.knot()));
  holes.indices = holes.indices.filter((_, i) => ![3, 4, 900, 901].includes(Math.floor(i / 3)));
  const broken = plain(large);
  broken.indices = broken.indices.filter((_, i) => Math.floor(i / 3) % 9000 !== 17);
  const meshes = { ...Object.fromEntries(Object.entries(shapes).map(([name, make]) => [name, toMeshData(make())])), 'knot without channels': plain(toMeshData(shapes.knot())), 'with holes': holes, large, 'large with holes': broken };
  const [points, rays] = [spread(3000, 2, random), raysAt(3000, random)];
  const planes = [{ point: [0.03, 0.02, 0.01], normal: [0.3, 1, 0.2] }, { point: [0, 0.11, 0], normal: [0, 1, 0] }, { point: [0, 50, 0], normal: [0, 1, 0] }];
  let checked = 0;
  for (const [name, mesh] of Object.entries(meshes)) {
    const check = async (what, run, tolerance = 0, same = difference) => {
      checked++;
      const result = (api) => run(api).then((value) => ({ value }), (error) => ({ code: error.code, message: error.message }));
      const [got, want] = [await result(gpu), await result(crater)];
      if (refused(what, got.code)) return;
      const wrong = got.message || want.message ? (got.code === want.code ? '' : `GPU: ${got.message ?? 'worked'}, CPU: ${want.message ?? 'worked'}`) : same(got.value, want.value, tolerance);
      if (wrong) problems.push(`${what}, ${name}: ${wrong}`);
    };
    await check('inspect', (api) => api.inspect(mesh), 1e-5);
    // On an edge both triangles are right, so only the place and the distance count.
    const places = (got, want, tolerance) => difference({ distances: got.distances, points: got.points }, { distances: want.distances, points: want.points }, tolerance);
    await check('raycast', (api) => api.raycast(mesh, rays), 1e-4, (got, want, tolerance) => {
      const others = got.triangles.reduce((sum, t, i) => sum + (t !== want.triangles[i]), 0);
      return places(got, want, tolerance) || (others > 30 ? `${others} other triangles` : '');
    });
    await check('raycast nearby', (api) => api.raycast(mesh, rays, 0.9), 1e-4, places);
    await check('closestPoints', (api) => api.closestPoints(mesh, points), 1e-4, (got, want, tolerance) => difference(got.distances, want.distances, tolerance));
    await check('contains', (api) => api.contains(mesh, points));
    for (const ratio of [0.5, 0.1]) await check(`simplify to ${ratio}`, (api) => api.simplify(mesh, { ratio }), 1e-3);
    await check('repair', (api) => api.repair(mesh));
    for (const plane of planes) {
      await check('split', (api) => api.split(mesh, plane, { capMaterial: 7 }));
      await check('split without cap', (api) => api.split(mesh, plane, { cap: false }));
      await check('slice', (api) => api.slice(mesh, plane));
    }
    await check('slice in layers', (api) => api.slice(mesh, { points: [-0.4, -0.2, 0, 0.13, 0.31].map((z) => [0, 0, z]), normal: [0, 0, 1] }));
    gpu.release(mesh);
  }
  // Several meshes at once, with stretching and materials.
  const at = (x, y) => new THREE.Matrix4().makeScale(0.5, 1, 0.7).setPosition(x, y, 0).toArray();
  const [box, sphere, cylinder] = ['box', 'sphere', 'cylinder'].map((name) => toMeshData(shapes[name]()));
  const others = [{ mesh: cylinder, matrix: at(-0.1, 0) }, { mesh: sphere, matrix: at(0.1, 0.2) }];
  for (const operation of ['union', 'subtract', 'intersect']) {
    checked++;
    const [got, want] = [await gpu[operation]({ mesh: box, matrix: at(0, 0) }, others), await crater[operation]({ mesh: box, matrix: at(0, 0) }, others)];
    const count = ({ operands, materials }) => Object.fromEntries([...new Set(Array.from(operands, (o, t) => `${o}.${materials[t]}`))].sort().map((key) => [key, true]));
    const [a, b] = [await crater.inspect(got), await crater.inspect(want)];
    const wrong = difference(count(got), count(want)) || difference([a.closed, a.volume, a.area], [b.closed, b.volume, b.area], 1e-4);
    if (wrong) problems.push(`${operation} of three: ${wrong}`);
  }
  return checked;
}

const middle = (values) => values.sort((a, b) => a - b)[values.length >> 1];

export async function measureMeshes(gpu) {
  const random = numbers(3);
  const [points, rays] = [spread(100_000, 2, random), raysAt(100_000, random)];
  const rows = [];
  for (const [size, geometry] of [['16k', new THREE.TorusKnotGeometry(0.75, 0.24, 200, 40)], ['200k', new THREE.TorusKnotGeometry(0.75, 0.24, 1000, 100)], ['1M', new THREE.TorusKnotGeometry(0.75, 0.24, 2500, 200)]]) {
    const { positions, indices } = toMeshData(geometry);
    const mesh = { positions, indices };
    const own = gpu.mesh(mesh);
    let step = 0;
    const plane = () => ({ point: [0.001 * ++step, 0, 0], normal: [1, 0.2, 0.1] });
    const waited = async (found) => (await gpu.device.queue.onSubmittedWorkDone(), found.dispose());
    const work = {
      raycast: [(api) => api.raycast(mesh, rays), async () => waited(await own.raycast(rays))],
      closestPoints: [(api) => api.closestPoints(mesh, points), async () => waited(await own.closestPoints(points))],
      contains: [(api) => api.contains(mesh, points), async () => waited(await own.contains(points))],
      inspect: [(api) => api.inspect(mesh)],
      split: [(api) => api.split(mesh, plane(), { cap: true })],
      slice: [(api) => api.slice(mesh, plane())],
      simplify: [(api) => api.simplify(mesh, { ratio: 0.1 })],
      repair: [(api) => api.repair(mesh)],
    };
    for (const [name, [run, stay]] of Object.entries(work)) {
      const modes = { cpu: () => run(crater), ...(stay && { gpu: stay }), gpuToCpu: () => run(gpu) };
      const row = { name: `${name} ${size}` };
      for (const [mode, go] of Object.entries(modes)) {
        const times = [];
        for (let round = 0; round < (['simplify', 'repair'].includes(name) ? 3 : 5); round++) {
          const started = performance.now();
          await go();
          times.push(performance.now() - started);
        }
        const [first, ...rest] = times;
        row[mode] = { first, again: middle(rest) };
      }
      rows.push(row);
    }
    own.dispose();
    gpu.release(mesh);
    await crater.release(mesh);
  }
  return rows;
}
