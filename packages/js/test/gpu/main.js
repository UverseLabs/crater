import { compareEverySetting } from './settings.js';
import * as crater from '@uverse.dev/crater';
import { subtract, toGeometry, toMeshData } from '@uverse.dev/crater/three';
import { LiveBoolean, loadGpu, toGpuGeometry } from '@uverse.dev/crater/three-gpu';
import * as THREE from 'three/webgpu';
import { shapes, worstNormal } from '../shapes.mjs';
import { compareMeshes, measureMeshes, refusals } from './meshes.js';
import { compareResident } from './resident.js';
import { compareFailures, compareHelpers, compareOperations, compareSettings, measureOperations } from './operations.js';

const at = (x, y, z, { turn = 0.4, scale = [1, 1, 1] } = {}) =>
  new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(turn, turn / 2, 0.1)), new THREE.Vector3(...scale));
const data = (name) => toMeshData(shapes[name]());
const sheared = new THREE.Matrix4().makeShear(0.3, 0, 0.1, 0, 0, 0.2).setPosition(0.3, 0.2, 0.1);

/** GPU results, copied back, must be the solids that the CPU makes. */
async function compare(gpu, problems) {
  const plain = ({ positions, indices }) => ({ positions, indices });
  const box = data('box');
  const painted = { ...box, colors: new Float32Array((box.positions.length / 3) * 4).fill(0.5) };
  const tangents = (geometry) => (geometry.computeTangents(), toMeshData(geometry));
  const cases = {
    moved: [box, data('sphere'), at(0.4, 0.3, 0.2)],
    'many materials': [box, data('cylinder'), at(0.1, 0, 0)],
    knot: [data('knot'), data('torus'), at(0.2, 0.1, 0)],
    larger: [box, data('cone'), at(0.2, 0.3, 0.1, { scale: [1.7, 1.7, 1.7] })],
    mirrored: [data('capsule'), data('knot'), at(0.1, 0.2, 0, { scale: [-1, 1, 1] })],
    stretched: [box, data('sphere'), at(0.4, 0.3, 0.2, { scale: [1, 2, 0.5] })],
    sheared: [box, data('sphere'), sheared],
    'no normals': [plain(box), data('sphere'), at(0.4, 0.3, 0.2)],
    'only one with colours': [painted, data('sphere'), at(0.4, 0.3, 0.2)],
    tangents: [tangents(shapes.box()), tangents(shapes.sphere()), at(0.4, 0.3, 0.2, { scale: [-1, 1, 1] })],
    apart: [box, data('sphere'), at(5, 0, 0)],
    inside: [box, data('sphere'), at(0, 0, 0, { scale: [0.5, 0.5, 0.5] })],
    'nothing left': [data('cone'), box, at(0, 0, 0, { turn: 0, scale: [3, 3, 3] })],
  };
  let checked = 0;
  for (const [name, [a, b, matrix]] of Object.entries(cases)) {
    for (const operation of ['union', 'subtract', 'intersect']) {
      const fail = (what) => problems.push(`${operation}, ${name}: ${what}`);
      const cut = gpu.boolean(operation, a, b);
      // The second update reuses the buffers and must leave nothing of the first.
      await cut.update(at(0.15, 0.1, 0.05).toArray());
      await cut.update(matrix.toArray());
      const got = await cut.read();
      const drawn = cut.groups.reduce((sum, group) => sum + group.count, 0);
      cut.dispose();
      const want = await crater[operation](a, { mesh: b, matrix: matrix.toArray() });
      if (drawn !== got.indices.length) fail(`${drawn} indices in groups, ${got.indices.length} in all`);
      if (got.indices.length !== want.indices.length) fail(`${got.indices.length / 3} triangles, not ${want.indices.length / 3}`);
      checked++;
      if (!want.indices.length) continue;
      const [g, w] = [await crater.inspect(got), await crater.inspect(want)];
      if (!g.closed) fail(`${g.openEdges} open edges`);
      if (Math.abs(g.volume - w.volume) > 1e-6 * Math.abs(w.volume)) fail(`volume ${g.volume}, not ${w.volume}`);
      if (Math.abs(g.area - w.area) > 1e-6 * w.area) fail(`area ${g.area}, not ${w.area}`);
      for (const channel of ['normals', 'uvs', 'colors', 'tangents']) {
        if (channel === 'normals' ? !got.normals : !!got[channel] !== !!want[channel]) fail(`${channel} ${got[channel] ? 'extra' : 'missing'}`);
      }
      if (worstNormal(got) < 0.5) fail(`a normal is off: ${worstNormal(got)}`);
      const difference = compareCorners(got, want);
      if (difference) fail(difference);
    }
  }
  return checked;
}

/** The same triangles with the same values at their corners, in any order. */
function compareCorners(got, want) {
  const list = (mesh, channels) => {
    const all = new Map();
    for (let t = 0; t < mesh.indices.length; t += 3) {
      const corners = [0, 1, 2].map((k) => {
        const v = mesh.indices[t + k];
        return { key: [...mesh.positions.subarray(v * 3, v * 3 + 3)].map((x) => x.toFixed(5).replace('-0.00000', '0.00000')).join(), values: channels.flatMap(([c, n]) => [...mesh[c].subarray(v * n, v * n + n)]) };
      });
      corners.sort((a, b) => (a.key < b.key ? -1 : 1));
      all.set(corners.map((c) => c.key).join(' '), [...corners.flatMap((c) => c.values), mesh.operands[t / 3], mesh.materials?.[t / 3] ?? 0]);
    }
    return all;
  };
  const channels = [['normals', 3], ['uvs', 2], ['colors', 4], ['tangents', 4]].filter(([c]) => got[c] && want[c]);
  const [g, w] = [list(got, channels), list(want, channels)];
  let missing = 0;
  let wrong = 0;
  for (const [key, values] of w) {
    const other = g.get(key);
    if (!other) missing++;
    else if (values.some((value, i) => Math.abs(value - other[i]) > 2e-3)) wrong++;
  }
  // Rounding to five digits separates a few corners that are equal.
  return missing > 0.02 * w.size || wrong ? `${missing} of ${w.size} triangles missing, ${wrong} with other values` : '';
}

/** What three.js draws from GPU memory must look like the CPU's result. */
async function draw(gpu, problems) {
  const size = 256;
  const renderer = new THREE.WebGPURenderer({ device: gpu.device });
  renderer.setSize(size, size);
  document.body.append(renderer.domElement);
  await renderer.init();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 50);
  camera.position.set(1.5, 1.3, 2);
  camera.lookAt(0, 0, 0);
  const target = new THREE.RenderTarget(size, size);
  const picture = async (mesh) => {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#102030');
    const sun = new THREE.DirectionalLight('white', 3);
    sun.position.set(3, 4, 2);
    scene.add(sun, new THREE.AmbientLight('white', 0.5), mesh);
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    return renderer.readRenderTargetPixelsAsync(target, 0, 0, size, size);
  };
  const paint = (color) => new THREE.MeshStandardMaterial({ color });
  const texture = new THREE.DataTexture(Uint8Array.from({ length: 16 * 16 * 4 }, (_, i) => (i % 4 === 3 || ((i >> 2) ^ (i >> 6)) & 1 ? 255 : 60)), 16, 16);
  texture.needsUpdate = true;
  const pairs = {
    'two materials': [paint('#c0c0c8'), paint('#ff7a1a')],
    'one material': (() => { const one = paint('#80c0ff'); return [one, one]; })(),
    'six materials and a texture': [['red', 'lime', 'blue', 'yellow', 'cyan', 'magenta'].map(paint), new THREE.MeshStandardMaterial({ map: texture })],
  };
  const different = {};
  for (const [name, [first, second]] of Object.entries(pairs)) {
    const body = new THREE.Mesh(shapes.box(), first);
    body.position.set(0.1, -0.1, 0);
    body.rotation.y = 0.3;
    const tool = new THREE.Mesh(shapes.sphere(), second);
    const live = new LiveBoolean(gpu, renderer, 'subtract', body, tool);
    for (const x of [0.1, 0.3, 0.55]) {
      tool.position.set(x, 0.4, 0.5);
      // Only the last of many calls has to be on screen.
      await Promise.all([live.update(), live.update(), live.update()]);
      const [gpuPicture, cpuPicture] = [await picture(live.mesh), await picture(await subtract(body, tool))];
      let count = 0;
      for (let i = 0; i < gpuPicture.length; i += 4) if ([0, 1, 2].some((k) => Math.abs(gpuPicture[i + k] - cpuPicture[i + k]) > 8)) count++;
      const background = [...gpuPicture.slice(0, 4)].join();
      let shown = 0;
      for (let i = 0; i < gpuPicture.length; i += 4) if (gpuPicture.slice(i, i + 4).join() !== background) shown++;
      different[name] = Math.max(different[name] ?? 0, count);
      if (shown < 3000) problems.push(`${name}: only ${shown} pixels are drawn`);
      if (count > 20) problems.push(`${name}: ${count} pixels differ at ${x}`);
    }
    const saved = await live.toMesh();
    const report = await crater.inspect(toMeshData(saved.geometry));
    if (!report.closed) problems.push(`${name}: the copy is not closed`);
    live.dispose();
  }
  // Other results, drawn from the GPU and from their copies on the CPU.
  const knot = gpu.mesh(data('knot'));
  const flat = new THREE.MeshStandardMaterial({ color: '#c0c0c8', flatShading: true, side: THREE.DoubleSide });
  const smooth = new THREE.MeshStandardMaterial({ map: texture });
  const white = new THREE.MeshStandardMaterial({ color: '#c0c0c8' });
  const field = await crater.distanceField(data('knot'), { size: [30, 30, 30] });
  const surface = (material) => (geometry) => new THREE.Mesh(geometry, material);
  const results = {
    smooth: [await knot.smooth(), surface(smooth)],
    extract: [await knot.extract(Array.from({ length: 900 }, (_, t) => t)), surface(smooth)],
    merge: [await gpu.resident.merge([data('box'), { mesh: data('sphere'), matrix: at(0.5, 0.5, 0.5).toArray() }]), surface(smooth)],
    levelSet: [await gpu.resident.levelSet(field), surface(flat)],
    sphere: [await gpu.resident.sphere(), surface(white)],
    sampleSurface: [await knot.sampleSurface(20000), (geometry) => new THREE.Points(geometry, new THREE.PointsMaterial({ color: 'white' }))],
    sharpEdges: [await knot.sharpEdges(5), (geometry) => new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: 'white' }))],
  };
  for (const [name, [result, object]] of Object.entries(results)) {
    const copy = await result.read();
    const plain = copy.indices ? toGeometry(copy) : new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(copy.points ?? copy, 3));
    // three.js itself draws a few pixels differently with 16-bit indices.
    if (copy.indices) plain.setIndex(new THREE.BufferAttribute(Uint32Array.from(plain.index.array), 1)).clearGroups();
    const geometry = await toGpuGeometry(gpu, renderer, result);
    if (copy.indices && !copy.normals) plain.deleteAttribute('normal');
    const [a, b] = [await picture(object(geometry)), await picture(object(plain))];
    let [count, shown] = [0, 0];
    for (let i = 0; i < a.length; i += 4) {
      if ([0, 1, 2].some((k) => Math.abs(a[i + k] - b[i + k]) > 8)) count++;
      if ([0, 1, 2].some((k) => a[i + k] !== a[k])) shown++;
    }
    different[name] = count;
    if (shown < 500) problems.push(`${name}: only ${shown} pixels are drawn`);
    if (count) problems.push(`${name}: ${count} pixels differ`);
    geometry.dispose();
  }
  knot.dispose();
  const other = new LiveBoolean(gpu, new THREE.WebGPURenderer(), 'subtract', new THREE.Mesh(shapes.box()), new THREE.Mesh(shapes.sphere()));
  const refused = await other.update().then(() => 'nothing', (error) => error.message);
  if (!refused.includes("Crater's device")) problems.push(`a renderer with another device: ${refused}`);
  return different;
}

const middle = (values) => values.sort((a, b) => a - b)[values.length >> 1];

async function measure(gpu) {
  const rows = [];
  for (const [name, geometry] of [
    ['16k', new THREE.TorusKnotGeometry(0.75, 0.24, 200, 40)],
    ['200k', new THREE.SphereGeometry(1, 400, 250)],
    ['1M', new THREE.SphereGeometry(1, 1000, 500)],
    ['2.7M', new THREE.SphereGeometry(1, 1500, 900)],
  ]) {
    const [a, b] = [toMeshData(geometry), toMeshData(new THREE.SphereGeometry(0.42, 48, 32))];
    const cut = gpu.boolean('subtract', a, b);
    let step = 0;
    const next = () => new THREE.Matrix4().makeTranslation(0.9 + 0.0021 * ++step, 0.1 + 0.0017 * step, 0).toArray();
    const modes = {
      cpu: () => crater.subtract(a, { mesh: b, matrix: next() }),
      gpu: async () => { await cut.update(next()); await gpu.device.queue.onSubmittedWorkDone(); },
      gpuToCpu: async () => { await cut.update(next()); await cut.read(); },
    };
    const times = {};
    for (let round = 0; round < 10; round++) {
      for (const [mode, run] of Object.entries(modes)) {
        const started = performance.now();
        await run();
        (times[mode] ??= []).push(performance.now() - started);
      }
    }
    rows.push({ name, ...Object.fromEntries(Object.entries(times).map(([mode, [first, ...rest]]) => [mode, { first, again: middle(rest) }])) });
    cut.dispose();
    await crater.release(a);
  }
  return rows;
}

async function run() {
  const started = performance.now();
  const gpu = await loadGpu().catch((error) => error);
  if (gpu instanceof crater.CraterError) return { missing: `${gpu.code}: ${gpu.message}` };
  const problems = [];
  gpu.device.addEventListener('uncapturederror', ({ error }) => problems.push(error.message));
  const ready = performance.now() - started;
  const open = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 2]) };
  const refused = await gpu.boolean('subtract', open, open).update().then(() => null, (error) => error.code);
  if (refused !== 'open-mesh') problems.push(`an open mesh: ${refused}`);
  const query = new URLSearchParams(location.search);
  const parts = {
    booleans: () => compare(gpu, problems),
    meshes: () => compareMeshes(gpu, problems),
    operations: () => compareOperations(gpu, problems),
    settings: async () => (await compareSettings(gpu, problems)) + (await compareEverySetting(gpu, problems)),
    resident: () => compareResident(gpu, problems),
    helpers: () => compareHelpers(gpu, problems),
    failures: () => compareFailures(loadGpu, problems),
    pictures: async () => ((different = await draw(gpu, problems)), 0),
    speed: async () => (speed.push(...(await measure(gpu)), ...(await measureMeshes(gpu))), 0),
    'speed-operations': async () => (speed.push(...(await measureOperations(gpu))), 0),
  };
  let [checked, different] = [0, undefined];
  const speed = [];
  const wanted = query.get('only')?.split(',') ?? Object.keys(parts).filter((name) => !name.startsWith('speed') || query.has('measure'));
  for (const part of wanted) checked += await parts[part]();
  return { ready, checked, different, speed, problems, refused: [...refusals], uploaded: compareResident.uploaded };
}

run().then(
  (result) => (globalThis.result = result),
  (error) => (globalThis.result = { failed: `${error?.stack ?? error}` }),
);
