import * as crater from '@uverse.dev/crater';
import * as THREE from 'three';
import { subtract } from '@uverse.dev/crater/three';
import { work } from '../work.mjs';

const workers = [];
const Native = globalThis.Worker;
globalThis.Worker = class extends Native {
  constructor(...args) {
    super(...args);
    workers.push(this);
  }
};

async function run() {
  const mode = new URLSearchParams(location.search).get('mode');
  if (mode === 'no-worker') crater.configure({ worker: false });
  const started = performance.now();
  await crater.ready();
  const ready = performance.now() - started;
  const sums = await work(crater);

  // The page keeps drawing while a large mesh is cut.
  const big = new THREE.Mesh(new THREE.SphereGeometry(1, 700, 500));
  const tool = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.3, 3, 64));
  let [last, longest, running] = [performance.now(), 0, true];
  const beat = setInterval(() => {
    const now = performance.now();
    if (running) longest = Math.max(longest, now - last);
    last = now;
  }, 2);
  const cutStarted = performance.now();
  await subtract(big, tool);
  const first = performance.now() - cutStarted;
  tool.position.x = 0.1;
  const againStarted = performance.now();
  await subtract(big, tool);
  const again = performance.now() - againStarted;
  running = false;
  clearInterval(beat);

  // Errors come back with their code, and work goes on.
  const open = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 2]) };
  const refused = await crater.subtract(open, open).then(() => null, (error) => [error instanceof crater.CraterError, error.code]);
  await crater.release(open);
  const { triangles } = await crater.inspect(open);
  return { sums, workers: workers.length, ready, first, again, longest, refused, triangles };
}

run().then(
  (result) => (globalThis.result = result),
  (error) => (globalThis.result = { failed: `${error?.stack ?? error}` }),
);
