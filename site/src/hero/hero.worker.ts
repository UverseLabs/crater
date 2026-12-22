/// <reference lib="webworker" />
/// <reference types="@webgpu/types" />
// The hero's own Crater worker: one robust surface Boolean per update,
// body − (impactor₀ ∪ impactor₁ ∪ …), on one of three lanes:
//
// - resident: Crater's GPU engine keeps the result in render-ready GPU
//   buffers, and this worker draws them on the same GPUDevice into a canvas
//   the page handed over (src/hero/resident.ts). Nothing is read back.
// - gpu: the GPU engine, with the mesh read back for the page to draw.
// - cpu: the CPU engine.
//
// In every lane the exact contacts, splitting and classification run on the
// CPU (wasm). Both GPU modes can plan the exact cut in the helper worker.
// They assemble and fence the same drawable geometry. Only GPU → CPU reads
// back its positions and indices. For host results this worker computes the
// shading data the page draws with: smooth normals across the body, the
// impactor's own normals on each crater wall (a crease at the rim), and a
// little occlusion in each crater. That pass is timed separately and never
// shown as Crater's time.
import { downloadSurface } from '../live/boolean-readback';
import { makeBody, moonMap } from './body';
import { toolDistance, toolNormal, type MorphParams } from './morph';
import { ResidentRenderer, WALL_INSIDE, WALL_OUTSIDE } from './resident';
import type { CarveResult, FrameState, GhostShape, HeroLane, HeroRequest, HeroResponse, OpenResult, RenderSettings, ResidentImpactor } from './protocol';
import type { PlanRequest } from './plan.worker';

/* eslint-disable @typescript-eslint/no-explicit-any */
let wasm: any;
let craters: any = null;
let adapter: string | null = null;
let level = 0;
let body: { positions: Float32Array; indices: Uint32Array } | null = null;

// Resident drawing.
let canvas: OffscreenCanvas | null = null;
let renderer: ResidentRenderer | null = null;
let latest: FrameState | null = null;
let renderFailed = false;
let watching = false;
let lastMesh: { mesh: any; impactors: ResidentImpactor[] } | null = null;
let rendererSettings = '';
// Frame pacing of the resident lane. The worker draws on its own animation
// frames (where the browser has them in workers), from the latest frame state
// the page sent, so the page's loop and the worker's run side by side instead
// of one waiting on the other. Up to two frames may be on the GPU at once: the
// completion of the last frame is never waited on before the next is drawn,
// so the browser's completion latency (several ms) does not cap the frame
// rate. While a Boolean's GPU work is pending only one frame may be queued
// ahead of it (it shares the queue). A Boolean starts right after a drawing,
// so its CPU stages run while that frame is on screen.
/** Something new to draw: a frame state or a Boolean's result. */
let dirty = false;
/** Frames submitted to the GPU and not finished yet. */
let inFlight = 0;
const MAX_IN_FLIGHT = 2;
/** A resident Boolean is running (its GPU work shares the queue). */
let carving = false;
/** When the page last sent a frame (its loop runs while this is recent). */
let lastFrameAt = -Infinity;
/** Counts Booleans started: a frame whose completion a Boolean held up is
 * not timed. */
let carveEpoch = 0;
/** Frames drawn; one in every TIME_EVERY is timed for the quality tier. */
let drawn = 0;
const TIME_EVERY = 6;
/** The GPU's time for the last frame timed (submission to completion, taken
 * only with no other frame on the GPU), sent once with the next frame. */
let gpuMs = 0;
/** The page's frame interval (ms), smoothed: how long a Boolean may wait
 * for the next drawing without costing more than a frame. */
let frameInterval = 16.7;
/** Frames skipped because the GPU still had MAX_IN_FLIGHT (QA trace). */
let skipped = 0;
type Raf = (callback: (now: number) => void) => number;
const workerRaf: Raf | null =
  typeof (self as unknown as { requestAnimationFrame?: Raf }).requestAnimationFrame === 'function'
    ? (self as unknown as { requestAnimationFrame: Raf }).requestAnimationFrame.bind(self)
    : null;
let rafArmed = false;
let rafSeen = -Infinity;
let timerArmed = false;
const ghostShapes = new Map<number, GhostShape>();

/** The resident lane's planner (a helper worker), once it is open. */
class Planner {
  private worker = new Worker(new URL('./plan.worker.ts', import.meta.url), { type: 'module' });
  private next = 1;
  private pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();
  constructor() {
    this.worker.onmessage = (event: MessageEvent<HeroResponse>) => {
      const reply = event.data;
      const entry = this.pending.get(reply.id);
      if (!entry) return;
      this.pending.delete(reply.id);
      if (reply.ok) entry.resolve(reply.value);
      else entry.reject(new Error(reply.error));
    };
  }
  call<T>(req: PlanRequest): Promise<T> {
    const id = this.next++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ id, req });
    });
  }
  terminate() {
    this.worker.terminate();
  }
}
let planner: Planner | null = null;

// The uniform clock. A Boolean's time, in every lane, runs from the moment
// its cut was taken (the page sampled the pose; `sampled`, absolute ms) to
// the moment the first frame showing its result is on screen: the animation
// frame after the one that drew it. The WebGL lanes take that stamp on the
// page; the resident lane takes it here, on this worker's own animation
// frames, and posts it (absolute ms) to the page.
/** Resident results waiting to be on screen (`drawn`: a frame has drawn
 * it). One replaced before any frame drew it never reached the screen and is
 * not timed. */
let pendingShow: { sampled: number; drawn: boolean; workMs: number; blockMs: number; planMs: number }[] = [];
/** The drawn results are on screen now. */
const stampShown = () => {
  const at = absolute();
  for (const p of pendingShow) if (p.drawn) post({ shown: at, sampled: p.sampled, workMs: p.workMs, blockMs: p.blockMs, planMs: p.planMs });
  pendingShow = pendingShow.filter((p) => !p.drawn);
};
const absolute = () => performance.timeOrigin + performance.now();

const post = (message: unknown, transfer: Transferable[] = []) => (self as DedicatedWorkerGlobalScope).postMessage(message, transfer);

async function open(pkg: string, wantGpu: boolean, detail: number, usePlanner: boolean): Promise<OpenResult> {
  if (!wasm) {
    wasm = await import(/* @vite-ignore */ `${pkg}crater_wasm.js`);
    await wasm.default({ module_or_path: `${pkg}crater_wasm_bg.wasm` });
  }
  craters?.free?.();
  body = makeBody(detail);
  const gpu = wantGpu && !!navigator.gpu;
  craters = await wasm.SiteCraters.create(body.positions, body.indices, gpu);
  // Browsers often keep the adapter's name private: an empty name with no
  // error still means the GPU engine is there.
  if (gpu && craters.gpuError) console.info('Crater hero: GPU lanes unavailable:', craters.gpuError);
  adapter = gpu && !craters.gpuError ? craters.gpuAdapter || 'WebGPU' : null;
  const device: GPUDevice | null = craters.gpuDevice;
  const session = craters;
  if (device) void device.lost.then((info) => {
    if (session !== craters) return;
    adapter = null;
    renderFailed = true;
    post({ renderError: `WebGPU device lost: ${info.message}`, deviceLost: true });
  });
  level = detail;
  planner?.terminate();
  planner = null;
  if (adapter && usePlanner) {
    // The planner gets this worker's body itself (copies), so both plan and
    // draw the same mesh. Without it the resident lane plans here.
    planner = new Planner();
    try {
      await planner.call({ op: 'open', pkg, positions: body.positions, indices: body.indices });
    } catch (error) {
      console.info('Crater hero: the GPU lane plans in the drawing worker:', (error as Error).message);
      planner.terminate();
      planner = null;
    }
  }
  const gpuIssue = !gpu ? 'unavailable' : craters.gpuError ? 'startup' : !adapter ? 'lost' : undefined;
  return { adapter, gpuIssue, bodyTriangles: craters.bodyTriangles as number, level };
}

async function setLevel(detail: number) {
  body = makeBody(detail);
  craters.setBody(body.positions, body.indices);
  renderer?.bakeBody(body.positions, body.indices);
  level = detail;
  await planner?.call({ op: 'body', positions: body.positions, indices: body.indices });
  return { adapter, bodyTriangles: craters.bodyTriangles as number, level };
}

function attach(settings: RenderSettings) {
  const device: GPUDevice | null = craters?.gpuDevice ?? null;
  if (!device || !canvas || !body) throw new Error('the resident lane needs WebGPU');
  // A tier change that leaves the drawing as it is keeps the pipelines.
  const key = JSON.stringify(settings);
  if (renderer && key === rendererSettings) return;
  renderer?.dispose();
  rendererSettings = key;
  renderer = new ResidentRenderer(device, canvas, settings);
  renderer.bakeBody(body.positions, body.indices);
  if (lastMesh) renderer.setMesh(lastMesh.mesh, lastMesh.impactors);
  for (const s of ghostShapes.values()) renderer.setGhostShape(s.code, s.data, s.indices);
  if (watching) return;
  watching = true;
  device.addEventListener('uncapturederror', (event) => {
    if (renderFailed) return;
    renderFailed = true;
    post({ renderError: String((event as GPUUncapturedErrorEvent).error?.message ?? 'WebGPU error') });
  });
}

function draw() {
  if (!renderer || !latest || renderFailed || !canvas || !dirty) return;
  if (inFlight >= (carving ? 1 : MAX_IN_FLIGHT)) {
    skipped++;
    return;
  }
  const t0 = performance.now();
  // The scene's clock runs on between the page's frame states (film grain,
  // drift), so each frame this worker draws is a frame of its own.
  const state = latest.time > 0 ? { ...latest, time: latest.time + (performance.now() - lastFrameAt) / 1000 } : latest;
  if (!renderer.render(state, canvas)) return;
  dirty = false;
  // This frame shows the pending result; it is on screen at the next
  // animation frame (or, without those, when this frame has completed).
  const showing = pendingShow.filter((p) => !p.drawn);
  for (const p of showing) p.drawn = true;
  const timed = inFlight === 0 && !carving && drawn++ % TIME_EVERY === 0;
  inFlight++;
  post({ presented: t0, gpuMs });
  gpuMs = 0;
  const epoch = carveEpoch;
  const device: GPUDevice = craters.gpuDevice;
  void device.queue.onSubmittedWorkDone().then(() => {
    inFlight--;
    if (!workerRaf && showing.length) {
      const at = absolute();
      // No animation frames here: the page stamps these at its next one.
      for (const p of showing) {
        if (pendingShow.includes(p)) post({ shown: at, sampled: p.sampled, workMs: p.workMs, blockMs: p.blockMs, planMs: p.planMs, fence: true });
      }
      pendingShow = pendingShow.filter((p) => !showing.includes(p));
    }
    if (timed && epoch === carveEpoch) gpuMs = performance.now() - t0;
    if (dirty) scheduleDraw();
  });
}

/** Draws on the worker's next animation frame; without one (or when the
 * browser sends none, as for a hidden canvas) on a timer. */
function scheduleDraw() {
  if (renderFailed) return;
  if (workerRaf && !rafArmed) {
    rafArmed = true;
    workerRaf((now) => {
      rafArmed = false;
      rafSeen = now;
      if (pendingShow.some((p) => p.drawn)) stampShown();
      // While the page's loop runs this worker draws every animation frame
      // of its own, as the page does in the WebGL lanes: its frame rate
      // does not hang on when the page's frame states arrive.
      if (performance.now() - lastFrameAt < 100) dirty = true;
      draw();
      // Keep drawing while the page's loop runs or something is left.
      if (dirty || pendingShow.length || performance.now() - lastFrameAt < 100) scheduleDraw();
    });
  }
  if (timerArmed) return;
  // The timer draws when no animation frame came for a while.
  const fallback = workerRaf ? Math.max(40, frameInterval * 2.5) : 0;
  timerArmed = true;
  setTimeout(() => {
    timerArmed = false;
    if (!dirty) return;
    if (!workerRaf || performance.now() - rafSeen > fallback) draw();
    if (dirty && !workerRaf) scheduleDraw();
  }, fallback);
}

/** Normals and occlusion for a read-back result. */
function shade(
  positions: Float32Array,
  indices: Uint32Array,
  source: Uint32Array | undefined,
  triangleStart: Uint32Array,
  impactors: ResidentImpactor[],
): Omit<CarveResult, 'ms' | 'shadeMs' | 'level' | 'lane'> {
  const V = positions.length / 3;
  const T = indices.length / 3;
  const K = impactors.length;
  const toShape = (k: number, x: number, y: number, z: number): [number, number, number] => {
    const m = impactors[k];
    const r = m.rot;
    const qx = x - m.centre[0], qy = y - m.centre[1], qz = z - m.centre[2];
    return [(r[0] * qx + r[1] * qy + r[2] * qz) / m.size, (r[3] * qx + r[4] * qy + r[5] * qz) / m.size, (r[6] * qx + r[7] * qy + r[8] * qz) / m.size];
  };
  // Which impactor cut each triangle (−1: the body). The CPU lane reports
  // provenance; otherwise a triangle is the impactor's when its centre lies
  // on that shape's surface.
  const owner = new Int16Array(T).fill(-1);
  for (let t = 0; t < T; t++) {
    const s = source?.[t] ?? 0xfffffffe;
    if (s === 0xffffffff) continue;
    if (s !== 0xfffffffe) {
      let k = 0;
      while (k < K - 1 && s >= triangleStart[k + 1]) k++;
      owner[t] = k;
      continue;
    }
    const a = indices[t * 3] * 3, b = indices[t * 3 + 1] * 3, c = indices[t * 3 + 2] * 3;
    const mx = (positions[a] + positions[b] + positions[c]) / 3;
    const my = (positions[a + 1] + positions[b + 1] + positions[c + 1]) / 3;
    const mz = (positions[a + 2] + positions[b + 2] + positions[c + 2]) / 3;
    let best = Infinity;
    for (let k = 0; k < K; k++) {
      const [lx, ly, lz] = toShape(k, mx, my, mz);
      const d = toolDistance(impactors[k].code, impactors[k].params as MorphParams, lx, ly, lz);
      if (d > -WALL_INSIDE && d < WALL_OUTSIDE && Math.abs(d) < best) {
        best = Math.abs(d);
        owner[t] = k;
      }
    }
  }
  // Crater walls get vertices of their own, one set per triangle: the rim is
  // a crease, and so is every edge of a polyhedral impactor.
  let wall = 0;
  for (let t = 0; t < T; t++) if (owner[t] >= 0) wall++;
  const N = V + wall * 3;
  const outPositions = new Float32Array(N * 3);
  outPositions.set(positions);
  const normals = new Float32Array(N * 3);
  const ao = new Uint8Array(N).fill(255);
  const bounce = new Uint8Array(N);
  const outIndices = new Uint32Array(T * 3);
  let next = V;
  for (let t = 0; t < T; t++) {
    const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const a = i0 * 3, b = i1 * 3, c = i2 * 3;
    const k = owner[t];
    if (k >= 0) {
      const m = impactors[k];
      const r = m.rot;
      const cx = (positions[a] + positions[b] + positions[c]) / 3;
      const cy = (positions[a + 1] + positions[b + 1] + positions[c + 1]) / 3;
      const cz = (positions[a + 2] + positions[b + 2] + positions[c + 2]) / 3;
      const depth = Math.max(1e-4, m.rim - m.floor);
      for (const i of [i0, i1, i2]) {
        const px = positions[i * 3], py = positions[i * 3 + 1], pz = positions[i * 3 + 2];
        // The shape's normal a little inside the triangle, so a corner on an
        // edge of the shape takes this face's side of it.
        const [lx, ly, lz] = toShape(k, px + 0.05 * (cx - px), py + 0.05 * (cy - py), pz + 0.05 * (cz - pz));
        const [gx, gy, gz] = toolNormal(m.code, m.params as MorphParams, lx, ly, lz);
        // Into the cavity: the result's outward normal on a crater wall.
        normals[next * 3] = -(r[0] * gx + r[3] * gy + r[6] * gz);
        normals[next * 3 + 1] = -(r[1] * gx + r[4] * gy + r[7] * gz);
        normals[next * 3 + 2] = -(r[2] * gx + r[5] * gy + r[8] * gz);
        outPositions[next * 3] = px;
        outPositions[next * 3 + 1] = py;
        outPositions[next * 3 + 2] = pz;
        const height = px * r[3] + py * r[4] + pz * r[5];
        const x = Math.min(1, Math.max(0, (m.rim - height) / depth));
        ao[next] = Math.round(255 * (1 - 0.42 * Math.pow(x, 1.4)));
        // 255: the visitor's tool (its walls show the interior), 254: an
        // automatic crater; both take the bounced light.
        bounce[next] = m.core ? 255 : 254;
        outIndices[t * 3 + (i === i0 ? 0 : i === i1 ? 1 : 2)] = next++;
      }
      continue;
    }
    outIndices[t * 3] = i0;
    outIndices[t * 3 + 1] = i1;
    outIndices[t * 3 + 2] = i2;
    // Area-weighted face normal into the body's vertices.
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const i of [a, b, c]) {
      normals[i] += nx;
      normals[i + 1] += ny;
      normals[i + 2] += nz;
    }
  }
  for (let v = 0; v < V; v++) {
    const i = v * 3;
    const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= l;
    normals[i + 1] /= l;
    normals[i + 2] /= l;
  }
  return { positions: outPositions, normals, ao, bounce, indices: outIndices, triangles: T };
}

async function carve(req: Extract<HeroRequest, { op: 'carve' }>): Promise<{ value: CarveResult; transfer?: Transferable[] }> {
  if (!craters) throw new Error('the hero body is not open');
  const lane: HeroLane = req.lane;
  for (const s of req.shapes ?? []) {
    ghostShapes.set(s.code, s);
    renderer?.setGhostShape(s.code, s.data, s.indices);
  }
  const hostResult = (out: { positions: Float32Array; indices: Uint32Array; source?: Uint32Array }, ms: number) => {
    const start = performance.now();
    const shaded = shade(out.positions, out.indices, out.source, req.triangleStart, req.impactors);
    const value: CarveResult = { ...shaded, ms, shadeMs: performance.now() - start, level, lane };
    return { value, transfer: [value.positions.buffer, value.normals.buffer, value.ao.buffer, value.bounce.buffer, value.indices.buffer] as ArrayBuffer[] };
  };
  if (lane !== 'cpu') {
    const t0 = performance.now();
    let mesh;
    // The longest stretch the Boolean held this thread (no drawing then).
    let blockMs = 0;
    // The plan's own time in the helper worker.
    let planMs = 0;
    if (planner) {
      // The plan comes from the helper worker; this thread keeps drawing
      // meanwhile and only has the GPU assemble it (no wasm Boolean here).
      const planned = await planner.call<{ plan: Uint32Array; ms: number }>({ op: 'plan', positions: req.positions, indices: req.indices });
      const plan = planned.plan;
      planMs = planned.ms;
      carveEpoch++;
      const b0 = performance.now();
      mesh = craters.carveResidentPlan(req.positions, req.indices, plan);
      blockMs = performance.now() - b0;
    } else {
      carveEpoch++;
      carving = true;
      let beat = t0;
      const heart = setInterval(() => {
        const now = performance.now();
        blockMs = Math.max(blockMs, now - beat);
        beat = now;
      }, 1);
      try {
        mesh = await craters.carveResident(req.positions, req.indices).finally(() => {
          blockMs = Math.max(blockMs, performance.now() - beat);
        });
      } finally {
        carving = false;
        clearInterval(heart);
      }
    }
    // Each cut replaces the prior buffer lease, including a cut for WebGL.
    // A new renderer must only bind the current buffers.
    lastMesh = { mesh, impactors: req.impactors };
    if (renderer && !renderFailed) renderer.setMesh(mesh, req.impactors);
    await (craters.gpuDevice as GPUDevice).queue.onSubmittedWorkDone();
    if (lane === 'gpu') {
      const out = await downloadSurface(craters.previewBuffers());
      return hostResult(out, performance.now() - t0);
    }
    if (!renderer) throw new Error('the resident lane has no canvas');
    const ms = performance.now() - t0;
    pendingShow = pendingShow.filter((p) => p.drawn);
    pendingShow.push({ sampled: req.sampled, drawn: false, workMs: ms, blockMs, planMs });
    if (latest && (workerRaf || performance.now() - lastFrameAt > 100)) {
      dirty = true;
      // Drawn on the next animation frame, as the WebGL lanes draw theirs:
      // a frame drawn outside one reaches the screen no sooner, and the
      // uniform clock's stamp (the animation frame after the drawing) holds
      // only for frames drawn in one.
      scheduleDraw();
    }
    const empty = { positions: new Float32Array(0), normals: new Float32Array(0), ao: new Uint8Array(0), bounce: new Uint8Array(0), indices: new Uint32Array(0) };
    return { value: { ...empty, triangles: mesh.triangles as number, ms, shadeMs: 0, blockMs, planMs, skipped, level, lane } };
  }
  const t0 = performance.now();
  const out = await craters.carve(req.positions, req.indices, 'cpu');
  return hostResult(out, performance.now() - t0);
}

async function handle(req: HeroRequest): Promise<{ value: unknown; transfer?: Transferable[] }> {
  switch (req.op) {
    case 'open':
      return { value: await open(req.pkg, req.gpu, req.level, req.planner !== false) };
    case 'level':
      return { value: await setLevel(req.level) };
    case 'attach':
      canvas = req.canvas;
      attach(req.settings);
      return { value: true };
    case 'settings':
      if (renderer && body) {
        attach(req.settings);
        dirty = true;
        if (latest) scheduleDraw();
      }
      return { value: true };
    case 'moon': {
      // A copy: the resident lane keeps sampling the cached bytes.
      const map = moonMap().slice();
      return { value: map, transfer: [map.buffer] };
    }
    case 'carve':
      return carve(req);
  }
}

let queue = Promise.resolve();
self.onmessage = (event: MessageEvent<{ id: number; req: HeroRequest } | { frame: FrameState }>) => {
  const data = event.data;
  if ('frame' in data) {
    // Frames bypass the request queue: the latest one wins.
    latest = data.frame;
    const now = performance.now();
    if (now - lastFrameAt < 100) frameInterval += (now - lastFrameAt - frameInterval) * 0.1;
    lastFrameAt = now;
    dirty = true;
    scheduleDraw();
    return;
  }
  const { id, req } = data;
  queue = queue.then(async () => {
    try {
      const { value, transfer } = await handle(req);
      const reply: HeroResponse = { id, ok: true, value };
      post(reply, transfer ?? []);
    } catch (error) {
      const reply: HeroResponse = { id, ok: false, error: String((error as Error)?.message ?? error) };
      post(reply);
    }
  });
};
