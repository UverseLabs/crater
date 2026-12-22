/// <reference lib="webworker" />
// Crater's WebAssembly build on one CPU thread, for the editor and the tool
// pages. Meshes arrive once and are kept by id (the page decides which to
// drop), so moving a slider does not copy a model again. Nothing here talks to
// a server, except to load the wasm itself.
import type { CallName, Calls, Facts, MeshData, Shape } from './types';

export type WorkerRequest =
  | { kind: 'mesh'; key: number; mesh: MeshData }
  | { kind: 'drop'; keys: number[] }
  | { kind: 'call'; id: number; pkg: string; name: CallName; args: Record<string, unknown> };
export type WorkerReply = { id: number; ms: number; value: unknown } | { id: number; error: string };

/* eslint-disable @typescript-eslint/no-explicit-any */
let wasm: any;
let ready: Promise<void> | undefined;
const meshes = new Map<number, MeshData>();
/** The prepared form of the mesh used last: a slider asks for the same one again and again. */
let prepared: { mesh: MeshData; site: any; smoothing?: boolean } | undefined;

async function load(pkg: string) {
  wasm = await import(/* @vite-ignore */ `${pkg}crater_wasm.js`);
  await wasm.default({ module_or_path: `${pkg}crater_wasm_bg.wasm` });
}

function site(mesh: MeshData): any {
  if (prepared?.mesh !== mesh) {
    prepared?.site.free();
    prepared = undefined;
    prepared = { mesh, site: new wasm.SiteMesh(mesh.positions, mesh.indices) };
  }
  return prepared!.site;
}

const pick = (m: any): MeshData => ({ positions: m.positions, indices: m.indices });

/** Three corners per triangle, for the exact weld. */
function soup({ positions, indices }: MeshData): Float32Array {
  const out = new Float32Array(indices.length * 3);
  for (let i = 0; i < indices.length; i++) {
    const v = indices[i] * 3;
    out[i * 3] = positions[v];
    out[i * 3 + 1] = positions[v + 1];
    out[i * 3 + 2] = positions[v + 2];
  }
  return out;
}

/** Visits every edge once with the number of faces on it and whether those faces agree. */
function eachEdge({ positions, indices }: MeshData, visit: (a: number, b: number, faces: number, agree: boolean) => void) {
  const n = positions.length / 3;
  const keys = new Float64Array(indices.length);
  for (let t = 0; t < indices.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[t + k];
      const b = indices[t + ((k + 1) % 3)];
      // The last bit is the direction, so equal edges sort together.
      keys[t + k] = (a < b ? a * n + b : b * n + a) * 2 + (a < b ? 0 : 1);
    }
  }
  keys.sort();
  for (let i = 0; i < keys.length; ) {
    const edge = Math.floor(keys[i] / 2);
    let faces = 0;
    let balance = 0;
    for (; i < keys.length && Math.floor(keys[i] / 2) === edge; i++) {
      faces++;
      balance += keys[i] % 2 ? -1 : 1;
    }
    visit(Math.floor(edge / n), edge % n, faces, balance === 0);
  }
}

function facts(mesh: MeshData): Facts {
  const { positions, indices } = mesh;
  let [openEdges, nonManifoldEdges, flippedEdges] = [0, 0, 0];
  eachEdge(mesh, (_a, _b, faces, agree) => {
    if (faces === 1) openEdges++;
    else if (faces > 2) nonManifoldEdges++;
    else if (!agree) flippedEdges++;
  });
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const v of indices) {
    for (let k = 0; k < 3; k++) {
      const p = positions[v * 3 + k];
      if (p < min[k]) min[k] = p;
      if (p > max[k]) max[k] = p;
    }
  }
  const m = site(mesh).measure(positions);
  return { openEdges, nonManifoldEdges, flippedEdges, volume: m.signedVolume, area: m.surfaceArea, min, max };
}

/** Turns faces around until neighbours agree; `flipped` counts them. */
function orient(mesh: MeshData): MeshData & { flipped: number } {
  const indices = mesh.indices.slice();
  let flipped = 0;
  try {
    const turn: Uint32Array = site(mesh).orient(indices);
    for (const t of turn) [indices[t * 3 + 1], indices[t * 3 + 2]] = [indices[t * 3 + 2], indices[t * 3 + 1]];
    flipped = turn.length;
  } catch {
    // No consistent side exists (a non-manifold edge, a Möbius strip): the mesh stays as it was.
  }
  return { positions: mesh.positions.slice(), indices, flipped };
}

/** Ids as 0, 1, 2 … in order of first use; faces without one share the last id. */
function dense(raw: Uint32Array) {
  const seen = new Map<number, number>();
  const ids = new Uint32Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    let id = seen.get(raw[i]);
    if (id === undefined) seen.set(raw[i], (id = seen.size));
    ids[i] = id;
  }
  return { ids, count: seen.size };
}

function primitive(shape: Shape, size: number, detail: number): MeshData {
  const r = size / 2;
  const build = (): any => {
    switch (shape) {
      case 'cube':
        return wasm.generateExtrusion(new Float32Array([-r, -r, r, -r, r, r, -r, r]), size, true);
      case 'sphere':
        return wasm.generateUvSphere(r, detail * 2, detail);
      case 'cylinder':
        return wasm.generateCylinder(r, size, detail * 2, 1, true);
      case 'cone':
        return wasm.generateCone(r, 0, size, detail * 2, 1, true);
      case 'torus':
        return wasm.generateTorus(r * 0.7, r * 0.3, detail * 2, detail);
      case 'capsule':
        return wasm.generateCapsule(r * 0.5, size * 0.5, detail * 2, Math.max(2, detail / 2));
      case 'plane':
        return wasm.generatePlane(size, size, 1, 1);
    }
  };
  // The generators stand along +Y; the tools show Z as up. Welded, so seams are connected.
  const mesh = pick(wasm.cleanupSoup(soup(pick(build()))));
  const p = mesh.positions;
  let [low, high] = [Infinity, -Infinity];
  for (let i = 0; i < p.length; i += 3) {
    const [y, z] = [p[i + 1], p[i + 2]];
    p[i + 1] = -z;
    p[i + 2] = y;
    low = Math.min(low, y);
    high = Math.max(high, y);
  }
  // Centred on its own origin.
  const shift = (low + high) / 2;
  if (shift) for (let i = 2; i < p.length; i += 3) p[i] -= shift;
  return mesh;
}

type Handlers = { [K in CallName]: (args: Calls[K][0]) => Calls[K][1] };
const handlers: Handlers = {
  open: ({ bytes }) => {
    const file = wasm.importMesh(bytes);
    // Positions that coincide become one vertex: an STL has no connections of its own.
    return { ...pick(wasm.cleanupSoup(soup(file))), format: file.format };
  },
  weld: ({ mesh }) => pick(wasm.cleanupSoup(soup(mesh))),
  facts: ({ mesh }) => facts(mesh),
  problems: ({ mesh }) => {
    const edges: number[] = [];
    eachEdge(mesh, (a, b, faces, agree) => {
      if (faces !== 2 || !agree) edges.push(a, b);
    });
    return { edges: new Uint32Array(edges) };
  },
  repair: ({ mesh }) => {
    const welded = wasm.cleanupSoup(soup(mesh));
    const fixed = wasm.repairMesh(welded.positions, welded.indices);
    const { positions, indices, flipped } = orient(pick(fixed));
    return { positions, indices, flipped, holesFilled: fixed.holesFilled, duplicatesRemoved: fixed.duplicatesRemoved };
  },
  orient: ({ mesh }) => orient(mesh),
  simplify: ({ mesh, ratio, fitted }) => pick(fitted ? site(mesh).simplifySurface(ratio) : site(mesh).simplify(ratio)),
  remesh: ({ mesh, edge, iterations }) => pick(site(mesh).remesh(edge, iterations)),
  subdivide: ({ mesh, levels, smooth }) => pick(wasm.subdivide(mesh.positions, mesh.indices, levels, smooth)),
  smooth: ({ mesh, iterations }) => {
    const s = site(mesh);
    if (!prepared!.smoothing) s.setSmoothing(mesh.positions);
    prepared!.smoothing = true;
    return { positions: s.smooth(iterations), indices: mesh.indices.slice() };
  },
  offset: ({ mesh, distance }) => {
    const out = site(mesh).offset(distance);
    return { ...pick(out), embedded: out.embedded };
  },
  hollow: ({ mesh, thickness }) => {
    const inner = site(mesh).offset(-thickness);
    const n = mesh.positions.length / 3;
    const positions = new Float32Array(mesh.positions.length + inner.positions.length);
    positions.set(mesh.positions);
    positions.set(inner.positions, mesh.positions.length);
    const indices = new Uint32Array(mesh.indices.length + inner.indices.length);
    indices.set(mesh.indices);
    // The inner wall faces into the cavity.
    for (let i = 0; i < inner.indices.length; i += 3) {
      indices[mesh.indices.length + i] = inner.indices[i] + n;
      indices[mesh.indices.length + i + 1] = inner.indices[i + 2] + n;
      indices[mesh.indices.length + i + 2] = inner.indices[i + 1] + n;
    }
    return { positions, indices, embedded: inner.embedded };
  },
  split: ({ mesh, point: [px, py, pz], normal: [nx, ny, nz], cap }) => {
    const out = site(mesh).splitByPlane(px, py, pz, nx, ny, nz, cap);
    return { negative: pick(out.negative), positive: pick(out.positive) };
  },
  components: ({ mesh }) => dense(site(mesh).components(mesh.indices)),
  segment: ({ mesh, angle }) => dense(site(mesh).segment(angle)),
  boolean: ({ mesh, tool, operation }) => {
    const engine = new wasm.SiteBoolean(mesh.positions, mesh.indices, 1, 8, 4);
    try {
      engine.setToolMesh(tool.positions, tool.indices);
      const out = engine.compute(operation, 0, 0, 0);
      return { ...pick(out), tool: out.tool };
    } finally {
      engine.free();
    }
  },
  hull: ({ mesh }) => pick(wasm.siteHull(mesh.positions)),
  minkowski: ({ mesh, tool }) => pick(wasm.minkowskiSum(mesh.positions, tool.positions)),
  align: ({ mesh, target, iterations }) => {
    // Both share one frame, so the fit starts from where the model stands.
    const source = new wasm.SiteMesh(mesh.positions, mesh.indices);
    try {
      const points = source.sample(2000, 1);
      const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const fit: Float32Array = site(target).icp(points, identity, iterations);
      return { pose: fit.slice(0, 16), iterations: fit[16] };
    } finally {
      source.free();
    }
  },
  curvature: ({ mesh }) => ({ values: site(mesh).curvature(mesh.positions) }),
  creases: ({ mesh, angle }) => ({ edges: site(mesh).creaseEdges(angle) }),
  compare: ({ mesh, target }) => {
    const hits: Float32Array = site(target).closest(mesh.positions);
    const values = new Float32Array(hits.length / 4);
    for (let i = 0; i < values.length; i++) values[i] = hits[i * 4 + 3];
    return { values };
  },
  slice: ({ mesh, point: [px, py, pz], normal: [nx, ny, nz] }) => {
    const slicer = new wasm.MeshSlicer(mesh.positions, mesh.indices);
    try {
      return { segments: slicer.slice(px, py, pz, nx, ny, nz) };
    } finally {
      slicer.free();
    }
  },
  primitive: ({ shape, size, detail }) => primitive(shape, size, detail),
  export: ({ mesh, format }) => ({ bytes: wasm.exportMesh(mesh.positions, mesh.indices, format) }),
};

const buffersOf = (value: unknown): ArrayBuffer[] =>
  ArrayBuffer.isView(value) ? [value.buffer as ArrayBuffer] : value && typeof value === 'object' ? Object.values(value).flatMap(buffersOf) : [];

self.onmessage = async ({ data }: MessageEvent<WorkerRequest>) => {
  if (data.kind === 'mesh') return void meshes.set(data.key, data.mesh);
  if (data.kind === 'drop') {
    for (const key of data.keys) {
      if (prepared && meshes.get(key) === prepared.mesh) {
        prepared.site.free();
        prepared = undefined;
      }
      meshes.delete(key);
    }
    return;
  }
  const { id, pkg, name, args } = data;
  try {
    ready ??= load(pkg);
    await ready;
    // `{ mesh: key }` stands for a mesh sent before.
    for (const field of ['mesh', 'tool', 'target']) {
      if (typeof args[field] === 'number') args[field] = meshes.get(args[field] as number);
    }
    const start = performance.now();
    const value = (handlers[name] as (a: unknown) => unknown)(args);
    const ms = performance.now() - start;
    self.postMessage({ id, ms, value } satisfies WorkerReply, [...new Set(buffersOf(value))]);
  } catch (error) {
    // Wasm that ran out of memory cannot be used again.
    if (error instanceof WebAssembly.RuntimeError) {
      ready = undefined;
      prepared = undefined;
    }
    self.postMessage({ id, error: error instanceof Error ? error.message : String(error) } satisfies WorkerReply);
  }
};
