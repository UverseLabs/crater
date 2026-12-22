/// <reference lib="webworker" />
// Crater's WebAssembly build, off the main thread. The page sends one request
// per frame per live plate; each reply carries the time Crater took, measured
// here around the call alone (no message passing).
import { download, gpuSimplify, gpuSphere, ResidentView } from './simplify-gpu';
import { gpuSubdivision } from './subdivision-gpu';
import { showSamples } from './sampling-gpu';
import { showDeformation } from './deformation-gpu';
import { showHull, showSmoothing, showSum } from './direct-geometry';
import { gpuMinkowskiSum, gpuOffset, type OffsetPlan } from './offset-minkowski-gpu';
import { PathView, requireGpuDistances } from './path-view';
import { NeighbourView, downloadNeighbours } from './neighbour-view';
import { CloudView } from './cloud-view';
import { SurfacePoints } from './surface-points';
import { ProjectionView } from './projection-view';
import { AlignmentView } from './alignment-view';
import { PointNormalView } from './point-gpu';
import { NeedleView } from './field-gpu';
import { CurvatureView } from './curvature-gpu';
import { gpuPrimitive } from './primitive-gpu';
import { gpuRemesh } from './remesh-gpu';
import { planar } from './planar-regions';
import { gpuDomainShell } from './domains-gpu';
import { gpuReconstruct } from './reconstruction-gpu';
import { DistancePlane } from './distance-plane';
import { ComponentView } from './component-gpu';
import { PlyView } from './ply-roundtrip';
import { CutView } from './cut-gpu';
import { OffsetView } from './offset-view';
import { CollisionView } from './collision-view';
import { gpuTopology } from './topology-gpu';
import { TopologyView } from './topology-view';
import { MeasureView } from './measure-gpu';
import { downloadSurface } from './boolean-readback';
import { GPU_CUT_DECLINED, GPU_NO_DEFORMATION } from './protocol';
import type { GpuCall, InitResult, Lane, Request, Response, Vec3 } from './protocol';

/* eslint-disable @typescript-eslint/no-explicit-any */
type Wasm = any;

let wasm: Wasm;
let gpu: any = null;
let hullBuilder: any;
let previewBounds: any;
let gyroidExtractor: any;
let plyExporter: any;
let adapter: string | null = null;
let gpuIssue: InitResult['gpuIssue'];

interface MeshEntry {
  positions: Float32Array;
  indices: Uint32Array;
  cpuQuery?: any;
  cpuSlicer?: any;
  gpuQuery?: any;
  gpuFit?: any;
  gpuSlicer?: any;
  gpuAsset?: any;
  gpuAngles?: any;
  gpuRefit?: any;
  gpuRefitQuery?: any;
  cloud?: Float32Array;
  gpuCloud?: any;
  // The measurement preview changes gpuAsset's positions on each frame.
  gpuNormals?: any;
  gpuSmoothing?: Map<number, any>;
  gpuSampler?: any;
  gpuCurvature?: any;
  smoothingIndices?: GPUBuffer;
  gpuOffset?: OffsetPlan;
  gpuSplitter?: any;
  gpuNeighbours?: any;
  gpuSegmentation?: any;
  gpuGeodesic?: any;
  gpuDeformation?: any;
  smallHarmonic?: any;
  activeFree?: (handles: Uint32Array) => number;
  site?: any;
}
const meshes = new Map<string, MeshEntry>();

let sphereGenerator: any;
let subdivisionEngine: any;
const residentViews = new Map<number, ResidentView>();
// One camera and resize protocol serves both solid meshes and custom overlays.
const overlays = new Map<number, Pick<ResidentView, 'draw' | 'close'>>();
const colliders = new Map<string, any>();
let gpuCollider: { key: string; prepared: any } | undefined;

function residentView(id: number, canvas?: OffscreenCanvas) {
  if (canvas) residentViews.set(id, new ResidentView(canvas));
  const view = residentViews.get(id);
  if (!view) throw new Error('GPU preview is closed');
  return view;
}

/** Typed arrays in a result, so they move to the page without a copy. */
function transfers(value: unknown): Transferable[] {
  if (ArrayBuffer.isView(value)) return [value.buffer as ArrayBuffer];
  if (value && typeof value === 'object') {
    return Object.values(value).flatMap((v) => (ArrayBuffer.isView(v) ? [v.buffer as ArrayBuffer] : []));
  }
  return [];
}

/** CPU Booleans by key: the part and a sphere tool, prepared once. */
const cpuBooleans = new Map<string, any>();

/**
 * The CPU robust surface Boolean, with no WebGPU: `SiteBoolean.compute` of the
 * registered part and a tool sphere at `tool`. Returns the mesh and, per
 * triangle, whether it comes from the tool. Reused by every page that draws a
 * Boolean on the CPU lane (home tile, docs, hero).
 */
function booleanCpu(key: string, operation: string, tool: Vec3) {
  const engine = cpuBooleans.get(key);
  if (!engine) throw new Error('the CPU Boolean is not open');
  const t0 = performance.now();
  const out = engine.compute(operation, tool[0], tool[1], tool[2]);
  const ms = performance.now() - t0;
  return { ms, value: out, transfer: transfers(out) };
}

let demo: any = null;
let demoName = '';
let lastFrame: Extract<Request, { op: 'boolean' }> | undefined;

// Only the canvas ground follows the page. Keep the same plaster lighting
// (1 + albedo) for the part and cutter when switching themes.
function setBooleanBackground(background: Vec3) {
  demo?.setPreviewStyle(new Float32Array(background), new Float32Array([1.8, 1.8, 1.77]), new Float32Array([1.62, 1.62, 1.6]));
}

function mesh(name: string): MeshEntry {
  const m = meshes.get(name);
  if (!m) throw new Error(`mesh ${name} is not registered`);
  return m;
}

// With no explicit free list, only components containing a handle are solved.
// Cache the vertex connectivity once. The handle set can change on every frame.
function activeFreeCounter({ positions, indices }: MeshEntry) {
  const roots = Uint32Array.from({ length: positions.length / 3 }, (_, i) => i);
  function root(v: number) {
    while (roots[v] !== v) {
      roots[v] = roots[roots[v]];
      v = roots[v];
    }
    return v;
  }
  for (let i = 0; i < indices.length; i += 3) {
    const a = root(indices[i]);
    roots[root(indices[i + 1])] = a;
    roots[root(indices[i + 2])] = a;
  }
  const sizes = new Uint32Array(roots.length);
  for (let i = 0; i < roots.length; i++) {
    roots[i] = root(i);
    sizes[roots[i]]++;
  }
  if (sizes[roots[0]] === roots.length) return (ids: Uint32Array) => roots.length - ids.length;
  return (ids: Uint32Array) => {
    const touched = new Set<number>();
    for (const id of ids) touched.add(roots[id]);
    let free = -ids.length;
    for (const r of touched) free += sizes[r];
    return free;
  };
}

// GPU and GPU → CPU use the same threshold and harmonic solver for each pose.
async function prepareHarmonic(m: MeshEntry, handles: Uint32Array) {
  const threshold = 2048;
  if (m.positions.length / 3 - handles.length >= threshold) {
    m.activeFree ??= activeFreeCounter(m);
    if (m.activeFree(handles) >= threshold) {
      m.gpuDeformation ??= gpu.prepareDeformation(m.positions, m.indices);
      return true;
    }
  }
  if (!m.smallHarmonic) {
    if (typeof gpu.preparePreviewSmallHarmonic !== 'function' || typeof wasm.MeshResource !== 'function') {
      throw new Error('Small harmonic deformation is unavailable on this GPU');
    }
    const empty = new Float32Array(0);
    const source = new wasm.MeshResource(m.positions, m.indices, empty, empty, empty, empty, new Uint32Array(0));
    try {
      m.smallHarmonic = await gpu.preparePreviewSmallHarmonic(source);
    } finally {
      source.free();
    }
  }
  return false;
}

function needGpu(lane: Lane) {
  if (lane !== 'cpu' && !gpu) throw new Error('needs WebGPU');
}

// A prepared slicer or splitter retains its own reference to the immutable asset.
function prepareCut(m: MeshEntry, split: boolean) {
  const asset = gpu.prepareAsset(m.positions, m.indices);
  try {
    return split ? asset.prepareSplitMeshes() : asset.prepareSlicer();
  } finally {
    asset.free();
  }
}

// Match slicing::segment_endpoints in the worker. Keep segment order and
// round the delivered binary64 positions to binary32 only for the preview.
function endpoints(xyz: Float64Array, edges: Uint32Array, stride: 2 | 3) {
  if (xyz.length % 3 || edges.length % stride) throw new Error('Invalid contour length');
  const out = new Float32Array((edges.length / stride) * 6);
  let offset = 0;
  for (let edge = 0; edge < edges.length; edge += stride) {
    for (let end = 0; end < 2; end++) {
      const v = edges[edge + end] * 3;
      if (v + 2 >= xyz.length) throw new Error('Invalid contour endpoint');
      out[offset++] = xyz[v];
      out[offset++] = xyz[v + 1];
      out[offset++] = xyz[v + 2];
    }
  }
  return out;
}

// Download the entire GpuClosedPlaneContour, including its ordered trails.
// The first eight words are the header, then N eight-word points with high
// word first for each f64, followed by N (point, point, source face) records.
async function closedSlice(slicer: any, point: Vec3, normal: Vec3) {
  const cut = await slicer.trySliceClosedResident(...point, ...normal);
  if (!cut) throw new Error(GPU_CUT_DECLINED);
  let readback: GPUBuffer | undefined;
  try {
    const device: GPUDevice = cut.device;
    const buffer: GPUBuffer = cut.buffer;
    const n: number = cut.pointCount;
    const size = (8 + 16 * n) * 4;
    if (buffer.size !== size) throw new Error('Invalid contour buffer size');
    readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(readback.getMappedRange());
    if (words[0] !== 0 || words[1] !== n || words[2] !== n || words[3] !== cut.polylineCount) {
      throw new Error('Invalid contour header');
    }
    const xyz = new Float64Array(3 * n);
    const bits = new DataView(new ArrayBuffer(8));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < 3; j++) {
        const index = 8 + 8 * i + 2 * j;
        bits.setUint32(0, words[index]);
        bits.setUint32(4, words[index + 1]);
        xyz[3 * i + j] = bits.getFloat64(0);
      }
    }
    return endpoints(xyz, words.subarray(8 + 8 * n, 8 + 11 * n), 3);
  } finally {
    readback?.destroy();
    cut.free();
  }
}

async function splitMeshes(splitter: any, args: any[]) {
  if (args[6]) throw new Error('Capped splits need the CPU.');
  const cut = await splitter.trySplitResident(...args);
  if (!cut) throw new Error(GPU_CUT_DECLINED);
  try {
    const { negative, positive, contour, capped } = await cut.download();
    const side = (s: { positions: Float32Array; indices: Uint32Array } | null) =>
      s && { positions: s.positions, indices: s.indices };
    return {
      negative: side(negative),
      positive: side(positive),
      contour: endpoints(contour.positions, contour.segments, 2),
      capped,
    };
  } finally {
    cut.free();
  }
}

/**
 * The GPU → CPU mode of a preview: the library's GPU call with its result
 * downloaded, in the layout of the `SiteMesh` method of the CPU mode. What is
 * prepared once per mesh (the uploaded mesh, its tree, the solver) stays
 * outside the clock, as the CPU mode's preparation does.
 */
async function gpuCall(m: MeshEntry, call: GpuCall, args: any[]): Promise<{ ms: number; value: unknown; transfer?: Transferable[] }> {
  let run: () => Promise<unknown>;
  switch (call) {
    case 'hull':
      hullBuilder ??= gpu.prepareCompleteHull();
      run = async () => {
        const hull = await hullBuilder.hull3d(args[0]);
        try {
          if (!hull.isResident) throw new Error('GPU preview unavailable: This hull needs the CPU. Try another shape.');
          const { dimension, positions, triangles } = await hull.materialize();
          if (dimension !== 'volume' && dimension !== 'planar') throw new Error('The hull is degenerate.');
          return { positions, indices: triangles };
        } finally {
          hull.free();
        }
      };
      break;
    case 'simplifySurface': {
      m.gpuFit ??= gpu.prepareSurfaceSimplifier(m.positions, m.indices);
      const start = performance.now();
      return download(await m.gpuFit.run(args[0]), start);
    }
    case 'closest':
    case 'signedDistances':
      m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
      run = call === 'closest' ? async () => {
        const hits: Float32Array = await m.gpuQuery.closestPoints(args[0]);
        // The GPU API packs squared distances. SiteMesh returns distances.
        for (let i = 3; i < hits.length; i += 4) hits[i] = Math.sqrt(hits[i]);
        return hits;
      } : () => m.gpuQuery.signedDistances(args[0], true);
      break;
    case 'knn':
      m.gpuCloud ??= gpu.preparePointCloud(m.cloud);
      run = async () => (await m.gpuCloud.knn(...args))[0];
      break;
    case 'exactDuplicates':
    case 'voxelCentroids':
    case 'pointNormals':
      run = () => gpu[call](...args);
      break;
    // Strays move on every frame. Include each cloud's preparation and readback.
    case 'radiusOutliers':
      run = async () => {
        const [points, radius, minimum] = args;
        const cloud = gpu.preparePointCloud(points);
        try {
          const counts: Uint32Array = await cloud.radiusCounts(radius);
          if (counts.length * 3 !== points.length) throw new Error('Invalid radius count length');
          // The GPU counts other samples. Compact their source IDs in place.
          let flagged = 0;
          for (let i = 0; i < counts.length; i++) {
            if (counts[i] < minimum) counts[flagged++] = i;
          }
          return counts.subarray(0, flagged);
        } finally {
          cloud.free();
        }
      };
      break;
    case 'statisticalOutliers':
      run = async () => {
        const [points, neighbours, deviations] = args;
        const classifier = gpu.prepareStatisticalOutliers(points, neighbours);
        try {
          const result = await classifier.classifyResident(deviations);
          try {
            if (result.usedHostFallback !== false) {
              throw new Error('GPU preview unavailable: This sample needs the CPU. Try another threshold.');
            }
            const { outlierIndices } = await result.download();
            return outlierIndices;
          } finally {
            result.free();
          }
        } finally {
          classifier.free();
        }
      };
      break;
    case 'angleDefects':
      m.gpuAngles ??= gpu.prepareAsset(m.positions, m.indices);
      run = () => {
        m.gpuAngles.updatePositions(args[0]);
        return m.gpuAngles.angleDefects();
      };
      break;
    case 'components':
      // The cut changes the topology. Include the new asset in each timing.
      run = async () => {
        const cut = gpu.prepareAsset(m.positions, args[0]);
        try {
          return (await cut.components(false)).labels;
        } finally {
          cut.free();
        }
      };
      break;
    case 'refitRays': {
      m.gpuRefit ??= gpu.prepareRefittableMesh(m.positions, m.indices);
      m.gpuRefitQuery ??= m.gpuRefit.query();
      // Add the seventh component expected by the GPU ray batch.
      const rays = new Float32Array(args[1].length / 6 * 7);
      for (let i = 0, j = 0; i < rays.length; i += 7, j += 6) {
        rays.set(args[1].subarray(j, j + 6), i);
        rays[i + 6] = 3.4028234663852886e38;
      }
      run = () => {
        m.gpuRefit.updatePositions(args[0]);
        return m.gpuRefitQuery.raycastFirst(rays);
      };
      break;
    }
    case 'sample':
      m.gpuSampler ??= gpu.prepareSurfaceSampler(m.positions, m.indices);
      run = () => m.gpuSampler.sample(...args);
      break;
    case 'curvature':
      m.gpuCurvature ??= gpu.preparePreviewCurvature(m.positions, m.indices);
      run = () => m.gpuCurvature.signedMean(args[0]);
      break;
    case 'smooth': {
      // Each plate has its own immutable noisy source. Include a changed
      // source's preparation and the completed xyz download in the clock.
      const [id, passes, noisy] = args;
      run = async () => (await smoothingPlan(m, id, passes, noisy)).run(passes);
      break;
    }
    case 'faceNormals':
    case 'vertexNormals':
      m.gpuNormals ??= gpu.prepareAsset(m.positions, m.indices);
      run = () => m.gpuNormals[call](...args);
      break;
    case 'icpPlane':
    case 'similarityIcp': {
      // Only the fixed target is prepared ahead of the timer. Every call
      // submits the current scan and downloads the pose and report.
      m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
      run = async () => {
        const [scan, initial, requested] = args;
        const cap = Math.max(1, requested);
        const fit: Float32Array = await m.gpuQuery[call](scan, initial, cap);
        const similarity = call === 'similarityIcp';
        if (!(fit instanceof Float32Array) || fit.length !== (similarity ? 18 : 17) || !fit.every(Number.isFinite)
          || !Number.isInteger(fit[16]) || fit[16] < 0 || fit[16] > cap || (similarity && fit[17] <= 0)) {
          throw new Error('Invalid GPU registration result');
        }
        return fit;
      };
      break;
    }
    case 'orientedBounds': {
      previewBounds ??= gpu.preparePreviewBounds();
      run = async () => {
        const box = await previewBounds.orientedBounds(args[0], args[1]);
        if (!box) throw new Error('GPU preview unavailable: These points do not span a solid.');
        const finite = (v: unknown, n: number) => v instanceof Float64Array && v.length === n && v.every(Number.isFinite);
        if (!finite(box.center, 3) || !finite(box.axes, 9) || !finite(box.halfExtents, 3)
          || !Number.isFinite(box.volume) || box.volume <= 0 || box.halfExtents.some((h: number) => h <= 0)) {
          throw new Error('Invalid GPU bounds result');
        }
        return box;
      };
      break;
    }
    case 'icp': {
      // The target is reusable. Upload the changing scan and read the final
      // pose and report on every timed call, using SiteMesh.icp's defaults.
      m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
      run = async () => {
        const [scan, initial, requested] = args;
        const cap = Math.max(1, requested);
        const fit = m.gpuQuery.prepareRigidIcp(scan, initial, cap, 4096, 0.9, 0.05, Infinity);
        try {
          const { transform, iterations } = await fit.run();
          if (!(transform instanceof Float32Array) || transform.length !== 16 || !transform.every(Number.isFinite)
            || !Number.isInteger(iterations) || iterations < 0 || iterations > cap) {
            throw new Error('Invalid GPU registration result');
          }
          // Same column-major matrix and iteration count as SiteMesh.icp.
          const result = new Float32Array(17);
          result.set(transform);
          result[16] = iterations;
          return result;
        } finally {
          fit.free();
        }
      };
      break;
    }
    case 'fidelity': {
      // Source positions, source indices, subdivisions: sampled and uploaded per call.
      m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
      run = async () => {
        const prepared = m.gpuQuery.prepareFidelity(args[0], args[1], args[2]);
        try {
          return await prepared.run();
        } finally {
          prepared.free();
        }
      };
      break;
    }
    case 'offset': {
      const plan = m.gpuOffset ?? await gpu.prepareContactSurfaceOffset(m.positions, m.indices);
      if (!plan) throw new Error('GPU preview unavailable: This mesh needs a CPU offset.');
      m.gpuOffset = plan;
      run = () => gpuOffset(plan, m, args[0]);
      break;
    }
    case 'split':
      m.gpuSplitter ??= prepareCut(m, true);
      run = () => splitMeshes(m.gpuSplitter, args);
      break;
    case 'segment':
      m.gpuSegmentation ??= gpu.prepareSegmentation(m.positions, m.indices);
      run = () => m.gpuSegmentation.segment(args[0], false);
      break;
    case 'geodesic':
      m.gpuGeodesic ??= gpu.prepareEdgeGeodesic(m.positions, m.indices);
      run = async () => requireGpuDistances(await m.gpuGeodesic.distances(args[0], false));
      break;
    case 'neighbours':
      m.gpuNeighbours ??= gpu.prepareNeighbourhoods(m.positions, m.indices);
      run = () => downloadNeighbours(gpu.gpuDevice, m.gpuNeighbours, m.positions.length / 3, args[0]);
      break;
    case 'deform': {
      const [handles, targets] = args;
      if (await prepareHarmonic(m, handles)) {
        run = async () => {
          const result = await m.gpuDeformation.deform(handles, targets);
          if (result.iterations === 0) throw new Error(GPU_NO_DEFORMATION);
          return result;
        };
        break;
      }
      run = async () => {
        const held = await m.smallHarmonic.tryDeform(handles, targets);
        if (!held) throw new Error(GPU_NO_DEFORMATION);
        // download consumes the resident handle. Only MeshBuffers needs freeing.
        const { mesh, report } = await held.download();
        try {
          if (report.solvedFreeVertices === 0) throw new Error(GPU_NO_DEFORMATION);
          return { positions: mesh.takePositions(), iterations: report.completedIterations, converged: report.converged };
        } finally {
          mesh.free();
        }
      };
      break;
    }
  }
  const t0 = performance.now();
  const value = await run();
  const ms = performance.now() - t0;
  return { ms, value, transfer: transfers(value) };
}

// One noisy input per plate. Both GPU destinations share the same solver.
async function smoothingPlan(m: MeshEntry, id: number, passes: number, noisy?: Float32Array) {
  if (!passes) throw new Error('GPU preview unavailable: Set Passes above zero to run GPU smoothing.');
  const plans = m.gpuSmoothing ??= new Map<number, any>();
  if (noisy) {
    const prepared = await gpu.prepareSmoothing(noisy, m.indices);
    plans.get(id)?.free();
    plans.set(id, prepared);
  }
  const plan = plans.get(id);
  if (!plan) throw new Error('The smoothing preview is closed.');
  return plan;
}

async function handle(req: Request): Promise<{ ms: number; value: unknown; transfer?: Transferable[] }> {
  switch (req.op) {
    case 'init': {
      if (!wasm) {
        wasm = await import(/* @vite-ignore */ `${req.pkg}crater_wasm.js`);
        await wasm.default({ module_or_path: `${req.pkg}crater_wasm_bg.wasm` });
        if (!navigator.gpu) {
          gpuIssue = 'unavailable';
        } else {
          try {
            gpu = await wasm.GpuQueryDevice.create();
            adapter = gpu.adapterName || 'WebGPU';
            // An idle viewer may never issue another request to observe device loss.
            const device: GPUDevice = gpu.gpuDevice;
            void device.lost.then(() => {
              gpuIssue = 'lost';
              adapter = null;
              const reply: Response = { id: 0, ok: false, error: 'GPU device is unavailable: device lost' };
              (self as DedicatedWorkerGlobalScope).postMessage(reply);
            });
          } catch (error) {
            gpu = null;
            gpuIssue = 'startup';
            console.info('Crater could not start WebGPU:', error);
          }
        }
      }
      const value: InitResult = { adapter, gpuIssue };
      return { ms: 0, value };
    }
    case 'mesh': {
      if (!meshes.has(req.name)) meshes.set(req.name, { positions: req.positions, indices: req.indices });
      return { ms: 0, value: null };
    }
    case 'deform-resident': {
      needGpu('resident');
      const { handles, targets } = req;
      const view = residentView(req.id, req.canvas);
      const m = mesh(req.name);
      const large = await prepareHarmonic(m, handles);
      const start = performance.now();
      const field = large
        ? await m.gpuDeformation.deformResident(handles, targets)
        : await m.smallHarmonic.tryDeform(handles, targets);
      return showDeformation(gpu.gpuDevice, view, large, m.positions, m.indices, handles, targets, field, start);
    }
    case 'smooth-resident': {
      needGpu('resident');
      const view = residentView(req.id, req.canvas);
      const m = mesh(req.name);
      const start = performance.now();
      const plan = await smoothingPlan(m, req.sourceId, req.passes, req.noisy);
      return showSmoothing(gpu.gpuDevice, m, plan, req.passes, view, start);
    }
    case 'hull-resident': {
      needGpu('resident');
      const view = residentView(req.id, req.canvas);
      hullBuilder ??= gpu.prepareCompleteHull();
      return showHull(hullBuilder, req.points, view);
    }
    case 'minkowski-resident': {
      needGpu('resident');
      return showSum(gpu, req.left, req.right, residentView(req.id, req.canvas));
    }
    case 'levelset-emit': {
      needGpu('emit');
      gyroidExtractor ??= gpu.gyroidExtractor();
      const t0 = performance.now();
      const value = await gyroidExtractor.extract(req.grid, req.thickness, req.phase);
      return { ms: performance.now() - t0, value, transfer: transfers(value) };
    }
    case 'ply-resident': {
      needGpu('resident');
      if (req.format !== 'ply-binary') throw new Error('GPU preview unavailable: Select binary PLY.');
      if (req.canvas) overlays.set(req.id, new PlyView(gpu.gpuDevice, req.canvas, mesh(req.name)));
      const view = overlays.get(req.id);
      if (!(view instanceof PlyView)) throw new Error('GPU PLY view is closed');
      plyExporter ??= await gpu.plyExporter();
      return view.run(wasm, plyExporter, req);
    }
    case 'ply-emit': {
      needGpu('emit');
      if (req.format !== 'ply-binary') throw new Error('GPU preview unavailable: Select binary PLY.');
      plyExporter ??= await gpu.plyExporter();
      const t0 = performance.now();
      const empty = new Float32Array(0);
      const source = new wasm.MeshResource(req.positions, req.indices, empty, empty, empty, empty, new Uint32Array(0));
      try {
        const file = await plyExporter.tryExportPositionOnly(source);
        if (!file) throw new Error('GPU preview unavailable: This PLY export needs the CPU.');
        try {
          const value: Uint8Array = await file.download();
          if (value.length !== file.byteLength) throw new Error('Incomplete binary PLY file');
          return { ms: performance.now() - t0, value, transfer: transfers(value) };
        } finally {
          file.free();
        }
      } finally {
        source.free();
      }
    }
    case 'levelset-resident': {
      needGpu('resident');
      const view = residentView(req.id, req.canvas);
      gyroidExtractor ??= gpu.gyroidExtractor();
      const start = performance.now();
      const held = await gyroidExtractor.extractResident(req.grid, req.thickness, req.phase);
      const ms = performance.now() - start;
      let mesh: import('./simplify-gpu').PackedMesh;
      try {
        const { positionBuffer, indexBuffer, vertexCount, triangleCount } = held;
        if (!vertexCount || !triangleCount || positionBuffer.size < vertexCount * 12 || indexBuffer.size < triangleCount * 12) {
          throw new Error('Incomplete GPU level set');
        }
        mesh = {
          gpuDevice: gpu.gpuDevice, positionBuffer, indexBuffer, vertexCount, triangleCount,
          wireOpacity: 0, free: () => held.free(),
        };
      } catch (error) {
        held.free();
        throw error;
      }
      return view.show(mesh, ms);
    }
    case 'remesh-emit':
    case 'remesh-resident': {
      needGpu(req.op === 'remesh-emit' ? 'emit' : 'resident');
      const view = req.op === 'remesh-resident' ? residentView(req.id, req.canvas) : undefined;
      const m = mesh(req.name);
      m.site ??= new wasm.SiteMesh(m.positions, m.indices);
      return gpuRemesh(gpu.gpuDevice, m.site, req.target, req.iterations, view);
    }
    case 'planar-emit': {
      needGpu('emit');
      const start = performance.now();
      const value = await planar(gpu.gpuDevice, wasm, req);
      return { ms: performance.now() - start, value, transfer: transfers(value) };
    }
    case 'domain-emit':
    case 'domain-resident': {
      needGpu(req.op === 'domain-emit' ? 'emit' : 'resident');
      const view = req.op === 'domain-resident' ? residentView(req.id, req.canvas) : undefined;
      return gpuDomainShell(gpu.gpuDevice, wasm.siteDomainPlan, req, view);
    }
    case 'reconstruction-emit':
    case 'reconstruction-resident': {
      needGpu(req.op === 'reconstruction-emit' ? 'emit' : 'resident');
      const view = req.op === 'reconstruction-resident' ? residentView(req.id, req.canvas) : undefined;
      return gpuReconstruct(gpu.gpuDevice, wasm.siteReconstructionGrid, req, view);
    }
    case 'topology-resident':
    case 'topology-frame': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new TopologyView(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof TopologyView)) throw new Error('The topology preview is closed.');
      return req.op === 'topology-frame' ? view.move(req.progress) : view.solve(req, mesh);
    }
    case 'topology':
    case 'instances-resident': {
      needGpu(req.op === 'topology' ? 'emit' : 'resident');
      const view = req.op === 'instances-resident' ? residentView(req.id, req.canvas) : undefined;
      const { ms, value } = await gpuTopology(gpu, req, mesh, view);
      return { ms, value, transfer: transfers(value) };
    }
    case 'minkowski-emit': {
      needGpu('emit');
      const t0 = performance.now();
      const value = await gpuMinkowskiSum(gpu, req.left, req.right);
      return { ms: performance.now() - t0, value, transfer: transfers(value) };
    }
    case 'sampling-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new SurfacePoints(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof SurfacePoints)) throw new Error('The sampling preview is closed.');
      return showSamples(gpu, view, mesh(req.name), req.count, req.seed, req.ratio);
    }
    case 'subdivision-emit':
    case 'subdivision-resident': {
      needGpu(req.op === 'subdivision-emit' ? 'emit' : 'resident');
      subdivisionEngine ??= await gpu.subdivisionEngine();
      const view = req.op === 'subdivision-resident' ? residentView(req.id, req.canvas) : undefined;
      return gpuSubdivision(gpu, subdivisionEngine, req, view);
    }
    case 'primitive-emit':
    case 'primitive-resident': {
      needGpu(req.op === 'primitive-emit' ? 'emit' : 'resident');
      const view = req.op === 'primitive-resident' ? residentView(req.id, req.canvas) : undefined;
      return gpuPrimitive(gpu.gpuDevice, wasm.siteConstructionFactors, req.primitive, view);
    }
    case 'sphere-emit':
    case 'sphere-resident': {
      needGpu(req.op === 'sphere-emit' ? 'emit' : 'resident');
      sphereGenerator ??= await gpu.sphereGenerator();
      const view = req.op === 'sphere-resident' ? residentView(req.id, req.canvas) : undefined;
      return gpuSphere(sphereGenerator, req.sphere, view);
    }
    case 'segment-resident':
    case 'geodesic-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new PathView(gpu.gpuDevice, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof PathView)) throw new Error('Missing GPU field view');
      return view.solve(gpu, mesh(req.name), req);
    }
    case 'simplify-emit': {
      needGpu('emit');
      const m = mesh(req.name);
      return gpuSimplify(gpu, m.positions, m.indices, req.target);
    }
    case 'simplify-resident': {
      needGpu('resident');
      const view = residentView(req.id, req.canvas);
      const m = mesh(req.name);
      if ('ratio' in req) {
        m.gpuFit ??= gpu.prepareSurfaceSimplifier(m.positions, m.indices);
        const start = performance.now();
        const result = await m.gpuFit.run(req.ratio);
        return view.show(result, performance.now() - start);
      }
      return view.solve(gpu, m.positions, m.indices, req.target);
    }
    case 'neighbours-resident': {
      needGpu('resident');
      const m = mesh(req.name);
      m.gpuNeighbours ??= gpu.prepareNeighbourhoods(m.positions, m.indices);
      if (req.canvas) overlays.set(req.id, new NeighbourView(gpu.gpuDevice, m.positions, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof NeighbourView)) throw new Error('The neighbourhood preview is closed.');
      return view.show(m.gpuNeighbours, req.radius, req.probes, req.ratio);
    }
    case 'cloud-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new CloudView(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof CloudView)) throw new Error('The point-cloud preview is closed.');
      return view.show(req, mesh(req.name));
    }
    case 'rays-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new SurfacePoints(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof SurfacePoints)) throw new Error('The surface-point preview is closed.');
      return view.showRays(req, mesh(req.name));
    }
    case 'alignment-resident': {
      needGpu('resident');
      const m = mesh(req.name);
      if (req.canvas) overlays.set(req.id, new AlignmentView(gpu.gpuDevice, req.canvas, m));
      const view = overlays.get(req.id);
      if (!(view instanceof AlignmentView)) throw new Error('The alignment preview is closed.');
      if (req.call === 'orientedBounds') {
        previewBounds ??= gpu.preparePreviewBounds();
        return view.run(req, () => previewBounds.orientedBoundsResident(req.positions, req.method));
      }
      m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
      return view.run(req, () => m.gpuQuery.registrationResident(req.call, req.scan, req.initial, req.cap));
    }
    case 'projection-resident': {
      needGpu('resident');
      if (req.canvas) {
        const m = mesh(req.name);
        m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
        overlays.set(req.id, new ProjectionView(gpu.gpuDevice, req.canvas, m.gpuQuery, m));
      }
      const view = overlays.get(req.id);
      if (!(view instanceof ProjectionView)) throw new Error('GPU projection view is closed');
      return view.run(req);
    }
    case 'point-groups-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new CloudView(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof CloudView)) throw new Error('The point-cloud preview is closed.');
      const start = performance.now();
      const result = req.call === 'voxelCentroids'
        ? await gpu.voxelCentroidsResident(req.points, req.size)
        : await gpu.exactDuplicatesResident(req.points);
      const ms = performance.now() - start;
      const value = result.count;
      await view.showPoints(req.call, result, req.ratio);
      return { ms, value };
    }
    case 'point-normals-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new PointNormalView(gpu, req.canvas, mesh(req.name)));
      const view = overlays.get(req.id);
      if (!(view instanceof PointNormalView)) throw new Error('The point-normal preview is closed.');
      return view.run(req);
    }
    case 'field-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new NeedleView(gpu, req.canvas, mesh(req.name)));
      const view = overlays.get(req.id);
      if (!(view instanceof NeedleView)) throw new Error('GPU field view is closed');
      return view.run(req);
    }
    case 'curvature-resident': {
      needGpu('resident');
      const m = mesh(req.name);
      if (req.canvas) overlays.set(req.id, new CurvatureView(gpu.gpuDevice, req.canvas, m));
      const view = overlays.get(req.id);
      if (!(view instanceof CurvatureView)) throw new Error('GPU curvature view is closed');
      m.gpuCurvature ??= gpu.preparePreviewCurvature(m.positions, m.indices);
      const start = performance.now();
      const field = await m.gpuCurvature.signedMeanResident(req.positions);
      return view.run(field, req.positions, performance.now() - start);
    }
    case 'distance-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new DistancePlane(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof DistancePlane)) throw new Error('The distance preview is closed.');
      return view.show(req, mesh(req.name));
    }
    case 'components-resident':
    case 'components-explode': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new ComponentView(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof ComponentView)) throw new Error('Component view is closed');
      return req.op === 'components-explode' ? view.move(req.amount) : view.solve(mesh(req.name).positions, req);
    }
    case 'cut-resident': {
      needGpu('resident');
      const m = mesh(req.name);
      if (req.canvas) overlays.set(req.id, new CutView(gpu.gpuDevice, req.canvas, m));
      const view = overlays.get(req.id);
      if (!(view instanceof CutView)) throw new Error('GPU cut view is closed');
      if (req.kind === 'split') {
        if (req.cap) throw new Error('Capped splits need the CPU.');
        m.gpuSplitter ??= prepareCut(m, true);
        return view.split(m.gpuSplitter, req.point, req.normal, req.gap);
      }
      m.gpuSlicer ??= prepareCut(m, false);
      return view.slice(m.gpuSlicer, req.point, req.normal);
    }
    case 'offset-resident': {
      needGpu('resident');
      const m = mesh(req.name);
      if (req.canvas) overlays.set(req.id, new OffsetView(gpu.gpuDevice, req.canvas, m));
      const view = overlays.get(req.id);
      if (!(view instanceof OffsetView)) throw new Error('GPU offset view is closed');
      const plan = m.gpuOffset ?? await gpu.prepareContactSurfaceOffset(m.positions, m.indices);
      if (!plan) throw new Error('GPU preview unavailable: This mesh needs a CPU offset.');
      m.gpuOffset = plan;
      return view.run(plan, req.distance, req.progress);
    }
    case 'offset-frame': {
      const view = overlays.get(req.id);
      if (!(view instanceof OffsetView)) throw new Error('GPU offset view is closed');
      return view.glide(req.progress);
    }
    case 'measure-resident':
    case 'fidelity-resident': {
      needGpu('resident');
      if (req.canvas) overlays.set(req.id, new MeasureView(gpu, req.canvas));
      const view = overlays.get(req.id);
      if (!(view instanceof MeasureView)) throw new Error('GPU measurement view is closed');
      return view.solve(mesh(req.name), req);
    }
    case 'simplify-draw': {
      (overlays.get(req.id) ?? residentViews.get(req.id))?.draw(req.matrix, req.modelView, req.width, req.height, req.dark);
      return { ms: 0, value: null };
    }
    case 'simplify-close': {
      residentViews.get(req.id)?.close();
      residentViews.delete(req.id);
      overlays.get(req.id)?.close();
      overlays.delete(req.id);
      return { ms: 0, value: null };
    }
    case 'smoothing-close': {
      const plans = mesh(req.name).gpuSmoothing;
      plans?.get(req.id)?.free();
      plans?.delete(req.id);
      return { ms: 0, value: null };
    }
    case 'slice': {
      const m = mesh(req.name);
      needGpu(req.lane);
      const [px, py, pz] = req.point;
      const [nx, ny, nz] = req.normal;
      if (req.lane === 'cpu') {
        m.cpuSlicer ??= new wasm.MeshSlicer(m.positions, m.indices);
        const t0 = performance.now();
        const segments: Float32Array = m.cpuSlicer.slice(px, py, pz, nx, ny, nz);
        return { ms: performance.now() - t0, value: segments, transfer: [segments.buffer] };
      }
      m.gpuSlicer ??= prepareCut(m, false);
      const t0 = performance.now();
      const segments = await closedSlice(m.gpuSlicer, req.point, req.normal);
      return { ms: performance.now() - t0, value: segments, transfer: [segments.buffer] };
    }
    case 'distance-grid': {
      const m = mesh(req.name);
      needGpu(req.lane);
      const dimensions = new Uint32Array(req.dimensions);
      const origin = new Float64Array(req.min);
      if (req.lane === 'cpu') {
        m.site ??= new wasm.SiteMesh(m.positions, m.indices);
        const t0 = performance.now();
        const value: Float32Array = m.site.unsignedDistanceGrid(origin, new Float64Array(req.max), dimensions);
        return { ms: performance.now() - t0, value, transfer: [value.buffer] };
      }
      m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
      const step = Float64Array.from(req.dimensions, (n, axis) => n === 1 ? 0 : (req.max[axis] - req.min[axis]) / (n - 1));
      const t0 = performance.now();
      const value: Float32Array = await m.gpuQuery.distanceMap(origin, step, dimensions, 'unsigned');
      return { ms: performance.now() - t0, value, transfer: [value.buffer] };
    }
    case 'measure': {
      const m = mesh(req.name);
      needGpu(req.lane);
      m.site ??= new wasm.SiteMesh(m.positions, m.indices);
      if (req.lane === 'cpu') {
        const t0 = performance.now();
        const value = m.site.measure(req.positions);
        return { ms: performance.now() - t0, value };
      }
      m.gpuAsset ??= gpu.prepareAsset(m.positions, m.indices);
      // GPU -> CPU: new positions up, the two sums back, inside the clock.
      const t0 = performance.now();
      m.gpuAsset.updatePositions(req.positions);
      const value = await m.gpuAsset.measure();
      const ms = performance.now() - t0;
      // The GPU's CPU definition (strict IEEE f32 emulation), not timed:
      // the preview shows that the two agree bit for bit.
      if (req.reference) value.reference = m.site.measureReference(req.positions);
      return { ms, value };
    }
    case 'rays': {
      const m = mesh(req.name);
      needGpu(req.lane);
      const n = req.rays.length / 7;
      // Hit x, y, z and distance per ray; NaN for a miss.
      const hits = new Float32Array(n * 4).fill(Number.NaN);
      if (req.lane === 'cpu') {
        m.cpuQuery ??= new wasm.MeshQuery(m.positions, m.indices);
        const t0 = performance.now();
        const result = m.cpuQuery.raycastBatch(req.rays, false);
        const offsets: Uint32Array = result.takeOffsets();
        const distances: Float32Array = result.takeDistances();
        result.free();
        const ms = performance.now() - t0;
        for (let i = 0; i < n; i++) {
          if (offsets[i + 1] <= offsets[i]) continue;
          const d = distances[offsets[i]];
          const k = i * 7;
          hits[i * 4] = req.rays[k] + req.rays[k + 3] * d;
          hits[i * 4 + 1] = req.rays[k + 1] + req.rays[k + 4] * d;
          hits[i * 4 + 2] = req.rays[k + 2] + req.rays[k + 5] * d;
          hits[i * 4 + 3] = d;
        }
        return { ms, value: hits, transfer: [hits.buffer] };
      }
      m.gpuQuery ??= gpu.prepareMesh(m.positions, m.indices);
      const t0 = performance.now();
      const packed: Float32Array = await m.gpuQuery.raycastFirst(req.rays);
      const ms = performance.now() - t0;
      hits.set(packed);
      return { ms, value: hits, transfer: [hits.buffer] };
    }
    case 'boolean-open': {
      if (!('gpu' in navigator)) throw new Error('needs WebGPU');
      demo?.free?.();
      lastFrame = undefined;
      demo = await wasm.DemoEngine.create();
      await demo.attachPreviewCanvas(req.canvas, req.width, req.height);
      setBooleanBackground(req.background);
      if (req.cutter) demo.registerFixtureWithCutter(req.name, req.positions, req.indices, 64, req.cutter.positions, req.cutter.indices, 1);
      else demo.registerFixture(req.name, req.positions, req.indices, 64, req.cutterRadius);
      demo.setPreviewToolWire(req.wire ?? new Float32Array(0));
      demoName = req.name;
      return { ms: 0, value: demo.adapterName };
    }
    case 'boolean': {
      if (!demo) throw new Error('the Boolean preview is not open');
      const [ex, ey, ez] = req.eye;
      const [tx, ty, tz] = req.target;
      demo.setPreviewCamera(ex, ey, ez, tx, ty, tz);
      const [x, y, z]: Vec3 = req.tool;
      const t0 = performance.now();
      const out = req.lane === 'cpu'
        ? await demo.computeAndRender(demoName, req.operation, 'cpu', x, y, z)
        : await demo.renderPreview(demoName, req.operation, x, y, z);
      try {
        // Both GPU modes draw exactly the same cut. Only emit downloads it.
        await demo.waitForPreview();
        const host = req.lane === 'emit' ? await downloadSurface(demo.previewBuffers()) : undefined;
        const ms = performance.now() - t0;
        if (host && host.indices.length !== out.outputTriangles * 3) throw new Error('Incomplete Boolean readback');
        lastFrame = req;
        return { ms, value: out.outputTriangles as number };
      } finally {
        out.free?.();
      }
    }
    case 'boolean-cpu-open': {
      const m = mesh(req.name);
      cpuBooleans.get(req.key)?.free?.();
      const engine = new wasm.SiteBoolean(m.positions, m.indices, req.radius, req.segments, req.rings);
      if (req.cutter) engine.setToolMesh(req.cutter.positions, req.cutter.indices);
      cpuBooleans.set(req.key, engine);
      return { ms: 0, value: null };
    }
    case 'boolean-cpu-tool': {
      cpuBooleans.get(req.key)?.setTool(req.radius, req.segments, req.rings);
      return { ms: 0, value: null };
    }
    case 'boolean-cpu':
      return booleanCpu(req.key, req.operation, req.tool);
    case 'site': {
      const m = mesh(req.name);
      m.site ??= new wasm.SiteMesh(m.positions, m.indices);
      const t0 = performance.now();
      const value = m.site[req.call](...req.args);
      if (req.call === 'setCloud') {
        m.gpuCloud?.free();
        m.gpuCloud = undefined;
        m.cloud = req.args[0] as Float32Array;
      }
      if (req.call === 'faceNormals' || req.call === 'vertexNormals') {
        // Small static meshes can finish inside a single browser clock tick.
        let count = 1;
        while (count < 32 && performance.now() - t0 < 1) {
          m.site[req.call](...req.args);
          count++;
        }
        return { ms: (performance.now() - t0) / count, value, transfer: transfers(value) };
      }
      const ms = performance.now() - t0;
      return { ms, value, transfer: transfers(value) };
    }
    case 'site-fn': {
      const t0 = performance.now();
      const value = wasm[req.call](...req.args);
      const ms = performance.now() - t0;
      return { ms, value, transfer: transfers(value) };
    }
    case 'gpu': {
      needGpu('emit');
      return gpuCall(mesh(req.name), req.call, req.args);
    }
    case 'collide-resident':
    case 'collide': {
      const key = `${req.a}|${req.b}`;
      if (req.op === 'collide-resident' || req.lane === 'emit') {
        needGpu(req.op === 'collide-resident' ? 'resident' : 'emit');
        if (req.op === 'collide-resident' && req.canvas) {
          overlays.set(req.id, new CollisionView(gpu.gpuDevice, req.canvas, mesh(req.a), mesh(req.b)));
        }
        if (gpuCollider?.key !== key) {
          const a = mesh(req.a);
          const b = mesh(req.b);
          gpuCollider?.prepared.free();
          gpuCollider = undefined;
          gpuCollider = { key, prepared: gpu.prepareCollision(a.positions, a.indices, b.positions, b.indices) };
        }
        const t0 = performance.now();
        const held = await gpuCollider.prepared.collidingPairsResident(undefined, req.pose, 0);
        let retained = false;
        try {
          // A readable result can still be a CPU fallback for an uncertified contact.
          if (!held.isResident) throw new Error('GPU preview unavailable: This pose needs the CPU. Try another position.');
          if (!held.gpuBuffer || !held.gpuDevice) throw new Error('Missing WebGPU collision buffer');
          if (req.op === 'collide-resident') {
            const view = overlays.get(req.id);
            if (!(view instanceof CollisionView)) throw new Error('Collision view is closed');
            const reply = await view.show(held, req.pose, req.ratio, performance.now() - t0);
            retained = true;
            return reply;
          }
          const value: Uint32Array = await held.download();
          const ms = performance.now() - t0;
          if (!(value instanceof Uint32Array) || value.length !== 2 * held.pairCount) {
            throw new Error('Incomplete WebGPU collision pairs');
          }
          return { ms, value, transfer: [value.buffer] };
        } finally {
          if (!retained) held.free();
        }
      }
      if (!colliders.has(key)) {
        const a = mesh(req.a);
        const b = mesh(req.b);
        colliders.set(key, new wasm.SiteCollider(a.positions, a.indices, b.positions, b.indices));
      }
      const t0 = performance.now();
      const value: Uint32Array = colliders.get(key).pairs(req.pose);
      const ms = performance.now() - t0;
      return { ms, value, transfer: [value.buffer] };
    }
    case 'boolean-background': {
      setBooleanBackground(req.background);
      // A still frame may be on screen indefinitely. Redraw the same pose
      // once, without feeding that sample into the live readout.
      if (lastFrame) await handle(lastFrame);
      return { ms: 0, value: null };
    }
    case 'boolean-resize': {
      demo?.resizePreview(req.width, req.height);
      return { ms: 0, value: null };
    }
  }
}

// One request at a time, in order: wasm objects are not re-entrant.
let queue = Promise.resolve();
self.onmessage = (event: MessageEvent<{ id: number; req: Request }>) => {
  const { id, req } = event.data;
  queue = queue.then(async () => {
    try {
      const { ms, value, transfer } = await handle(req);
      const reply: Response = { id, ok: true, ms, value };
      (self as DedicatedWorkerGlobalScope).postMessage(reply, transfer ?? []);
    } catch (error) {
      const reply: Response = { id, ok: false, error: String((error as Error)?.message ?? error) };
      (self as DedicatedWorkerGlobalScope).postMessage(reply);
    }
  });
};
