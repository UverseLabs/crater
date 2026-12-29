/// <reference types="@webgpu/types" preserve="true" />
/**
 * Crater on the GPU. The functions of `CraterGpu` have the names and the
 * results of the CPU's. `boolean` and `mesh` give results that stay in GPU
 * memory, ready to draw or to use in shaders of your own.
 * All of it runs on the calling thread, because GPU buffers cannot leave it.
 */
import type { Cut, GpuArrays, GpuBooleanEngine, GpuMeshCache, GpuMeshEngine, MeshHandle, Merger } from '../wasm-gpu/crater_js_gpu.js';
import { doubles, fieldSize, oneOf, pointsOf, sheetsOf, type Shapes } from './arguments.ts';
import { asCraterError, checkClosed, checkDefects, checkMesh, floats } from './decode.ts';
import { extras, onCpuOnly } from './settings.ts';
import { GpuMesh, GpuResult, onlyValues, sent, whole, type MeshOnGpu } from './gpu-mesh.ts';
import { multiplied, scalesEvenly, splitScale, transformed } from './matrix.ts';
import { compactShader, placeShader } from './shaders.ts';
import { CraterError } from './types.ts';
import type {
  AlignOptions, Alignment, BooleanOperation, BooleanOptions, BooleanResult, BooleanStep, ChainOptions, CheckOptions, CollisionOptions, CompareOptions, ConnectOptions, Contour, Curvature,
  CurvatureOptions, DeformOptions, DeformResult, DownsampleOptions, ExtractOptions, Field, FieldBooleanOptions, FieldOptions, GeodesicOptions, HullOptions, LimitOptions,
  LoadOptions, MergeOptions, MergeResult, MeshComparison, MeshData, MeshReport, NearestPoints, NeighborLists, NeighborOptions, NormalOptions, Numbers,
  OffsetOptions, OffsetResult, Operand, OrientOptions, OrientedBox, OrientedBoxOptions, OutlierOptions, PathOptions, Plane, PointNeighbors, RayHits, ReducedPoints, RepairOptions,
  RepairResult, SampleOptions, SegmentOptions, SheetOptions, SimplifyOptions, SliceOptions, SmoothOptions, SplitOptions, SplitResult, SubdivideOptions, SurfacePath,
  SurfaceSamples, ThickenOptions, TriangleLabels, UniquePointOptions, WeldOptions,
} from './types.ts';

export * from './types.ts';
export { GpuInside, GpuMesh, GpuMeshResident, GpuNearestPoints, GpuRayHits, GpuResult } from './gpu-mesh.ts';
export type { MeshOnGpu, ValuesOnGpu } from './gpu-mesh.ts';

/** A range of the index buffer. */
export interface GpuGroup {
  start: number;
  count: number;
  /** 0 for a surface of the first mesh, 1 for the second, and so on. */
  operand: number;
  /** The number from the mesh's `materials`, or 0. */
  material: number;
}

/** Tightly packed 32-bit floats: 3 per position and normal, 2 per UV, 4 per tangent and colour. */
export interface GpuMeshBuffers {
  positions: GPUBuffer;
  normals: GPUBuffer;
  uvs?: GPUBuffer;
  tangents?: GPUBuffer;
  colors?: GPUBuffer;
  /** 32-bit indices. */
  indices: GPUBuffer;
}

const CHANNELS = { positions: 3, normals: 3, uvs: 2, tangents: 4, colors: 4 } as const;
type Channel = keyof typeof CHANNELS;
type Source = MeshData & { normals: Float32Array };

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
/** Triangles or vertices per dispatch row; the shaders use the same number. */
const ROW = 65535 * 256;

let module: Promise<typeof import('../wasm-gpu/crater_js_gpu.js')> | undefined;

/**
 * Starts WebGPU. Rejects with the code `no-gpu` where the browser or the
 * computer does not have it; the functions of `@uverse.dev/crater` work there.
 */
export async function loadGpu({ wasm }: LoadOptions = {}): Promise<CraterGpu> {
  if (!(await globalThis.navigator?.gpu?.requestAdapter())) throw new CraterError('WebGPU is not available here', 'no-gpu');
  const loading = (module ??= import('../wasm-gpu/crater_js_gpu.js').then(async (glue) => {
    await glue.default({ module_or_path: wasm });
    return glue;
  }));
  // A failed download can be tried again.
  loading.catch(() => module === loading && (module = undefined));
  const glue = await loading;
  try {
    const engine = await glue.GpuBooleanEngine.create();
    const device = engine.device() as GPUDevice;
    return await guarded(device, () => new CraterGpu(engine, glue));
  } catch (error) {
    throw new CraterError(`WebGPU did not start: ${error instanceof Error ? error.message : error}`, 'no-gpu');
  }
}

/** When the engine stops inside one of the browser's callbacks, nobody would answer the call that waits for it. */
function crashes(): { happened: Promise<never>; stop: () => void } {
  let stop = () => {};
  const happened = new Promise<never>((_, reject) => {
    const listen = (event: Event) => {
      const error: unknown = (event as ErrorEvent).error ?? (event as PromiseRejectionEvent).reason;
      if (error instanceof WebAssembly.RuntimeError) reject(error);
    };
    const events = ['error', 'unhandledrejection'];
    for (const name of events) globalThis.addEventListener?.(name, listen);
    stop = () => events.forEach((name) => globalThis.removeEventListener?.(name, listen));
  });
  return { happened, stop };
}

const FILTERS = ['validation', 'out-of-memory', 'internal'] as const;

/** WebGPU does not throw when it fails, and goes on with nothing. This turns that into an error, so that no wrong result gets out. */
async function guarded<T>(device: GPUDevice, work: () => Promise<T> | T): Promise<T> {
  for (const filter of FILTERS) device.pushErrorScope(filter);
  const crash = crashes();
  const settled = await Promise.race([Promise.resolve().then(work), crash.happened]).then((value) => ({ value }), (error: unknown) => ({ error }));
  crash.stop();
  const faults = await Promise.all(FILTERS.map(() => device.popErrorScope())).catch((error: Error) => [error]);
  const fault = faults.find(Boolean);
  if (fault) throw new CraterError(`The GPU failed: ${fault.message}`, 'gpu-failed');
  if ('error' in settled) throw settled.error;
  return settled.value;
}

/** The result in ordinary memory; the GPU's copy goes. */
async function copied<T>(found: { read(): Promise<T>; dispose(): void }): Promise<T> {
  const result = await found.read();
  found.dispose();
  return result;
}

/** Which meshes of a field Boolean may be open. */
function openings(a: MeshHandle, b: MeshHandle, sheets: BooleanOptions['sheets'], allowOpen?: boolean): Uint8Array {
  const open = sheetsOf(sheets, true);
  if (!allowOpen && !open[0]) checkClosed(a, 'The first mesh', 'allowOpen');
  if (!allowOpen && !open[1]) checkClosed(b, 'The second mesh', 'allowOpen');
  return open;
}

type Glue = { MeshHandle: typeof MeshHandle; GpuMeshCache: typeof GpuMeshCache; Merger: typeof Merger };

/** Get one with `loadGpu`. */
export class CraterGpu {
  /** GPU buffers belong to one device, so draw the results with this one. */
  readonly device: GPUDevice;
  /** @internal */ readonly pipelines: Record<'compact' | 'place', GPUComputePipeline>;
  #engine: GpuBooleanEngine;
  #glue: Glue;
  #meshEngine: Promise<GpuMeshEngine> | undefined;
  #meshes = new WeakMap<MeshData, GpuMesh>();
  #last: Promise<unknown> = Promise.resolve();
  #lost: string | undefined;
  /** The functions that need no `GpuMesh`, with results that stay on the GPU. */
  readonly resident = new GpuResident(this);

  /** @internal */
  constructor(engine: GpuBooleanEngine, glue: Glue) {
    this.#engine = engine;
    this.#glue = glue;
    this.device = engine.device() as GPUDevice;
    void this.device.lost.then(({ message }) => (this.#lost = message || 'the device is gone'));
    const pipeline = (code: string) => this.device.createComputePipeline({ layout: 'auto', compute: { module: this.device.createShaderModule({ code }) } });
    this.pipelines = { compact: pipeline(compactShader), place: pipeline(placeShader) };
  }

  /** Copies two meshes to the GPU. Call `update` on the result to cut. */
  boolean(operation: BooleanOperation, first: MeshData, second: MeshData, options?: BooleanOptions): GpuBoolean {
    return new GpuBoolean(this, operation, first, second, options);
  }

  /** Copies a mesh to the GPU, for operations whose results stay there. */
  mesh(mesh: MeshData): GpuMesh {
    return new GpuMesh(this, mesh);
  }

  /** The volume of all meshes together. */
  union(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): Promise<BooleanResult> {
    return this.#combine('union', mesh, others, options);
  }

  /** `mesh` without the volume of the others. */
  subtract(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): Promise<BooleanResult> {
    return this.#combine('subtract', mesh, others, options);
  }

  /** The volume that all meshes share. */
  intersect(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): Promise<BooleanResult> {
    return this.#combine('intersect', mesh, others, options);
  }

  /** Several Booleans in a row: the first mesh, and what to do with each of the next ones. One cut comes after the other, so the settings of `MeetOptions` exist on the CPU only. */
  booleanChain(mesh: Operand, steps: BooleanStep[], options?: ChainOptions): Promise<BooleanResult> {
    return this.#chain(mesh, steps, options).then(({ left, finish }) => finish(left));
  }

  /**
   * An approximate Boolean for shapes that need no sharp edges: both meshes
   * become distances on a grid, and the result gets a whole new surface,
   * without UVs, colours or materials. Details below one grid step are lost.
   */
  async fieldBoolean(operation: BooleanOperation, a: Operand, b: Operand, { resolution = 64, sheets, allowOpen, ...rest }: FieldBooleanOptions = {}): Promise<MeshData> {
    return this.pair(a, b, rest, (_, a, placeA, b, placeB) => this.#engine.field(operation, a, placeA, b, placeB, resolution, openings(a, b, sheets, allowOpen)));
  }

  /** @internal */
  fieldSurface(operation: BooleanOperation, a: Operand, b: Operand, { resolution = 64, sheets, allowOpen, ...rest }: FieldBooleanOptions = {}): Promise<GpuArrays> {
    return this.pair(a, b, rest, async (engine, a, placeA, b, placeB) => {
      const surface = await this.#engine.fieldOnGpu(operation, a, placeA, b, placeB, resolution, openings(a, b, sheets, allowOpen));
      try {
        return engine.fieldSurface(surface);
      } finally {
        surface.free();
      }
    });
  }

  /** Joins loose triangles, removes duplicates, fills holes and turns every face outwards. */
  repair(mesh: MeshData, options?: RepairOptions): Promise<RepairResult> {
    return this.#with(mesh, (own) => own.repair(options));
  }

  /** Fewer triangles for nearly the same shape. Keeps UVs, colours and materials, and looks up the normals again. `keepBorders`, `keepSeams`, `maxError`, `maxTurn` and `fast` exist on the CPU only. */
  simplify(mesh: MeshData, options: SimplifyOptions): Promise<MeshData> {
    return this.#with(mesh, (own) => own.simplify(options));
  }

  /** Cuts the mesh in two along a plane. */
  split(mesh: MeshData, plane: Plane, options?: SplitOptions): Promise<SplitResult> {
    return this.#with(mesh, (own) => own.split(plane, options));
  }

  /** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
  slice(mesh: MeshData, plane: Plane, options?: SliceOptions): Promise<Contour[]>;
  slice(mesh: MeshData, planes: { points: Numbers[]; normal: Numbers }, options?: SliceOptions): Promise<Contour[][]>;
  slice(mesh: MeshData, planes: object, options?: SliceOptions): Promise<Contour[] | Contour[][]> {
    return this.#with(mesh, (own) => own.slice(planes as Plane, options));
  }

  /** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. */
  raycast(mesh: MeshData, rays: Numbers, maxDistance?: number, options?: CheckOptions): Promise<RayHits> {
    return this.#with(mesh, async (own) => copied(await own.raycast(rays, maxDistance, options)));
  }

  /** The nearest place on the surface for each point (x, y, z). */
  closestPoints(mesh: MeshData, points: Numbers, options?: CheckOptions): Promise<NearestPoints> {
    return this.#with(mesh, async (own) => copied(await own.closestPoints(points, options)));
  }

  /** 1 for each point (x, y, z) inside the closed mesh, 0 for the others. */
  contains(mesh: MeshData, points: Numbers, options?: SheetOptions): Promise<Uint8Array> {
    return this.#with(mesh, async (own) => copied(await own.contains(points, options)));
  }

  /** Whether the mesh is closed, its faults, size, area and volume. */
  inspect(mesh: MeshData): Promise<MeshReport> {
    return this.#with(mesh, (own) => own.inspect());
  }

  // New meshes from one mesh

  /** Takes noise and steps out of the surface. */
  smooth(mesh: MeshData, options?: SmoothOptions): Promise<MeshData> {
    return this.#with(mesh, async (own) => copied(await own.smooth(options)));
  }

  /** More triangles, and a rounder shape. */
  subdivide(mesh: MeshData, options?: SubdivideOptions): Promise<MeshData> {
    return this.#with(mesh, (own) => own.subdivide(options));
  }

  /** Moves the surface outwards, or inwards with a negative distance. */
  offset(mesh: MeshData, distance: number, options?: OffsetOptions): Promise<OffsetResult> {
    return this.#with(mesh, (own) => own.offset(distance, options));
  }

  /** Makes a closed plate out of an open surface. `side` says where the new material goes. */
  thicken(mesh: MeshData, thickness: number, side?: 'both' | 'front' | 'back', options?: ThickenOptions): Promise<OffsetResult> {
    return this.#with(mesh, (own) => own.thicken(thickness, side, options));
  }

  /** Joins equal vertices, and removes flat and double triangles. Joining near ones exists on the CPU only. */
  weld(mesh: MeshData, distance = 0, options?: WeldOptions): Promise<MeshData> {
    if (distance) return Promise.reject(new CraterError('Joining near vertices exists on the CPU only'));
    return this.#with(mesh, (own) => own.weld(options));
  }

  /** Turns all faces outwards. `flipped` counts the triangles that changed. */
  orient(mesh: MeshData, options?: OrientOptions): Promise<MeshData & { flipped: number }> {
    return this.#with(mesh, (own) => own.orient(options));
  }

  /** Puts several meshes into one, without cutting them. */
  merge(meshes: Operand[], options?: MergeOptions): Promise<MergeResult> {
    return this.resident.merge(meshes, options).then(copied);
  }

  /** Only the triangles with these numbers. */
  extract(mesh: MeshData, triangles: Numbers, options?: ExtractOptions): Promise<MeshData> {
    return this.#with(mesh, async (own) => copied(await own.extract(triangles, options)));
  }

  /** Moves some vertices to `targets` (x, y, z each); the surface follows smoothly. Vertices that should not move need a target, too. */
  deform(mesh: MeshData, vertices: Numbers, targets: Numbers, options?: DeformOptions): Promise<DeformResult> {
    return this.#with(mesh, (own) => own.deform(vertices, targets, options));
  }

  /** One mesh for each connected part. */
  separate(mesh: MeshData, options?: ConnectOptions): Promise<MeshData[]> {
    return this.#with(mesh, (own) => own.separate(options));
  }

  // Knowledge about a mesh

  /** The connected part that each triangle belongs to. */
  components(mesh: MeshData, options?: ConnectOptions): Promise<TriangleLabels> {
    return this.#with(mesh, async (own) => copied(await own.components(options)));
  }

  /** Divides the surface along edges that are sharper than an angle in degrees, and where the options say. */
  segment(mesh: MeshData, options?: number | SegmentOptions): Promise<TriangleLabels> {
    return this.#with(mesh, async (own) => copied(await own.segment(options)));
  }

  /** Regions that grow from start triangles, up to sharp edges and to each other. */
  segmentFrom(mesh: MeshData, triangles: Numbers, options?: SegmentOptions & { labels?: Numbers; rest?: boolean }): Promise<TriangleLabels> {
    return this.#with(mesh, (own) => own.segmentFrom(triangles, options));
  }

  /** How strongly the surface bends at each vertex. */
  curvature(mesh: MeshData, options?: CurvatureOptions): Promise<Curvature> {
    return this.#with(mesh, async (own) => copied(await own.curvature(options)));
  }

  /** The way along the surface from the nearest of the `sources` (vertices) to every vertex, up to a few percent too long. The CPU's `exact` form does not exist here. */
  geodesicDistances(mesh: MeshData, sources: Numbers, options?: GeodesicOptions): Promise<Float32Array> {
    return this.#with(mesh, async (own) => copied(await own.geodesicDistances(sources, options)));
  }

  /** The way along the surface between two vertices, up to a few percent longer than the shortest. The exact way exists on the CPU only, so `exact: false` has to be there. */
  geodesicPath(mesh: MeshData, from: number, to: number, options: PathOptions & { exact: false; details: true }): Promise<SurfacePath | null>;
  geodesicPath(mesh: MeshData, from: number, to: number, options: PathOptions & { exact: false; details?: false }): Promise<Float64Array | null>;
  geodesicPath(mesh: MeshData, from: number, to: number, options: PathOptions & { exact: false }): Promise<SurfacePath | Float64Array | null>;
  geodesicPath(mesh: MeshData, from: number, to: number, options: PathOptions & { exact: false }): Promise<SurfacePath | Float64Array | null> {
    if (options?.exact !== false) return Promise.reject(new CraterError('The exact way exists on the CPU only. The GPU needs `exact: false`'));
    return this.#with(mesh, (own) => own.geodesicPath(from, to, options));
  }

  /** For every vertex the nearest of the `sources` (vertices) along the surface, as its place in the list. -1 where none can be reached. */
  nearestSources(mesh: MeshData, sources: Numbers, options?: GeodesicOptions): Promise<Int32Array> {
    return this.#with(mesh, (own) => own.nearestSources(sources, options));
  }

  /** The rims of holes and of open surfaces, in the direction of the triangles along them. */
  openEdges(mesh: MeshData, options?: CheckOptions): Promise<Contour[]> {
    return this.#with(mesh, (own) => own.openEdges(options));
  }

  /** Every edge once: x, y, z of both ends, ready for `LineSegments`. */
  edges(mesh: MeshData, options?: CheckOptions): Promise<Float32Array> {
    return this.#with(mesh, (own) => own.edges(options));
  }

  /** The three neighbours of every triangle, across its first, second and third edge. -1 where there is none or more than one. */
  triangleNeighbors(mesh: MeshData, options?: CheckOptions): Promise<Int32Array> {
    return this.#with(mesh, (own) => own.triangleNeighbors(options));
  }

  /** The triangles of two meshes that touch or cut each other, as pairs: first mesh, second mesh. */
  collisions(a: Operand, b: Operand, options?: CollisionOptions): Promise<Uint32Array> {
    return this.pair(a, b, options, (engine, ...pair) => engine.collisions(...pair, extras('collisions', options)));
  }

  /** How different two surfaces are, for example before and after `simplify`. `detail` squared points are measured on every triangle. */
  compare(a: Operand, b: Operand, detail = 2, options?: CompareOptions): Promise<MeshComparison> {
    return this.pair(a, b, options, async (engine, ...pair) => {
      const found = await engine.compare(...pair, detail, extras('compare', options));
      const { result } = found.fields() as { result: MeshComparison };
      found.free();
      return result;
    });
  }

  /** The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP registration). */
  align(source: Numbers | MeshData, target: MeshData, options?: AlignOptions): Promise<Alignment> {
    return this.#with(target, (own) => own.align(source, options));
  }

  /** The edges that are sharper than `angle` degrees: x, y, z of both ends, ready for `LineSegments`. */
  sharpEdges(mesh: MeshData, angle?: number, options?: CheckOptions): Promise<Float32Array> {
    return this.#with(mesh, async (own) => copied(await own.sharpEdges(angle, options)));
  }

  /** A smooth normal for every vertex: x, y, z. */
  vertexNormals(mesh: MeshData, options?: CheckOptions & { weights?: 'area' | 'angle' | 'equal' }): Promise<Float32Array> {
    return this.#with(mesh, async (own) => copied(await own.vertexNormals(options)));
  }

  /** The flat normal of every triangle: x, y, z. */
  faceNormals(mesh: MeshData, options?: CheckOptions): Promise<Float32Array> {
    return this.#with(mesh, async (own) => copied(await own.faceNormals(options)));
  }

  /** Points spread evenly over the surface. The same `seed` gives the same points. */
  sampleSurface(mesh: MeshData, count: number, seed?: number, options?: SampleOptions): Promise<SurfaceSamples> {
    return this.#with(mesh, async (own) => copied(await own.sampleSurface(count, seed, options)));
  }

  /** The distance from each point (x, y, z) to the closed mesh, negative inside. */
  signedDistances(mesh: MeshData, points: Numbers, options?: SheetOptions): Promise<Float32Array> {
    return this.#with(mesh, async (own) => copied(await own.signedDistances(points, options)));
  }

  /** The distance to the mesh on a grid around it. */
  distanceField(mesh: MeshData, options?: FieldOptions): Promise<Field> {
    return this.#with(mesh, async (own) => copied(await own.distanceField(options)));
  }

  /** The vertices near each vertex: within one or two edges (`rings`), or within a `distance`. More rings, and `only`, exist on the CPU only. */
  vertexNeighbors(mesh: MeshData, options?: NeighborOptions): Promise<NeighborLists> {
    return this.#with(mesh, (own) => own.vertexNeighbors(options));
  }

  /** Writes new positions into the mesh. For animated meshes: rays and nearest points then go on without preparing the mesh again. */
  moveVertices(mesh: MeshData, positions: Numbers = mesh.positions): Promise<void> {
    return this.#with(mesh, async (own) => {
      const values = floats(positions);
      await own.moveVertices(values);
      if (values !== mesh.positions) mesh.positions.set(values);
    });
  }

  // Meshes from other things

  /** The smallest convex mesh around points or around a mesh. */
  convexHull(points: Numbers | MeshData, options?: HullOptions): Promise<MeshData> {
    return this.queue((engine) => engine.convexHull(pointsOf(points), extras('convexHull', options)));
  }

  /** The space that one convex shape covers while it moves over another. Shapes that are not convex count as their hull. */
  minkowskiSum(a: Numbers | MeshData, b: Numbers | MeshData, options?: LimitOptions): Promise<MeshData> {
    return this.queue((engine) => engine.minkowski(pointsOf(a), pointsOf(b), false, extras('minkowski', options)));
  }

  /** All differences between points of two convex shapes. It contains the origin exactly when the shapes touch. */
  minkowskiDifference(a: Numbers | MeshData, b: Numbers | MeshData, options?: LimitOptions): Promise<MeshData> {
    return this.queue((engine) => engine.minkowski(pointsOf(a), pointsOf(b), true, extras('minkowski', options)));
  }

  /** The surface where a field has the value `level`. Smaller values are inside. */
  levelSet(field: Field, level?: number, options?: LimitOptions): Promise<MeshData> {
    return this.resident.levelSet(field, level, options).then(copied);
  }

  /** The box that fits points or a mesh best. `tight` takes longer and finds a smaller one. */
  orientedBox(points: Numbers | MeshData, { tight = false, ...rest }: OrientedBoxOptions = {}): Promise<OrientedBox> {
    return this.queue((engine) => engine.orientedBox(pointsOf(points), tight, extras('orientedBox', rest, { tight })));
  }

  // Point clouds: x, y, z per point

  /** The nearest points of the cloud for each query: a `count` of them, at most 32, or all within a `distance`. With a `distance`, the queries are the cloud's own points; the CPU takes any. */
  pointNeighbors(points: Numbers, queries: Numbers = points, { count, distance }: { count?: number; distance?: number } = {}): Promise<PointNeighbors> {
    if (distance === undefined) return this.resident.pointNeighbors(points, queries, { count }).then(copied);
    if (queries !== points) return Promise.reject(new CraterError("Within a distance, the GPU finds the neighbours of the cloud's own points only"));
    if (!(distance >= 0 && distance < Infinity)) return Promise.reject(new CraterError('distance must be a number from 0 up'));
    return this.queue((engine) => engine.pointsWithin(floats(points), distance));
  }

  /** A normal for every point, from its neighbours, at most 31. `awayFrom` or `towards` a place says which way they point. */
  estimateNormals(points: Numbers, options?: NormalOptions): Promise<Float32Array> {
    return this.resident.estimateNormals(points, options).then(copied);
  }

  /** One point for every cube of this size. */
  downsample(points: Numbers, size: number, options?: DownsampleOptions): Promise<ReducedPoints> {
    return this.queue((engine) => engine.downsample(floats(points), size, extras('downsample', options)));
  }

  /** The cloud without repeated points. With `normals`, points at one place only count as repeated when their normals are equal, too. */
  uniquePoints(points: Numbers, options?: UniquePointOptions): Promise<ReducedPoints> {
    return this.queue((engine) => engine.uniquePoints(floats(points), extras('uniquePoints', options)));
  }

  /** The numbers of the points that are far away from the others. Without a `distance`, at most 30 `neighbors` count. */
  outliers(points: Numbers, { neighbors = 16, deviations = 2, distance, ...rest }: OutlierOptions = {}): Promise<Uint32Array> {
    if (distance !== undefined && !(distance > 0 && distance < Infinity)) return Promise.reject(new CraterError('distance must be a number above 0'));
    return this.queue((engine) => engine.outliers(floats(points), neighbors, distance, deviations, extras('outliers', rest)));
  }

  /** A sphere with normals. The other shapes exist on the CPU only. */
  shape(kind: 'sphere', options?: Shapes['sphere']): Promise<MeshData> {
    if (kind !== 'sphere') return Promise.reject(new CraterError('The GPU makes spheres only'));
    return this.resident.sphere(options).then(copied);
  }

  // Files

  /** The bytes of a binary PLY file. The GPU writes meshes that have only positions and indices, and the CPU all others. */
  writeMesh(mesh: MeshData, format: 'ply', options?: CheckOptions): Promise<Uint8Array> {
    if (format !== 'ply') return Promise.reject(new CraterError('The GPU writes PLY files only'));
    return this.#with(mesh, (own) => own.ply(options));
  }

  /** @internal */
  merger(meshes: Operand[], options?: CheckOptions): Merger {
    const merger = new this.#glue.Merger();
    const temporary: MeshHandle[] = [];
    try {
      for (const mesh of meshes) {
        const placed = this.#place(mesh, temporary, options);
        merger.add(placed.handle, placed.matrix);
      }
      return merger;
    } catch (error) {
      merger.free();
      throw error;
    } finally {
      for (const handle of temporary) handle.free();
    }
  }

  /** `temporary` gets the handle, which the caller has to free. */
  #place(operand: Operand, temporary: MeshHandle[], options?: CheckOptions): { handle: MeshHandle; matrix: Float32Array } {
    const { mesh, matrix } = 'mesh' in operand ? operand : { mesh: operand, matrix: IDENTITY };
    if (matrix.length !== 16) throw new CraterError('a matrix has 16 numbers');
    checkMesh(mesh);
    // The engine takes no stretching or shearing, so that goes into a copy.
    const even = scalesEvenly(matrix);
    const handle = this.handle(even ? mesh : transformed(mesh, matrix));
    temporary.push(handle);
    checkDefects(handle, options);
    return { handle, matrix: Float32Array.from(even ? matrix : IDENTITY) };
  }

  #refuse(operand: Operand, options: CheckOptions) {
    const temporary: MeshHandle[] = [];
    try {
      this.#place(operand, temporary, options);
    } finally {
      for (const handle of temporary) handle.free();
    }
  }

  /** @internal */
  pair<T>(a: Operand, b: Operand, options: CheckOptions | undefined, work: (engine: GpuMeshEngine, a: MeshHandle, placeA: Float32Array, b: MeshHandle, placeB: Float32Array) => Promise<T>): Promise<T> {
    return this.queue(async (engine) => {
      const temporary: MeshHandle[] = [];
      try {
        const [left, right] = [this.#place(a, temporary, options), this.#place(b, temporary, options)];
        return await work(engine, left.handle, left.matrix, right.handle, right.matrix);
      } finally {
        for (const handle of temporary) handle.free();
      }
    });
  }

  /** Frees what was prepared for a mesh. Needed only after changing its arrays, or to free memory early. */
  release(mesh: MeshData): void {
    this.#meshes.get(mesh)?.dispose();
    this.#meshes.delete(mesh);
  }

  async #with<T>(mesh: MeshData, work: (own: GpuMesh) => Promise<T>): Promise<T> {
    let own = this.#meshes.get(mesh);
    if (!own) {
      own = this.mesh(mesh);
      this.#meshes.set(mesh, own);
    }
    return work(own);
  }

  async #combine(operation: BooleanOperation, mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): Promise<BooleanResult> {
    const { left, finish } = await this.#chain(mesh, (Array.isArray(others) ? others : [others]).map((mesh) => ({ operation, mesh })), options);
    return finish(left);
  }

  /** One Boolean after the other. `left` is what they leave, with names in place of its materials. */
  async #chain(mesh: Operand, steps: BooleanStep[], { allowOpen = false, sheets, ...rest }: BooleanOptions & ChainOptions = {}): Promise<{ left: MeshData; named: (operand: Operand, number: number) => PlacedMesh; finish: (left: MeshData) => BooleanResult; names: Names }> {
    const settings = extras('booleanChain', rest);
    onCpuOnly(settings, Object.keys(settings).join(' '));
    if (rest.reject?.length) for (const operand of [mesh, ...steps.map((step) => step.mesh)]) this.#refuse(operand, rest);
    for (const { operation } of steps) oneOf('operation', operation, ['union', 'subtract', 'intersect']);
    const placed = (operand: Operand): PlacedMesh => ('mesh' in operand ? operand : { mesh: operand, matrix: IDENTITY });
    // The engine carries one number per triangle through every cut, so for the
    // time of the work it names the mesh and the material together.
    const names: Names = { list: [], painted: [mesh, ...steps.map((step) => step.mesh)].some((operand) => !!placed(operand).mesh.materials) };
    const named = (operand: Operand, number: number): PlacedMesh => {
      const { mesh: { materials, ...data }, matrix } = placed(operand);
      checkMesh(data);
      const ids = new Map<number, number>();
      const id = (material: number) => {
        if (!ids.has(material)) ids.set(material, names.list.push({ operand: number, material }) - 1);
        return ids.get(material)!;
      };
      return { mesh: { ...data, materials: Uint32Array.from({ length: data.indices.length / 3 }, (_, t) => id(materials?.[t] ?? 0)) }, matrix };
    };
    const whole = ({ mesh, matrix }: PlacedMesh) => transformed(mesh, matrix);
    let left = whole(named(mesh, 0));
    const [firstSheet] = sheetsOf(sheets, true);
    /** What a cut would refuse, for a mesh that none looks at. */
    const check = (own: MeshData, name: string) => {
      const handle = this.handle(own);
      try {
        checkClosed(handle, name, 'allowOpen');
      } finally {
        handle.free();
      }
    };
    if (!steps.length && !allowOpen && !firstSheet) check(left, 'The first mesh');
    let cutBefore = false;
    for (const [i, step] of steps.entries()) {
      const { operation, sheet = sheets === 'others' } = step;
      const right = named(step.mesh, i + 1);
      if (!left.indices.length) {
        if (!allowOpen && !sheet) check(right.mesh, `Mesh ${i + 2}`);
        // Nothing is left to cut.
        if (operation === 'union') left = whole(right);
        continue;
      }
      // Where a result touches itself, two of its points can be at one place. It is a solid all the same.
      const cut = new GpuBoolean(this, operation, left, right.mesh, { allowOpen, sheets: sheet ? 'others' : sheets }, cutBefore, sheet);
      try {
        await cut.update(right.matrix);
        const { operands: _, ...result } = await cut.read();
        left = result;
      } finally {
        cut.dispose();
      }
      cutBefore = true;
    }
    const finish = ({ materials: ids = new Uint32Array(), ...result }: MeshData): BooleanResult => ({
      ...(ids.length ? result : { positions: result.positions, indices: result.indices }),
      ...(names.painted && ids.length && { materials: ids.map((id) => names.list[id].material) }),
      operands: Uint16Array.from(ids, (id) => names.list[id].operand),
    });
    return { left, named, finish, names };
  }

  /** @internal The last step stays on the GPU. */
  async chained(mesh: Operand, steps: BooleanStep[], options?: BooleanOptions): Promise<GpuBoolean> {
    const last = steps.at(-1);
    if (!last) throw new CraterError('A chain that stays on the GPU needs a step');
    oneOf('operation', last.operation, ['union', 'subtract', 'intersect']);
    // Only the meshes that come in are looked at, not what the steps make of them.
    const { reject, creaseAngle, ...rest } = options ?? {};
    if (reject?.length) this.#refuse(last.mesh, { reject, creaseAngle });
    const { left, named, names } = await this.#chain(mesh, steps.slice(0, -1), options);
    if (!left.indices.length) throw new CraterError('Nothing is left for the last step to cut');
    const { mesh: own, matrix } = named(last.mesh, steps.length);
    names.painted ||= !!('mesh' in last.mesh ? last.mesh.mesh : last.mesh).materials;
    const sheet = last.sheet ?? options?.sheets === 'others';
    const cut = new GpuBoolean(this, last.operation, left, own, rest, steps.length > 1, sheet, names);
    try {
      await cut.update(matrix);
      return cut;
    } catch (error) {
      cut.dispose();
      throw error;
    }
  }

  /** @internal */
  cache(): GpuMeshCache {
    return new this.#glue.GpuMeshCache();
  }

  /** @internal The engine takes one operation at a time. */
  queue<T>(work: (engine: GpuMeshEngine) => Promise<T> | T): Promise<T> {
    return this.alone(async () => {
      const making = (this.#meshEngine ??= this.#engine.mesh_engine());
      making.catch(() => (this.#meshEngine = undefined));
      return work(await making);
    });
  }

  /** @internal Nothing else of Crater's runs on the GPU meanwhile, so what fails belongs to this work. */
  alone<T>(work: () => Promise<T> | T): Promise<T> {
    const next = this.#last.then(async () => {
      const check = () => {
        if (this.#lost) throw new CraterError(`The GPU failed: ${this.#lost}. Call loadGpu again.`, 'gpu-failed');
      };
      check();
      try {
        return await guarded(this.device, work);
      } finally {
        // Whatever came out then, right or wrong, the reason is this.
        check();
      }
    });
    this.#last = next.catch(() => {});
    return next.catch((error: unknown) => Promise.reject(asCraterError(error)));
  }

  /** @internal */
  handle(mesh: MeshData): MeshHandle {
    return new this.#glue.MeshHandle(mesh.positions, mesh.indices, mesh.normals, mesh.tangents, mesh.uvs, mesh.colors, mesh.materials);
  }

  /** @internal Only inside `alone`. */
  cut(operation: BooleanOperation, a: MeshHandle, b: MeshHandle, matrix: Float32Array, sheets: Uint8Array): Promise<Cut> {
    return this.#engine.cut(operation, a, b, matrix, sheets);
  }
}

/** Functions whose results stay on the GPU until you call `read`. Those of one mesh are in `GpuMesh`. */
export class GpuResident {
  #gpu: CraterGpu;

  /** @internal */
  constructor(gpu: CraterGpu) {
    this.#gpu = gpu;
  }

  /** Puts several meshes into one, without cutting them. */
  merge(meshes: Operand[], options?: MergeOptions): Promise<GpuResult<MergeResult, MeshOnGpu>> {
    return this.#kept((engine) => engine.merge(this.#gpu.merger(meshes, options), extras('merge', options)), whole<MergeResult>);
  }

  /**
   * Several Booleans in a row, the last one with its result on the GPU. Its
   * `update` moves the mesh of the last step and cuts again; the steps before
   * it stay as they are.
   */
  booleanChain(mesh: Operand, steps: BooleanStep[], options?: ChainOptions): Promise<GpuBoolean> {
    return this.#gpu.chained(mesh, steps, options);
  }

  /** The surface where a field has the value `level`. Smaller values are inside. */
  levelSet(field: Field, level = 0, options?: LimitOptions): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#kept((engine) => engine.levelSet(doubles(field.values), fieldSize(field), doubles(field.min), doubles(field.max), level, extras('levelSet', options)), whole<MeshData>);
  }

  /** A sphere with normals. */
  sphere({ radius = 1, segments = 32, rings = 16 }: Shapes['sphere'] = {}): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#kept((engine) => engine.sphere(radius, segments, rings), whole<MeshData>);
  }

  /** The `count` nearest points of the cloud for each query, at most 32. Within a `distance`, `uploaded` is true. */
  async pointNeighbors(points: Numbers, queries: Numbers = points, { count = 1, distance }: { count?: number; distance?: number } = {}): Promise<GpuResult<PointNeighbors, { points: GPUBuffer; distances: GPUBuffer }>> {
    if (distance !== undefined) {
      const { offsets, points: near, distances } = await this.#gpu.pointNeighbors(points, queries, { distance });
      return this.#gpu.queue(() => new GpuResult<PointNeighbors, { points: GPUBuffer; distances: GPUBuffer }>(this.#gpu, sent(this.#gpu.device, { points: near, distances }, { offsets }), whole<PointNeighbors>, true));
    }
    return this.#kept((engine) => engine.pointNeighbors(floats(points), floats(queries), count), whole<PointNeighbors>);
  }

  /** A normal for every point, from its neighbours, at most 31. */
  estimateNormals(points: Numbers, { neighbors = 16, awayFrom, towards, ...rest }: NormalOptions = {}): Promise<GpuResult<Float32Array>> {
    return this.#kept((engine) => engine.estimateNormals(floats(points), neighbors, floats(towards ?? awayFrom ?? []), !!towards, extras('estimateNormals', rest)), onlyValues);
  }

  /**
   * Booleans of several meshes, one after another. `update` on the result
   * moves the last of them. For two meshes, `gpu.boolean` does the same.
   */
  union(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): Promise<GpuBoolean> {
    return this.#gpu.chained(mesh, steps('union', others), options);
  }

  /** `mesh` without the volume of the others. `update` on the result moves the last of them. */
  subtract(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): Promise<GpuBoolean> {
    return this.#gpu.chained(mesh, steps('subtract', others), options);
  }

  /** The volume that all meshes share. `update` on the result moves the last of them. */
  intersect(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): Promise<GpuBoolean> {
    return this.#gpu.chained(mesh, steps('intersect', others), options);
  }

  /** An approximate Boolean on a grid. In the buffers, neighbouring triangles do not always share their vertices; `read` joins them. */
  async fieldBoolean(operation: BooleanOperation, a: Operand, b: Operand, options?: FieldBooleanOptions): Promise<GpuResult<MeshData, MeshOnGpu>> {
    const found = await this.#gpu.fieldSurface(operation, a, b, options);
    return this.#gpu.queue((engine) => new GpuResult<MeshData, MeshOnGpu>(this.#gpu, found, async (mesh: MeshData) => {
      if (!mesh.indices.length) return mesh;
      const handle = this.#gpu.handle(mesh);
      try {
        return (await engine.weld(handle, {})) as MeshData;
      } finally {
        handle.free();
      }
    }));
  }

  /** Pairs of triangles that touch: first mesh, second mesh. `uploaded` is true when the CPU had to decide some of them. */
  async collisions(a: Operand, b: Operand, options?: CollisionOptions): Promise<GpuResult<Uint32Array>> {
    const found = await this.#gpu.pair(a, b, options, (engine, ...pair) => engine.collisionsOnGpu(...pair, extras('collisions', options)));
    return this.#either(found, ({ values }: { values: Uint32Array }) => values, () => this.#gpu.collisions(a, b, options), (values) => ({ values }));
  }

  /**
   * How different two surfaces are. Each buffer holds eight numbers for one
   * direction: the sum of distance × area and of distance² × area, then the
   * area, each as two numbers to add up, then the largest distance. With `oneWay`, `bToA` holds zeros.
   */
  async compare(a: Operand, b: Operand, detail = 2, options?: CompareOptions): Promise<GpuResult<MeshComparison, { aToB: GPUBuffer; bToA: GPUBuffer }>> {
    const found = await this.#gpu.pair(a, b, options, (engine, ...pair) => engine.compare(...pair, detail, extras('compare', options)));
    return this.#gpu.queue(() => new GpuResult<MeshComparison, { aToB: GPUBuffer; bToA: GPUBuffer }>(this.#gpu, found, ({ result }: { result: MeshComparison }) => result));
  }

  /** The smallest convex mesh around points or around a mesh. `uploaded` is true where the CPU had to decide. */
  async convexHull(points: Numbers | MeshData, options?: HullOptions): Promise<GpuResult<MeshData, MeshOnGpu>> {
    const found = await this.#gpu.queue((engine) => engine.hullOnGpu(pointsOf(points), extras('convexHull', options)));
    return this.#either(found, whole<MeshData>, () => this.#gpu.convexHull(points, options), ({ positions, indices }) => ({ positions, indices }));
  }

  /** The space that one convex shape covers while it moves over another. `uploaded` is true where the CPU had to decide. */
  minkowskiSum(a: Numbers | MeshData, b: Numbers | MeshData, options?: LimitOptions): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#minkowski(a, b, false, options);
  }

  /** All differences between points of two convex shapes. `uploaded` is true where the CPU had to decide. */
  minkowskiDifference(a: Numbers | MeshData, b: Numbers | MeshData, options?: LimitOptions): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#minkowski(a, b, true, options);
  }

  async #minkowski(a: Numbers | MeshData, b: Numbers | MeshData, difference: boolean, options?: LimitOptions): Promise<GpuResult<MeshData, MeshOnGpu>> {
    const found = await this.#gpu.queue((engine) => engine.minkowskiOnGpu(pointsOf(a), pointsOf(b), difference, extras('minkowski', options)));
    return this.#either(found, whole<MeshData>, () => (difference ? this.#gpu.minkowskiDifference(a, b, options) : this.#gpu.minkowskiSum(a, b, options)), ({ positions, indices }) => ({ positions, indices }));
  }

  /** The box that fits best. `values` holds the centre, the three axes and half of the size along each: 15 numbers. `uploaded` is true for flat things. */
  async orientedBox(points: Numbers | MeshData, options: OrientedBoxOptions = {}): Promise<GpuResult<OrientedBox>> {
    const { tight = false, ...rest } = options;
    const found = await this.#gpu.queue((engine) => engine.orientedBoxOnGpu(pointsOf(points), tight, extras('orientedBox', rest, { tight })));
    return this.#either(
      found,
      ({ box }: { box: OrientedBox }) => box,
      () => this.#gpu.orientedBox(points, options),
      ({ center, axes, size }) => ({ values: Float32Array.from([...center, ...axes.flatMap((axis) => [...axis]), ...size.map((v) => v / 2)]) }),
      (box) => ({ box }),
    );
  }

  /** One point for every cube of this size. */
  downsample(points: Numbers, size: number, options?: DownsampleOptions): Promise<GpuResult<ReducedPoints, { points: GPUBuffer; indices: GPUBuffer }>> {
    return this.#kept((engine) => engine.downsampleOnGpu(floats(points), size, extras('downsample', options)), whole<ReducedPoints>);
  }

  /** The cloud without repeated points. */
  uniquePoints(points: Numbers, options?: UniquePointOptions): Promise<GpuResult<ReducedPoints, { points: GPUBuffer; indices: GPUBuffer }>> {
    return this.#kept((engine) => engine.uniquePointsOnGpu(floats(points), extras('uniquePoints', options)), whole<ReducedPoints>);
  }

  /** The numbers of the points that are far away from the others. With a `distance`, `uploaded` is true. */
  async outliers(points: Numbers, options: OutlierOptions = {}): Promise<GpuResult<Uint32Array>> {
    const { neighbors = 16, deviations = 2, distance, ...rest } = options;
    const found = distance === undefined ? await this.#gpu.queue((engine) => engine.outliersOnGpu(floats(points), neighbors, deviations, extras('outliers', rest))) : undefined;
    return this.#either(found, ({ values }: { values: Uint32Array }) => values, () => this.#gpu.outliers(points, options), (values) => ({ values }));
  }

  /** The engine's GPU form, or else the plain result, uploaded. */
  async #either<T, B, F>(found: GpuArrays | undefined, finish: (found: F) => T, plain: () => Promise<T>, lists: (result: T) => Parameters<typeof sent>[1], fields: (result: T) => object = () => ({})): Promise<GpuResult<T, B>> {
    const result = found ? undefined : await plain();
    return this.#gpu.queue(() => new GpuResult<T, B>(this.#gpu, found ?? sent(this.#gpu.device, lists(result!), fields(result!)), finish as (found: never) => T, !found));
  }

  #kept<T, B>(work: (engine: GpuMeshEngine) => Promise<GpuArrays>, finish: (found: never) => T): Promise<GpuResult<T, B>> {
    return this.#gpu.queue(async (engine) => new GpuResult<T, B>(this.#gpu, await work(engine), finish));
  }
}

const steps = (operation: BooleanOperation, others: Operand | Operand[]): BooleanStep[] => (Array.isArray(others) ? others : [others]).map((mesh) => ({ operation, mesh }));

type PlacedMesh = { mesh: MeshData; matrix: Numbers };
/** What the numbers in the materials of a chain stand for. */
type Names = { list: { operand: number; material: number }[]; painted: boolean };

/** Both meshes the way the shaders and the cut use them. */
interface Prepared {
  handles: [MeshHandle, MeshHandle];
  sources: [Source, Source];
  /** What was worked into the second mesh, because the engine takes no stretching. */
  baked: Numbers;
  channels: Channel[];
  vertices: [number, number];
  triangles: [number, number];
  /** Ranges of triangles with one material. */
  runs: { from: number; to: number; operand: 0 | 1; material: number }[];
  /** All triangles, with the second mesh's vertices after the first one's. */
  drawn: GPUBuffer;
  /** Positions, normals and tangents of the second mesh in its own space. */
  loose: Partial<Record<Channel, GPUBuffer>>;
}

/** One Boolean of two meshes, ready to run again whenever the second mesh moves. */
export class GpuBoolean {
  /** Undefined before the first `update`. They can change with every update. */
  buffers: GpuMeshBuffers | undefined;
  /** What to draw: together all triangles of the result. */
  groups: GpuGroup[] = [];
  /** The number of indices in use. */
  indexCount = 0;

  #gpu: CraterGpu;
  #operation: BooleanOperation;
  #inputs: [Source, Source];
  /** Whether each mesh may be open. */
  #open: [boolean, boolean];
  #sheets: Uint8Array;
  #names: Names | undefined;
  #reject: CheckOptions;
  #prepared: Prepared | undefined;
  #vertexCapacity = 0;
  #patch: MeshData = { positions: new Float32Array(), indices: new Uint32Array() };
  #params: GPUBuffer[] = [];
  #selection: GPUBuffer | undefined;
  #last: Promise<unknown> = Promise.resolve();
  #disposed = false;

  /** @internal */
  constructor(gpu: CraterGpu, operation: BooleanOperation, first: MeshData, second: MeshData, { allowOpen = false, sheets, reject, creaseAngle }: BooleanOptions = {}, cutBefore = false, sheet = false, names?: Names) {
    this.#gpu = gpu;
    this.#operation = operation;
    this.#inputs = matched(first, second);
    this.#sheets = sheetsOf(sheets, !cutBefore);
    if (sheet) this.#sheets[1] = 1;
    this.#names = names;
    this.#reject = { reject, creaseAngle };
    this.#open = [allowOpen || cutBefore || !!this.#sheets[0], allowOpen || !!this.#sheets[1]];
  }

  /** The number of vertices in the buffers. Some are not used by any triangle. */
  get vertexCount(): number {
    const { vertices } = this.#prepared ?? { vertices: [0, 0] };
    return vertices[0] + vertices[1] + this.#patch.positions.length / 3;
  }

  /**
   * Cuts with the second mesh at this place: a column-major matrix from its
   * space to the space of the first mesh, where the result stands. When the
   * promise resolves, the new result is ready to draw.
   */
  update(matrix: Numbers = IDENTITY): Promise<void> {
    if (matrix.length !== 16) return Promise.reject(new CraterError('a matrix has 16 numbers'));
    const place = Float32Array.from(matrix);
    return this.#queue(async () => {
      if (this.#disposed) throw new CraterError('This Boolean was disposed');
      const { prepared, rest } = this.#prepare(place);
      const cut = await this.#gpu.cut(this.#operation, ...prepared.handles, rest, this.#sheets);
      try {
        if (!this.#disposed) this.#assemble(prepared, cut, rest);
      } finally {
        cut.free();
      }
    });
  }

  /** Copies the result back from the GPU, for example to save it. */
  read(): Promise<BooleanResult> {
    return this.#queue(async () => {
      const [prepared, buffers] = [this.#prepared, this.buffers];
      if (this.#disposed || !prepared || !buffers) throw new CraterError('Call update before read');
      const { device } = this.#gpu;
      const [first, second] = prepared.vertices;
      const placed = (Object.keys(prepared.loose) as Channel[]).map((channel) => ({ channel, size: CHANNELS[channel] * 4 }));
      const indexBytes = this.indexCount * 4;
      const copy = device.createBuffer({ size: Math.max(4, indexBytes + placed.reduce((sum, { size }) => sum + size * second, 0)), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      if (indexBytes) encoder.copyBufferToBuffer(buffers.indices, 0, copy, 0, indexBytes);
      let at = indexBytes;
      for (const { channel, size } of placed) {
        encoder.copyBufferToBuffer(buffers[channel]!, first * size, copy, at, second * size);
        at += second * size;
      }
      device.queue.submit([encoder.finish()]);
      try {
        await copy.mapAsync(GPUMapMode.READ);
        const bytes = copy.getMappedRange();
        at = indexBytes;
        const moved: Partial<Record<Channel, Float32Array>> = {};
        for (const { channel, size } of placed) {
          moved[channel] = new Float32Array(bytes, at, (second * size) / 4);
          at += second * size;
        }
        return this.#collect(prepared, new Uint32Array(bytes, 0, this.indexCount), moved);
      } finally {
        copy.destroy();
      }
    });
  }

  /** Frees everything, the buffers too. */
  dispose(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    // A cut that is running still uses the meshes.
    void this.#queue(async () => {
      this.#forget();
      for (const buffer of [...Object.values(this.buffers ?? {}), ...this.#params, this.#selection]) buffer?.destroy();
      this.buffers = undefined;
      this.groups = [];
      this.indexCount = 0;
    });
  }

  #queue<T>(work: () => Promise<T>): Promise<T> {
    const next = this.#last.then(() => this.#gpu.alone(work));
    this.#last = next.catch(() => {});
    return next;
  }

  /** The meshes in GPU memory, and the part of the matrix that only moves, turns, mirrors and scales evenly. */
  #prepare(matrix: Float32Array): { prepared: Prepared; rest: Float32Array } {
    if (this.#prepared) {
      // Rounding makes the same stretch a little different in every frame.
      const rest = multiplied(matrix, this.#prepared.baked, true);
      if (rest && scalesEvenly(rest)) return { prepared: this.#prepared, rest: Float32Array.from(rest) };
      this.#forget();
    }
    const { baked, rest } = splitScale(matrix);
    const [first, second] = this.#inputs;
    const sources: [Source, Source] = [first, baked === IDENTITY_KEY ? second : (transformed(second, baked) as Source)];
    const { device } = this.#gpu;
    const handles = sources.map((mesh) => this.#gpu.handle(mesh)) as [MeshHandle, MeshHandle];
    handles.forEach((handle, i) => {
      try {
        checkDefects(handle, this.#reject);
      } catch (error) {
        for (const each of handles) each.free();
        throw error;
      }
      const faults = this.#open[i] ? 0 : handle.faults();
      if (!faults) return;
      for (const each of handles) each.free();
      throw new CraterError(`The ${i ? 'second' : 'first'} mesh is not closed: ${faults} of its edges do not join exactly two triangles. Repair it first, or pass allowOpen.`, 'open-mesh');
    });
    const vertices = sources.map((mesh) => mesh.positions.length / 3) as [number, number];
    const lists = handles.map((handle) => handle.drawn_triangles());
    const triangles = lists.map(([indices]) => indices.length / 3) as [number, number];
    const drawn = device.createBuffer({ size: (triangles[0] + triangles[1]) * 12, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
    const all = new Uint32Array(drawn.getMappedRange());
    all.set(lists[0][0]);
    const offset = lists[0][0].length;
    lists[1][0].forEach((v, i) => (all[offset + i] = v + vertices[0]));
    drawn.unmap();
    const runs: Prepared['runs'] = [];
    lists.forEach(([, from], operand) => {
      const base = operand ? triangles[0] : 0;
      const { materials } = sources[operand];
      if (!materials) {
        runs.push({ from: base, to: base + from.length, operand: operand as 0 | 1, material: 0 });
        return;
      }
      for (let t = 0, start = 0; t < from.length; t++) {
        const material = materials[from[t]];
        if (t + 1 < from.length && materials[from[t + 1]] === material) continue;
        runs.push({ from: base + start, to: base + t + 1, operand: operand as 0 | 1, material });
        start = t + 1;
      }
    });
    const channels = (Object.keys(CHANNELS) as Channel[]).filter((channel) => first[channel]);
    const loose: Prepared['loose'] = {};
    for (const channel of ['positions', 'normals', 'tangents'] as const) {
      const values = sources[1][channel];
      if (values) loose[channel] = filled(device, values, GPUBufferUsage.STORAGE);
    }
    this.#prepared = { handles, sources, baked, channels, vertices, triangles, runs, drawn, loose };
    this.#vertexCapacity = 0;
    return { prepared: this.#prepared, rest: Float32Array.from(rest) };
  }

  #forget() {
    if (!this.#prepared) return;
    for (const handle of this.#prepared.handles) handle.free();
    for (const buffer of [this.#prepared.drawn, ...Object.values(this.#prepared.loose)]) buffer.destroy();
    this.#prepared = undefined;
  }

  /** Everything here happens in one task, so a frame shows either the old result or the new one. */
  #assemble(prepared: Prepared, cut: Cut, matrix: Float32Array) {
    const { device, pipelines } = this.#gpu;
    const [first, second] = prepared.vertices;
    const total = prepared.triangles[0] + prepared.triangles[1];
    const handle = cut.patch()!;
    const patch = sorted(handle, cut.patch_operands());
    handle.free();
    this.#patch = patch.mesh;
    const added = patch.mesh.positions.length / 3;
    this.#reserve(prepared, first + second + added, patch.mesh.indices.length);
    const buffers = this.buffers!;
    for (const channel of prepared.channels) {
      const values = patch.mesh[channel];
      if (values?.length) device.queue.writeBuffer(buffers[channel]!, (first + second) * CHANNELS[channel] * 4, values as Float32Array<ArrayBuffer>);
    }

    const [words, prefix] = [cut.words(), cut.prefix()];
    const rank = (t: number) => (t >= total ? kept : prefix[t >> 5] + bits(words[t >> 5] & ((1 << (t & 31)) - 1)));
    const kept = cut.kept_a() + cut.kept_b();
    if (patch.mesh.indices.length) device.queue.writeBuffer(buffers.indices, kept * 12, patch.mesh.indices.map((v) => v + first + second) as Uint32Array<ArrayBuffer>);
    // The bits and the counts go into one buffer, the counts after the bits.
    const selection = new Uint32Array(words.length * 2);
    selection.set(words);
    selection.set(prefix, words.length);
    if (!this.#selection || this.#selection.size < selection.byteLength) {
      this.#selection?.destroy();
      this.#selection = device.createBuffer({ size: selection.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    device.queue.writeBuffer(this.#selection, 0, selection);

    this.#params[0] ??= device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.#params[1] ??= device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.#params[0], 0, new Uint32Array([total, prepared.triangles[0], cut.b_reversed() ? 1 : 0, words.length]));
    const place = new ArrayBuffer(144);
    new Float32Array(place).set(matrix);
    // How the matrix turns directions, with the length taken out.
    const scale = Math.hypot(matrix[0], matrix[1], matrix[2]) || 1;
    new Float32Array(place, 64).set(matrix.map((v) => v / scale));
    const mirrored = determinant(matrix) < 0;
    const inside = this.#operation === 'subtract';
    new Uint32Array(place, 128).set([second, first, 0]);
    new Float32Array(place, 140).set([inside ? -1 : 1]);
    device.queue.writeBuffer(this.#params[1], 0, place);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const run = (pipeline: GPUComputePipeline, buffers: GPUBuffer[], items: number) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) }));
      pass.dispatchWorkgroups(Math.min(65535, Math.ceil(items / 256)), Math.ceil(items / ROW));
    };
    run(pipelines.compact, [this.#params[0], this.#selection, prepared.drawn, buffers.indices], total);
    run(pipelines.place, [this.#params[1], prepared.loose.positions!, prepared.loose.normals!, buffers.positions, buffers.normals], second);
    pass.end();
    if (prepared.loose.tangents) {
      // Tangents are rare and small enough to turn here.
      const tangents = sourceTangents(prepared.sources[1].tangents!, matrix, scale, mirrored !== inside ? -1 : 1);
      device.queue.writeBuffer(buffers.tangents!, first * 16, tangents);
    }
    device.queue.submit([encoder.finish()]);

    const groups: GpuGroup[] = [];
    const add = (part: GpuGroup) => {
      const group = this.#names ? { ...part, ...this.#names.list[part.material] } : part;
      const last = groups.at(-1);
      if (!group.count) return;
      if (last && last.operand === group.operand && last.material === group.material && last.start + last.count === group.start) last.count += group.count;
      else groups.push(group);
    };
    for (const { from, to, operand, material } of prepared.runs) add({ start: rank(from) * 3, count: (rank(to) - rank(from)) * 3, operand, material });
    for (const { start, count, operand, material } of patch.groups) add({ start: kept * 3 + start, count, operand, material });
    this.groups = groups;
    this.indexCount = kept * 3 + patch.mesh.indices.length;
  }

  /** Makes the buffers larger when the new part does not fit. */
  #reserve(prepared: Prepared, vertices: number, patchIndices: number) {
    const { device } = this.#gpu;
    const [first, second] = prepared.vertices;
    const indexBytes = (prepared.triangles[0] + prepared.triangles[1]) * 12 + patchIndices * 4;
    const old = this.buffers;
    if (old && vertices <= this.#vertexCapacity && indexBytes <= old.indices.size) return;
    this.#vertexCapacity = first + second + Math.max(4096, (vertices - first - second) * 2);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buffers = { indices: device.createBuffer({ size: indexBytes + Math.max(49152, patchIndices * 4), usage: usage | GPUBufferUsage.INDEX }) } as GpuMeshBuffers;
    for (const channel of prepared.channels) {
      const buffer = device.createBuffer({ size: this.#vertexCapacity * CHANNELS[channel] * 4, usage: usage | GPUBufferUsage.VERTEX, mappedAtCreation: true });
      const values = new Float32Array(buffer.getMappedRange());
      values.set(prepared.sources[0][channel]!);
      values.set(prepared.sources[1][channel]!, first * CHANNELS[channel]);
      buffer.unmap();
      buffers[channel] = buffer;
    }
    this.buffers = buffers;
    for (const buffer of Object.values(old ?? {})) buffer.destroy();
  }

  /** The result without the vertices that no triangle uses. */
  #collect(prepared: Prepared, from: Uint32Array, moved: Partial<Record<Channel, Float32Array>>): BooleanResult {
    const [first, second] = prepared.vertices;
    const numbers = new Uint32Array(this.vertexCount);
    const used = new Uint32Array(this.vertexCount);
    const indices = new Uint32Array(from.length);
    let count = 0;
    for (let i = 0; i < from.length; i++) {
      const v = from[i];
      if (!numbers[v]) {
        used[count] = v;
        numbers[v] = ++count;
      }
      indices[i] = numbers[v] - 1;
    }
    const gather = (channel: Channel) => {
      const size = CHANNELS[channel];
      const parts = [prepared.sources[0][channel]!, moved[channel] ?? prepared.sources[1][channel]!, this.#patch[channel]!];
      const out = new Float32Array(count * size);
      for (let i = 0; i < count; i++) {
        let v = used[i];
        const part = v < first ? 0 : v < first + second ? 1 : 2;
        if (part) v -= part === 1 ? first : first + second;
        for (let k = 0; k < size; k++) out[i * size + k] = parts[part][v * size + k];
      }
      return out;
    };
    const operands = new Uint16Array(from.length / 3);
    const materials = (this.#names ? this.#names.painted : prepared.sources.some((mesh) => mesh.materials)) ? new Uint32Array(operands.length) : undefined;
    for (const { start, count, operand, material } of this.groups) {
      operands.fill(operand, start / 3, (start + count) / 3);
      materials?.fill(material, start / 3, (start + count) / 3);
    }
    const mesh = Object.fromEntries(prepared.channels.map((channel) => [channel, gather(channel)])) as unknown as MeshData;
    return { ...mesh, indices, ...(materials && { materials }), operands };
  }
}

/** Compared by identity: nothing was worked into the mesh. */
const IDENTITY_KEY = splitScale(IDENTITY).baked;

function bits(word: number): number {
  word -= (word >>> 1) & 0x55555555;
  word = (word & 0x33333333) + ((word >>> 2) & 0x33333333);
  return Math.imul((word + (word >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

const determinant = (m: Numbers) =>
  m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);

function filled(device: GPUDevice, values: Float32Array, usage: number): GPUBuffer {
  const buffer = device.createBuffer({ size: values.byteLength, usage, mappedAtCreation: true });
  new Float32Array(buffer.getMappedRange()).set(values);
  buffer.unmap();
  return buffer;
}

function sourceTangents(from: Float32Array, m: Numbers, scale: number, side: number): Float32Array<ArrayBuffer> {
  const to = new Float32Array(from.length);
  for (let i = 0; i < from.length; i += 4) {
    for (let k = 0; k < 3; k++) to[i + k] = (m[k] * from[i] + m[4 + k] * from[i + 1] + m[8 + k] * from[i + 2]) / scale;
    to[i + 3] = from[i + 3] * side;
  }
  return to;
}

/** Both meshes with the same channels, because they share their buffers. */
function matched(first: MeshData, second: MeshData): [Source, Source] {
  const meshes = [first, second];
  const wants = (channel: Channel) => meshes.some((mesh) => mesh[channel]);
  return meshes.map((mesh) => {
    if (!(mesh?.positions instanceof Float32Array) || !(mesh.indices instanceof Uint32Array)) {
      throw new CraterError('A mesh needs positions as a Float32Array and indices as a Uint32Array');
    }
    if (!mesh.indices.length) throw new CraterError('A mesh has no triangles');
    const { positions, indices, normals, uvs, colors, materials } = mesh;
    const full = (normals ? { positions, indices, normals, uvs, colors, materials } : flat(mesh)) as Source;
    const count = full.positions.length / 3;
    if (wants('uvs')) full.uvs ??= new Float32Array(count * 2);
    if (wants('colors')) full.colors ??= new Float32Array(count * 4).fill(1);
    // A tangent cannot be made up.
    if (first.tangents && second.tangents && first.normals && second.normals) full.tangents = mesh.tangents;
    return full;
  }) as [Source, Source];
}

/** Every triangle with corners of its own, so that each can have its flat normal. */
function flat({ positions, indices, uvs, colors, materials }: MeshData): Source {
  const spread = (values: Float32Array, size: number) => {
    const out = new Float32Array(indices.length * size);
    indices.forEach((v, i) => out.set(values.subarray(v * size, (v + 1) * size), i * size));
    return out;
  };
  const p = spread(positions, 3);
  const normals = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 9) {
    const [x, y, z] = [p[i + 3] - p[i], p[i + 4] - p[i + 1], p[i + 5] - p[i + 2]];
    const [u, v, w] = [p[i + 6] - p[i], p[i + 7] - p[i + 1], p[i + 8] - p[i + 2]];
    const n = [y * w - z * v, z * u - x * w, x * v - y * u];
    const length = Math.hypot(...n) || 1;
    for (let k = 0; k < 9; k++) normals[i + k] = n[k % 3] / length;
  }
  return { positions: p, indices: indices.map((_, i) => i), normals, uvs: uvs && spread(uvs, 2), colors: colors && spread(colors, 4), materials };
}

/** The new triangles, ordered by mesh and material. */
function sorted(handle: MeshHandle, operands: Uint8Array): { mesh: MeshData; groups: GpuGroup[] } {
  const from = handle.indices();
  const materials = handle.materials();
  const indices = new Uint32Array(from.length);
  const order = Array.from(operands, (_, t) => t);
  if (materials) order.sort((s, t) => operands[s] - operands[t] || materials[s] - materials[t]);
  else order.sort((s, t) => operands[s] - operands[t]);
  const groups: GpuGroup[] = [];
  order.forEach((t, i) => {
    for (let k = 0; k < 3; k++) indices[i * 3 + k] = from[t * 3 + k];
    const [operand, material, last] = [operands[t] as 0 | 1, materials?.[t] ?? 0, groups.at(-1)];
    if (last?.operand === operand && last.material === material) last.count += 3;
    else groups.push({ start: i * 3, count: 3, operand, material });
  });
  const mesh: MeshData = { positions: handle.positions(), indices };
  const more = { normals: handle.normals(), tangents: handle.tangents(), uvs: handle.uvs(), colors: handle.colors() };
  for (const [name, values] of Object.entries(more)) if (values) Object.assign(mesh, { [name]: values });
  return { mesh, groups };
}
