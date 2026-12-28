/** The operations on one mesh, on the GPU. */
import type { GpuArrays, GpuMeshCache, GpuMeshEngine, Hits, MeshHandle, Nearest } from '../wasm-gpu/crater_js_gpu.js';
import { asCraterError, checkClosed, checkDefects, checkMesh, contourLayers, finishRepair, floats, layerPoints, meshReport, nearestPoints, rayHits, simplifyTarget, splitResult, take } from './decode.ts';
import { alignment, boxOf, mending, pointsOf, signRule, uints } from './arguments.ts';
import { extras, none } from './settings.ts';
import { CraterError } from './types.ts';
import type {
  AlignOptions, Alignment, CheckOptions, ConnectOptions, Contour, Curvature, CurvatureOptions, DeformOptions, DeformResult, ExtractOptions, Field, FieldOptions,
  GeodesicOptions, MeshData, MeshReport, NearestPoints, NeighborLists, NeighborOptions, Numbers, OffsetOptions, OffsetResult, OrientOptions, PathOptions, Plane, RayHits,
  RepairOptions, RepairResult, SampleOptions, SegmentOptions, SheetOptions, SimplifyOptions, SliceOptions, SmoothOptions, SplitOptions, SplitResult, SubdivideOptions,
  SurfacePath, SurfaceSamples, ThickenOptions, TriangleLabels, WeldOptions,
} from './types.ts';

/** @internal What a `GpuMesh` needs from the `CraterGpu` that made it. */
export interface Host {
  readonly device: GPUDevice;
  /** One call at a time: they share buffers. */
  queue<T>(work: (engine: GpuMeshEngine) => Promise<T> | T): Promise<T>;
  handle(mesh: MeshData): MeshHandle;
  cache(): GpuMeshCache;
}

/** Frees what the garbage collector finds, for results nobody disposed. */
class Owned<T extends { free(): void }> {
  #value: T | undefined;
  #name: string;
  constructor(value: T, name: string) {
    this.#value = value;
    this.#name = name;
  }
  get value(): T {
    if (!this.#value) throw new CraterError(`${this.#name} was disposed`);
    return this.#value;
  }
  free() {
    this.#value?.free();
    this.#value = undefined;
  }
}

/** A mesh whose arrays are GPU buffers. The numbers are packed tightly, as in `MeshData`. */
export interface MeshOnGpu {
  positions: GPUBuffer;
  indices: GPUBuffer;
  normals?: GPUBuffer;
  tangents?: GPUBuffer;
  uvs?: GPUBuffer;
  colors?: GPUBuffer;
  /** Missing when the numbers never left the CPU; `read` has them. */
  materials?: GPUBuffer;
}

/** One list of numbers on the GPU. */
export interface ValuesOnGpu {
  values: GPUBuffer;
}

const kinds = { f32: Float32Array, u32: Uint32Array, i32: Int32Array, u8: Uint8Array };
/** Buffers and copies count in steps of four bytes. */
const bytesOf = (kind: keyof typeof kinds, length: number) => (kind === 'u8' ? Math.ceil(length / 4) * 4 : length * 4);
type Row = [name: string, kind: keyof typeof kinds, buffer: GPUBuffer, length: number];

/** @internal Named buffers and what stayed on the CPU. */
export type Found = Pick<GpuArrays, 'arrays' | 'fields' | 'free'>;

/** @internal Copies arrays that the CPU finished to the GPU. Names without an array are skipped. */
export function sent(device: GPUDevice, lists: Record<string, Float32Array | Uint32Array | Int32Array | Uint8Array | undefined>, fields: object = {}): Found {
  const rows: Row[] = [];
  for (const [name, values] of Object.entries(lists)) {
    if (!values) continue;
    const kind = (Object.keys(kinds) as (keyof typeof kinds)[]).find((kind) => values instanceof kinds[kind])!;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buffer = device.createBuffer({ size: Math.max(4, bytesOf(kind, values.length)), usage, mappedAtCreation: true });
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    buffer.unmap();
    rows.push([name, kind, buffer, values.length]);
  }
  return { arrays: () => rows, fields: () => fields, free: () => rows.forEach(([, , buffer]) => buffer.destroy()) };
}
const listsOf = ({ positions, normals, tangents, uvs, colors, materials, indices }: MeshData) => ({ positions, normals, tangents, uvs, colors, materials, indices });

/** A result in GPU memory. The buffers are storage and vertex buffers, and belong to you until you call `dispose`. */
export class GpuResult<T, B = ValuesOnGpu> {
  readonly buffers: B;
  /** How many numbers each buffer holds. */
  readonly lengths: { readonly [K in keyof B]: number };
  /** The CPU finished this result, and it was copied to the GPU. */
  readonly uploaded: boolean;
  #host: Host;
  #owned: Owned<Found>;
  #arrays: Row[];
  #finish: (found: never) => T | Promise<T>;

  /** @internal `finish` turns the arrays into what the CPU's function returns. */
  constructor(host: Host, found: Found, finish: (found: never) => T | Promise<T>, uploaded = false) {
    this.#host = host;
    this.uploaded = uploaded || !!(found.fields() as { uploaded?: boolean }).uploaded;
    this.#owned = new Owned(found, 'This result');
    this.#arrays = found.arrays() as Row[];
    this.#finish = finish;
    this.buffers = Object.fromEntries(this.#arrays.map(([name, , buffer]) => [name, buffer])) as B;
    this.lengths = Object.fromEntries(this.#arrays.map(([name, , , length]) => [name, length])) as { [K in keyof B]: number };
  }

  /** Copies the result back. It is what the function of the same name returns on the CPU. */
  read(): Promise<T> {
    return this.#host.queue(async () => {
      const { uploaded: _, ...fields } = this.#owned.value.fields() as Record<string, unknown>;
      const found = fields;
      const { device } = this.#host;
      const size = this.#arrays.reduce((sum, [, kind, , length]) => sum + bytesOf(kind, length), 0);
      const copy = device.createBuffer({ size: Math.max(4, size), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      try {
        const encoder = device.createCommandEncoder();
        let at = 0;
        for (const [, kind, buffer, length] of this.#arrays) {
          if (length) encoder.copyBufferToBuffer(buffer, 0, copy, at, bytesOf(kind, length));
          at += bytesOf(kind, length);
        }
        device.queue.submit([encoder.finish()]);
        await copy.mapAsync(GPUMapMode.READ);
        const bytes = copy.getMappedRange();
        at = 0;
        for (const [name, kind, , length] of this.#arrays) {
          found[name] = new kinds[kind](bytes, at, length).slice();
          at += bytesOf(kind, length);
        }
      } finally {
        copy.destroy();
      }
      return this.#finish(found as never);
    });
  }

  /** Frees the GPU memory. */
  dispose(): void {
    void this.#host.queue(() => this.#owned.free());
  }
}

/** @internal */
export const whole = <T>(found: T): T => found;
/** @internal */
export const onlyValues = ({ values }: { values: Float32Array }): Float32Array => values;

/** Ray hits in GPU memory. */
export class GpuRayHits {
  /** x, y, z of the hit and the distance, as 32-bit floats per ray. The distance is negative for a miss. */
  readonly hits: GPUBuffer;
  /** The triangle per ray as a 32-bit unsigned number, 4294967295 for a miss. */
  readonly triangles: GPUBuffer;
  #host: Host;
  #owned: Owned<Hits>;

  /** @internal */
  constructor(host: Host, found: Hits, readonly count: number) {
    this.#host = host;
    this.#owned = new Owned(found, 'These hits');
    this.hits = found.rows();
    this.triangles = found.triangles();
  }

  /** Copies the hits back, with the normals. */
  read(): Promise<RayHits> {
    return this.#host.queue(async () => rayHits(await this.#owned.value.read()));
  }

  /** Frees the GPU memory. */
  dispose(): void {
    void this.#host.queue(() => this.#owned.free());
  }
}

/** Nearest places in GPU memory. */
export class GpuNearestPoints {
  /** x, y, z of the nearest place and the squared distance, as 32-bit floats per point. */
  readonly points: GPUBuffer;
  #host: Host;
  #owned: Owned<Nearest>;

  /** @internal */
  constructor(host: Host, found: Nearest, readonly count: number) {
    this.#host = host;
    this.#owned = new Owned(found, 'These points');
    this.points = found.buffer();
  }

  /** Copies the places back, with the triangles. */
  read(): Promise<NearestPoints> {
    return this.#host.queue(async () => nearestPoints(await this.#owned.value.read()));
  }

  /** Frees the GPU memory. */
  dispose(): void {
    void this.#host.queue(() => this.#owned.free());
  }
}

/** Which points are inside, in GPU memory. */
export class GpuInside {
  /**
   * x, y, z of the nearest place and the squared distance, as 32-bit floats
   * per point. The sign bit of the distance is set for points inside. A few
   * points right at the surface can need the CPU to decide; `read` does that.
   */
  readonly points: GPUBuffer;
  #host: Host;
  #owned: Owned<Nearest>;

  /** @internal */
  constructor(host: Host, found: Nearest, readonly count: number) {
    this.#host = host;
    this.#owned = new Owned(found, 'This result');
    this.points = found.buffer();
  }

  /** 1 for each point inside, 0 for the others. */
  read(): Promise<Uint8Array> {
    return this.#host.queue(() => this.#owned.value.inside());
  }

  /** Frees the GPU memory. */
  dispose(): void {
    void this.#host.queue(() => this.#owned.free());
  }
}

/**
 * A mesh in GPU memory. What an operation needs is prepared the first time
 * and used again after that.
 */
export class GpuMesh {
  #host: Host;
  #handle: Owned<MeshHandle>;
  #cache: Owned<GpuMeshCache>;
  /** The operations whose plain form returns arrays, with results that stay on the GPU. */
  readonly resident: GpuMeshResident;

  /** @internal */
  constructor(host: Host, mesh: MeshData) {
    checkMesh(mesh);
    this.#host = host;
    try {
      this.#handle = new Owned(host.handle(mesh), 'This mesh');
    } catch (error) {
      throw asCraterError(error);
    }
    this.#cache = new Owned(host.cache(), 'This mesh');
    this.resident = new GpuMeshResident(host, this, (options, work) => this.#run(options, work));
  }

  #run<T>(options: CheckOptions | undefined, work: (engine: GpuMeshEngine, handle: MeshHandle, cache: GpuMeshCache) => Promise<T> | T): Promise<T> {
    return this.#host.queue((engine) => {
      checkDefects(this.#handle.value, options);
      return work(engine, this.#handle.value, this.#cache.value);
    });
  }

  /** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. The hits stay on the GPU until you call `read`. */
  async raycast(rays: Numbers, maxDistance = Infinity, options?: CheckOptions): Promise<GpuRayHits> {
    return this.#run(plainly('raycast', options), (engine, handle, cache) => new GpuRayHits(this.#host, engine.raycast(handle, cache, floats(rays), maxDistance), rays.length / 6));
  }

  /** The nearest place on the surface for each point (x, y, z). They stay on the GPU until you call `read`. */
  async closestPoints(points: Numbers, options?: CheckOptions): Promise<GpuNearestPoints> {
    return this.#run(plainly('closestPoints', options), async (engine, handle, cache) => new GpuNearestPoints(this.#host, await engine.closest(handle, cache, floats(points)), points.length / 3));
  }

  /** Which points (x, y, z) are inside the closed mesh. The answer stays on the GPU until you call `read`. */
  contains(points: Numbers, options?: SheetOptions): Promise<GpuInside> {
    return this.#run(options, async (engine, handle, cache) => new GpuInside(this.#host, await engine.contains(handle, cache, floats(points), extras('contains', options)), points.length / 3));
  }

  /** Whether the mesh is closed, its faults, size, area and volume. */
  inspect(): Promise<MeshReport> {
    return this.#run(undefined, async (engine, handle, cache) => meshReport(await engine.inspect(handle, cache)));
  }

  /** Fewer triangles for nearly the same shape. The GPU measures, the CPU puts the new triangles together. `keepBorders`, `keepSeams`, `maxError`, `maxTurn` and `fast` exist on the CPU only. */
  simplify({ ratio, triangles, ...rest }: SimplifyOptions): Promise<MeshData> {
    return this.#run(rest, async (engine, handle, cache) => take(await engine.simplify(handle, cache, ...simplifyTarget({ ratio, triangles }), extras('simplify', rest))));
  }

  /** Joins loose triangles, removes duplicates, fills holes and turns every face outwards. The GPU finds the faults, the CPU mends them. */
  async repair(options?: RepairOptions): Promise<RepairResult> {
    const { all, fill, stitch, settings } = mending(options);
    return this.#run(options, async (engine, handle) => finishRepair(await engine.repair(handle, fill, stitch, settings), all, (mesh) => this.#host.handle(mesh)));
  }

  /** Cuts the mesh in two along a plane. The GPU sorts the triangles, the CPU cuts those on the plane. */
  split(plane: Plane, { cap = true, capMaterial = 0, ...rest }: SplitOptions = {}): Promise<SplitResult> {
    return this.#run(rest, async (engine, handle, cache) => {
      if (cap) checkClosed(handle, 'The mesh', 'cap: false');
      return splitResult(await engine.split(handle, cache, Float64Array.from(plane.point), Float64Array.from(plane.normal), cap, capMaterial, extras('split', rest)));
    });
  }

  /** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
  slice(plane: Plane, options?: SliceOptions): Promise<Contour[]>;
  slice(planes: { points: Numbers[]; normal: Numbers }, options?: SliceOptions): Promise<Contour[][]>;
  slice(planes: Plane | { points: Numbers[]; normal: Numbers }, options?: SliceOptions): Promise<Contour[] | Contour[][]> {
    return this.#run(options, async (engine, handle, cache) => {
      const points = layerPoints('points' in planes ? planes.points : [planes.point]);
      const layers = contourLayers(await engine.slice(handle, cache, points, Float64Array.from(planes.normal), extras('slice', options)));
      return 'points' in planes ? layers : layers[0];
    });
  }

  // New meshes

  /** Takes noise and steps out of the surface. The new mesh stays on the GPU until you call `read`. */
  smooth({ iterations = 10, keepVolume = true, ...rest }: SmoothOptions = {}): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#kept(rest, (engine, handle, cache) => engine.smooth(handle, cache, iterations, keepVolume, extras('smooth', rest)), whole<MeshData>);
  }

  /** Only the triangles with these numbers. The new mesh stays on the GPU until you call `read`. */
  extract(triangles: Numbers, options?: ExtractOptions): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#kept(options, (engine, handle, cache) => engine.extract(handle, cache, uints(triangles), extras('extract', options)), whole<MeshData>);
  }

  /** More triangles, and a rounder shape. The GPU finds the new places, the CPU connects them. */
  subdivide({ levels = 1, smooth = true, ...rest }: SubdivideOptions = {}): Promise<MeshData> {
    return this.#run(rest, (engine, handle) => engine.subdivide(handle, levels, smooth, extras('subdivide', rest)));
  }

  /** Moves the surface outwards, or inwards with a negative distance. The GPU looks for places where it then cuts itself, the CPU moves it. */
  offset(distance: number, options?: OffsetOptions): Promise<OffsetResult> {
    return this.#run(options, (engine, handle) => engine.offset(handle, distance, extras('offset', options)));
  }

  /** Makes a closed plate out of an open surface. The GPU looks for places where it cuts itself, the CPU builds it. */
  thicken(thickness: number, side: 'both' | 'front' | 'back' = 'both', options?: ThickenOptions): Promise<OffsetResult> {
    return this.#run(options, (engine, handle) => engine.thicken(handle, thickness, side, extras('thicken', options)));
  }

  /** Joins equal vertices, and removes flat and double triangles. Joining near ones exists on the CPU only. */
  weld(options?: WeldOptions): Promise<MeshData> {
    return this.#run(options, (engine, handle) => engine.weld(handle, extras('weld', options)));
  }

  /** Turns all faces outwards. The GPU decides which, the CPU turns them. */
  orient(options?: OrientOptions): Promise<MeshData & { flipped: number }> {
    return this.#run(options, (engine, handle, cache) => engine.orient(handle, cache, extras('orient', options)));
  }

  /** Moves some vertices to `targets` (x, y, z each); the surface follows smoothly. */
  deform(vertices: Numbers, targets: Numbers, options?: DeformOptions): Promise<DeformResult> {
    return this.#run(options, (engine, handle, cache) => engine.deform(handle, cache, uints(vertices), floats(targets), extras('deform', options)));
  }

  /** One mesh for each connected part. The GPU finds the parts, the CPU takes them apart. */
  separate(options?: ConnectOptions): Promise<MeshData[]> {
    return this.#run(options, (engine, handle, cache) => engine.separate(handle, cache, extras('separate', options)));
  }

  // Knowledge about the mesh. It stays on the GPU until you call `read`.

  /** The connected part that each triangle belongs to. */
  components(options?: ConnectOptions): Promise<GpuResult<TriangleLabels, { labels: GPUBuffer }>> {
    return this.#kept(options, (engine, handle, cache) => engine.components(handle, cache, extras('components', options)), whole<TriangleLabels>);
  }

  /** Divides the surface along edges that are sharper than an angle in degrees, and where the options say. */
  segment(options: number | SegmentOptions = {}): Promise<GpuResult<TriangleLabels, { labels: GPUBuffer }>> {
    const { angle = 30, ...rest } = typeof options === 'number' ? { angle: options } : options;
    return this.#kept(rest, (engine, handle, cache) => engine.segment(handle, cache, angle, extras('segment', rest)), whole<TriangleLabels>);
  }

  /** Regions that grow from start triangles. The answer comes back to ordinary memory at once. */
  segmentFrom(triangles: Numbers, { labels, angle = 30, rest = false, ...options }: SegmentOptions & { labels?: Numbers; rest?: boolean } = {}): Promise<TriangleLabels> {
    return this.#run(options, (engine, handle, cache) => engine.segmentFrom(handle, cache, uints(triangles), uints(labels ?? Array.from(triangles, (_, i) => i)), angle, rest, extras('segmentFrom', options)));
  }

  /** How strongly the surface bends at each vertex. */
  curvature(options?: CurvatureOptions): Promise<GpuResult<Curvature, { [K in Exclude<keyof Curvature, 'kinds' | 'shapeIndex' | 'curvedness'>]: GPUBuffer }>> {
    return this.#kept(options, (engine, handle, cache) => engine.curvature(handle, cache, extras('curvature', options)), whole<Curvature>);
  }

  /** The way along the surface from the nearest of the `sources` (vertices) to every vertex, up to a few percent too long. */
  geodesicDistances(sources: Numbers, rest?: GeodesicOptions): Promise<GpuResult<Float32Array>> {
    return this.#kept(rest, (engine, handle, cache) => engine.geodesics(handle, cache, uints(sources), extras('geodesicDistances', rough(rest))), onlyValues);
  }

  /** The way along the surface between two vertices: x, y, z per point, up to a few percent longer than the shortest. `null` when they are not connected. The GPU measures, the CPU walks back. */
  geodesicPath(from: number, to: number, options: PathOptions & { details: true }): Promise<SurfacePath | null>;
  geodesicPath(from: number, to: number, options?: PathOptions & { details?: false }): Promise<Float64Array | null>;
  geodesicPath(from: number, to: number, options?: PathOptions): Promise<SurfacePath | Float64Array | null>;
  geodesicPath(from: number, to: number, { details = false, ...rest }: PathOptions = {}): Promise<SurfacePath | Float64Array | null> {
    return this.#run(rest, async (engine, handle, cache) => {
      const path: SurfacePath | null = await engine.geodesicPath(handle, cache, from, to, extras('geodesicPath', rough(rest)));
      return details ? path : (path?.points ?? null);
    });
  }

  /** For every vertex the nearest of the `sources` (vertices) along the surface, as its place in the list. -1 where none can be reached. */
  nearestSources(sources: Numbers, options?: GeodesicOptions): Promise<Int32Array> {
    return this.#run(options, (engine, handle, cache) => engine.nearestSources(handle, cache, uints(sources), extras('nearestSources', rough(options))));
  }

  /** The rims of holes and of open surfaces, in the direction of the triangles along them. The GPU finds the edges, the CPU joins them. */
  async openEdges(options?: CheckOptions): Promise<Contour[]> {
    return this.#run(plainly('openEdges', options), async (engine, handle) => contourLayers(await engine.openEdges(handle))[0]);
  }

  /** Every edge once: x, y, z of both ends. */
  async edges(options?: CheckOptions): Promise<Float32Array> {
    return this.#run(plainly('edges', options), (engine, handle) => engine.edges(handle));
  }

  /** The three neighbours of every triangle, across its first, second and third edge. -1 where there is none or more than one. */
  async triangleNeighbors(options?: CheckOptions): Promise<Int32Array> {
    return this.#run(plainly('triangleNeighbors', options), (engine, handle) => engine.triangleNeighbors(handle));
  }

  /** The edges that are sharper than `angle` degrees: x, y, z of both ends. */
  async sharpEdges(angle = 30, options?: CheckOptions): Promise<GpuResult<Float32Array>> {
    return this.#kept(plainly('sharpEdges', options), (engine, handle, cache) => engine.sharpEdges(handle, cache, angle), onlyValues);
  }

  /** A smooth normal for every vertex: x, y, z. */
  vertexNormals(options?: CheckOptions & { weights?: 'area' | 'angle' | 'equal' }): Promise<GpuResult<Float32Array>> {
    return this.#kept(options, (engine, handle, cache) => engine.vertexNormals(handle, cache, extras('vertexNormals', options)), onlyValues);
  }

  /** The flat normal of every triangle: x, y, z. */
  async faceNormals(options?: CheckOptions): Promise<GpuResult<Float32Array>> {
    return this.#kept(plainly('faceNormals', options), (engine, handle, cache) => engine.faceNormals(handle, cache), onlyValues);
  }

  /** Points spread evenly over the surface. The same `seed` gives the same points. */
  sampleSurface(count: number, seed = 0, options?: SampleOptions): Promise<GpuResult<SurfaceSamples, { [K in keyof SurfaceSamples]: GPUBuffer }>> {
    return this.#kept(options, (engine, handle, cache) => engine.sample(handle, cache, count, seed, extras('sampleSurface', options)), whole<SurfaceSamples>);
  }

  /** The distance from each point (x, y, z) to the closed mesh, negative inside. */
  signedDistances(points: Numbers, options?: SheetOptions): Promise<GpuResult<Float32Array>> {
    return this.#kept(options, (engine, handle, cache) => engine.signedDistances(handle, cache, floats(points), extras('signedDistances', options)), onlyValues);
  }

  /** The distance to the mesh on a grid around it. */
  distanceField({ size = [64, 64, 64], padding, signed = true, ...rest }: FieldOptions = {}): Promise<GpuResult<Field, ValuesOnGpu & { triangles?: GPUBuffer }>> {
    return this.#kept(rest, (engine, handle, cache) => {
      if (signed && signed !== 'sheet') checkClosed(handle, 'The mesh', 'signed: false');
      return engine.distanceField(handle, cache, uints(size), padding ?? boxOf({ positions: handle.positions(), indices: new Uint32Array() }) / 10, signRule(signed), extras('distanceField', rest));
    }, whole<Field>);
  }

  /** The bytes of a binary PLY file. The GPU writes meshes that have only positions and indices, and the CPU all others. */
  async ply(options?: CheckOptions): Promise<Uint8Array> {
    return this.#run(plainly('ply', options), async (engine, handle) => (await engine.ply(handle)) ?? handle.write('ply'));
  }

  /** The vertices near each vertex: within one or two edges (`rings`), or within a `distance`. */
  vertexNeighbors({ rings = 1, distance, only, ...rest }: NeighborOptions = {}): Promise<NeighborLists> {
    if (only) return Promise.reject(new CraterError('`only` exists on the CPU only'));
    return this.#run(rest, (engine, handle) => engine.neighbors(handle, rings, distance, extras('vertexNeighbors', rest)));
  }

  /** The movement that lays points, or the vertices of a mesh, onto this mesh (ICP registration). */
  align(source: Numbers | MeshData, options?: AlignOptions): Promise<Alignment> {
    return this.#run(options, (engine, handle, cache) => engine.align(handle, cache, pointsOf(source), ...alignment(options)));
  }

  /** New positions for all vertices. For animated meshes: rays and nearest points then go on without preparing the mesh again. */
  moveVertices(positions: Numbers): Promise<void> {
    return this.#run(undefined, (engine, handle, cache) => engine.moveVertices(handle, cache, floats(positions)));
  }

  #kept<T, B>(options: CheckOptions | undefined, work: (engine: GpuMeshEngine, handle: MeshHandle, cache: GpuMeshCache) => Promise<GpuArrays>, finish: (found: never) => T): Promise<GpuResult<T, B>> {
    return this.#run(options, async (...own) => new GpuResult<T, B>(this.#host, await work(...own), finish));
  }

  /** Frees the memory. Results that you still hold stay valid. */
  dispose(): void {
    // An operation that is running still uses the mesh.
    void this.#host.queue(() => {
      this.#handle.free();
      this.#cache.free();
    });
  }
}

/** The GPU measures along the edges and across triangles, and never exactly. */
function rough({ exact, ...rest }: GeodesicOptions = {}): GeodesicOptions {
  if (exact) throw new CraterError('`exact` exists on the CPU only');
  return rest;
}

/** For operations without settings of their own. */
function plainly(operation: string, options: CheckOptions | undefined): CheckOptions | undefined {
  none(operation, options);
  return options;
}

type Run = <T>(options: CheckOptions | undefined, work: (engine: GpuMeshEngine, handle: MeshHandle, cache: GpuMeshCache) => Promise<T> | T) => Promise<T>;
type OneMesh<T = MeshData> = GpuResult<T, MeshOnGpu>;

/**
 * Results that stay on the GPU, ready to draw or for shaders of your own.
 * Where the engine has a form that never leaves the GPU, it is used. Where it
 * has none for a mesh or a setting, the CPU finishes the result and `uploaded`
 * is true. `read` always gives what the plain form of the operation returns.
 */
export class GpuMeshResident {
  #host: Host;
  #mesh: GpuMesh;
  #run: Run;

  /** @internal */
  constructor(host: Host, mesh: GpuMesh, run: Run) {
    this.#host = host;
    this.#mesh = mesh;
    this.#run = run;
  }

  /** Stays on the GPU for meshes that have only positions and indices. With normals or other channels, `uploaded` is true. */
  async simplify(options: SimplifyOptions): Promise<OneMesh> {
    const { ratio, triangles, ...rest } = options;
    return this.#either(options, (engine, handle, cache) => engine.simplifyOnGpu(handle, cache, ...simplifyTarget({ ratio, triangles }), extras('simplify', rest)), whole<MeshData>, () => this.#mesh.simplify(options));
  }

  /** The engine mends on the CPU, so `uploaded` is always true. */
  async repair(options?: RepairOptions): Promise<OneMesh<RepairResult>> {
    const { mesh, ...counts } = await this.#mesh.repair(options);
    return this.#sent(listsOf(mesh), (mesh: MeshData) => ({ mesh, ...counts }));
  }

  /** Stays on the GPU with `cap: false`, for meshes that have only positions and indices. Otherwise `uploaded` is true. */
  async split(plane: Plane, options: SplitOptions = {}): Promise<{ front: OneMesh | null; back: OneMesh | null }> {
    const { cap = true, capMaterial, ...rest } = options;
    if (!cap) {
      const sides = await this.#run(options, (engine, handle, cache) => engine.splitOnGpu(handle, cache, Float64Array.from(plane.point), Float64Array.from(plane.normal), extras('split', rest)));
      if (sides) {
        const [front, back] = [sides.front(), sides.back()].map((side) => side ? new GpuResult<MeshData, MeshOnGpu>(this.#host, side, whole) : null);
        sides.free();
        return { front, back };
      }
    }
    const { front, back } = await this.#mesh.split(plane, options);
    const side = async (mesh: MeshData | null) => mesh && this.#sent<MeshData, MeshOnGpu>(listsOf(mesh), whole);
    return { front: await side(front), back: await side(back) };
  }

  /** Lines for `LineSegments`: both ends of each piece. The CPU joins them, so `uploaded` is always true. */
  slice(plane: Plane, options?: SliceOptions): Promise<GpuResult<Contour[]>>;
  slice(planes: { points: Numbers[]; normal: Numbers }, options?: SliceOptions): Promise<GpuResult<Contour[][]>>;
  async slice(planes: object, options?: SliceOptions): Promise<GpuResult<Contour[] | Contour[][]>> {
    const contours: Contour[] | Contour[][] = await this.#mesh.slice(planes as Plane, options);
    return this.#sent({ values: pieces(contours.flat()) }, () => structuredClone(contours));
  }

  subdivide(options: SubdivideOptions = {}): Promise<OneMesh> {
    const { levels = 1, smooth = true, ...rest } = options;
    return this.#either(options, (engine, handle) => engine.subdivideOnGpu(handle, levels, smooth, extras('subdivide', rest)), whole<MeshData>, () => this.#mesh.subdivide(options));
  }

  /** `uploaded` is true where the GPU could not rule out that the result cuts itself. */
  offset(distance: number, options?: OffsetOptions): Promise<OneMesh<OffsetResult>> {
    return this.#either(options, (engine, handle, cache) => engine.offsetOnGpu(handle, cache, distance, extras('offset', options)), whole<OffsetResult>, () => this.#mesh.offset(distance, options), ({ crossings, crossingKinds }) => ({ crossings, crossingKinds }));
  }

  /** The CPU builds the plate, so `uploaded` is always true. */
  async thicken(thickness: number, side?: 'both' | 'front' | 'back', options?: ThickenOptions): Promise<OneMesh<OffsetResult>> {
    const plate = await this.#mesh.thicken(thickness, side, options);
    return this.#sent(listsOf(plate), whole<OffsetResult>, { crossings: plate.crossings, crossingKinds: plate.crossingKinds });
  }

  weld(options?: WeldOptions): Promise<OneMesh> {
    return this.#kept(options, (engine, handle) => engine.weldOnGpu(handle, extras('weld', options)), whole<MeshData>);
  }

  orient(options?: OrientOptions): Promise<OneMesh<MeshData & { flipped: number }>> {
    return this.#kept(options, (engine, handle, cache) => engine.orientOnGpu(handle, cache, extras('orient', options)), whole<MeshData & { flipped: number }>);
  }

  /** Small meshes are solved on the CPU. `uploaded` is true then. */
  deform(vertices: Numbers, targets: Numbers, options?: DeformOptions): Promise<OneMesh<DeformResult>> {
    return this.#kept(options, (engine, handle, cache) => engine.deformOnGpu(handle, cache, uints(vertices), floats(targets), extras('deform', options)), whole<DeformResult>);
  }

  separate(options?: ConnectOptions): Promise<OneMesh[]> {
    return this.#run(options, async (engine, handle, cache) => (await engine.separateOnGpu(handle, cache, extras('separate', options))).map((part) => new GpuResult(this.#host, part, whole<MeshData>)));
  }

  /** `values` holds the area and the volume, each as two numbers to add up, for more digits than one has. */
  inspect(): Promise<GpuResult<MeshReport>> {
    return this.#kept(undefined, (engine, handle, cache) => engine.inspectOnGpu(handle, cache), ({ numbers }: { numbers: Float64Array }) => meshReport(numbers));
  }

  /** With `rest`, `uploaded` is true. */
  segmentFrom(triangles: Numbers, options: SegmentOptions & { labels?: Numbers; rest?: boolean } = {}): Promise<GpuResult<TriangleLabels, { labels: GPUBuffer }>> {
    const { labels, angle = 30, rest = false, ...more } = options;
    const numbers = uints(labels ?? Array.from(triangles, (_, i) => i));
    return this.#either(
      options,
      (engine, handle, cache) => engine.segmentFromOnGpu(handle, cache, uints(triangles), numbers, angle, rest, extras('segmentFrom', more)),
      whole<TriangleLabels>,
      () => this.#mesh.segmentFrom(triangles, options),
      ({ count }) => ({ count }),
      ({ labels }) => ({ labels }),
    );
  }

  nearestSources(sources: Numbers, options?: GeodesicOptions): Promise<GpuResult<Int32Array>> {
    return this.#kept(options, (engine, handle, cache) => engine.nearestSourcesOnGpu(handle, cache, uints(sources), extras('nearestSources', rough(options))), ({ values }: { values: Int32Array }) => values);
  }

  /** x, y, z per point. The CPU walks back, so `uploaded` is always true. */
  geodesicPath(from: number, to: number, options: PathOptions & { details: true }): Promise<GpuResult<SurfacePath, { points: GPUBuffer }> | null>;
  geodesicPath(from: number, to: number, options?: PathOptions & { details?: false }): Promise<GpuResult<Float64Array, { points: GPUBuffer }> | null>;
  async geodesicPath(from: number, to: number, options?: PathOptions): Promise<GpuResult<SurfacePath | Float64Array, { points: GPUBuffer }> | null> {
    const path = await this.#mesh.geodesicPath(from, to, options);
    return path && this.#sent({ points: Float32Array.from('points' in path ? path.points : path) }, () => structuredClone(path));
  }

  /** Lines for `LineSegments`: both ends of each piece. The CPU joins the edges, so `uploaded` is always true. */
  async openEdges(options?: CheckOptions): Promise<GpuResult<Contour[]>> {
    const contours = await this.#mesh.openEdges(options);
    return this.#sent({ values: pieces(contours) }, () => structuredClone(contours));
  }

  async edges(options?: CheckOptions): Promise<GpuResult<Float32Array>> {
    return this.#kept(plainly('edges', options), (engine, handle) => engine.edgesOnGpu(handle), onlyValues);
  }

  async triangleNeighbors(options?: CheckOptions): Promise<GpuResult<Int32Array>> {
    return this.#kept(plainly('triangleNeighbors', options), (engine, handle) => engine.triangleNeighborsOnGpu(handle), ({ values }: { values: Int32Array }) => values);
  }

  /** Two `rings` of a mesh without repeated vertices stay on the GPU. Otherwise `uploaded` is true. */
  async vertexNeighbors(options: NeighborOptions = {}): Promise<GpuResult<NeighborLists, { offsets: GPUBuffer; vertices: GPUBuffer }>> {
    const two = options.rings === 2 && Object.entries(options).every(([name, value]) => ['rings', 'reject', 'creaseAngle'].includes(name) || !value);
    return this.#either(options, async (engine, handle) => (two ? engine.neighborsOnGpu(handle) : undefined), withHops, () => this.#mesh.vertexNeighbors(options), ({ hops }) => ({ hops }), ({ offsets, vertices }) => ({ offsets, vertices }));
  }

  /** `matrix` has 16 numbers, column after column, ready for a uniform. */
  align(source: Numbers | MeshData, options?: AlignOptions): Promise<GpuResult<Alignment, { matrix: GPUBuffer }>> {
    return this.#kept(options, (engine, handle, cache) => engine.alignOnGpu(handle, cache, pointsOf(source), ...alignment(options)), whole<Alignment>);
  }

  /** The file. It stays on the GPU for meshes that have only positions and indices. */
  ply(options?: CheckOptions): Promise<GpuResult<Uint8Array, { bytes: GPUBuffer }>> {
    return this.#either(options, (engine, handle) => engine.plyOnGpu(handle), ({ bytes }: { bytes: Uint8Array }) => bytes, () => this.#mesh.ply(options), () => ({}), (bytes) => ({ bytes }));
  }

  #kept<T, B, F>(options: CheckOptions | undefined, work: (engine: GpuMeshEngine, handle: MeshHandle, cache: GpuMeshCache) => Promise<GpuArrays>, finish: (found: F) => T): Promise<GpuResult<T, B>> {
    return this.#run(options, async (...own) => new GpuResult<T, B>(this.#host, await work(...own), finish as (found: never) => T));
  }

  /** What the engine has on the GPU, or else the plain result, uploaded. */
  async #either<T, B, F>(
    options: CheckOptions | undefined,
    work: (engine: GpuMeshEngine, handle: MeshHandle, cache: GpuMeshCache) => Promise<GpuArrays | undefined>,
    finish: (found: F) => T,
    plain: () => Promise<T>,
    fields: (result: T) => object = () => ({}),
    lists: (result: T) => Parameters<typeof sent>[1] = (result) => listsOf(result as MeshData),
  ): Promise<GpuResult<T, B>> {
    const found = await this.#run(options, work);
    if (found) return new GpuResult<T, B>(this.#host, found, finish as (found: never) => T);
    const result = await plain();
    return this.#sent(lists(result), finish, fields(result));
  }

  #sent<T, B = ValuesOnGpu, F = never>(lists: Parameters<typeof sent>[1], finish: (found: F) => T, fields?: object): Promise<GpuResult<T, B>> {
    return this.#host.queue(() => new GpuResult<T, B>(this.#host, sent(this.#host.device, lists, fields), finish as (found: never) => T, true));
  }
}

/** Two rings from the GPU, with the numbers of edges as the CPU returns them. */
function withHops({ ring, ringSizes, ...found }: NeighborLists & { ring?: Uint32Array; ringSizes?: Uint32Array }): NeighborLists {
  if (!ring || !ringSizes) return found;
  const hops = new Uint32Array(found.vertices.length).fill(2);
  let at = 0;
  ringSizes.forEach((size, v) => {
    const next = new Set(ring.subarray(at, (at += size)));
    for (let i = found.offsets[v]; i < found.offsets[v + 1]; i++) if (next.has(found.vertices[i])) hops[i] = 1;
  });
  return { offsets: found.offsets, vertices: found.vertices, hops };
}

/** Every piece of the lines with both of its ends. */
function pieces(contours: Contour[]): Float32Array {
  const out: number[] = [];
  for (const { points, closed } of contours) {
    const count = points.length / 3;
    for (let i = 0; i + (closed ? 0 : 1) < count; i++) for (const v of [i, (i + 1) % count]) out.push(points[v * 3], points[v * 3 + 1], points[v * 3 + 2]);
  }
  return Float32Array.from(out);
}
