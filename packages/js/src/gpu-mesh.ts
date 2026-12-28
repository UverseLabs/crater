/** The operations on one mesh, on the GPU. */
import type { GpuArrays, GpuMeshCache, GpuMeshEngine, Hits, MeshHandle, Nearest } from '../wasm-gpu/crater_js_gpu.js';
import { asCraterError, checkClosed, checkMesh, contourLayers, finishRepair, floats, layerPoints, meshReport, nearestPoints, rayHits, simplifyTarget, splitResult, take } from './decode.ts';
import { boxOf, pointsOf, uints } from './arguments.ts';
import { CraterError } from './types.ts';
import type {
  AlignOptions, Alignment, Contour, Curvature, DeformResult, Field, FieldOptions, MeshData, MeshReport, NearestPoints, NeighborLists, Numbers,
  OffsetResult, Plane, RayHits, RepairOptions, RepairResult, SimplifyOptions, SmoothOptions, SplitOptions, SplitResult, SubdivideOptions,
  SurfaceSamples, TriangleLabels,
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

const kinds = { f32: Float32Array, u32: Uint32Array, i32: Int32Array };
type Row = [name: string, kind: keyof typeof kinds, buffer: GPUBuffer, length: number];

/** A result in GPU memory. The buffers are storage and vertex buffers, and belong to you until you call `dispose`. */
export class GpuResult<T, B = ValuesOnGpu> {
  readonly buffers: B;
  /** How many numbers each buffer holds. */
  readonly lengths: { readonly [K in keyof B]: number };
  #host: Host;
  #owned: Owned<GpuArrays>;
  #arrays: Row[];
  #finish: (found: never) => T;

  /** @internal `finish` turns the arrays into what the CPU's function returns. */
  constructor(host: Host, found: GpuArrays, finish: (found: never) => T) {
    this.#host = host;
    this.#owned = new Owned(found, 'This result');
    this.#arrays = found.arrays() as Row[];
    this.#finish = finish;
    this.buffers = Object.fromEntries(this.#arrays.map(([name, , buffer]) => [name, buffer])) as B;
    this.lengths = Object.fromEntries(this.#arrays.map(([name, , , length]) => [name, length])) as { [K in keyof B]: number };
  }

  /** Copies the result back. It is what the function of the same name returns on the CPU. */
  read(): Promise<T> {
    return this.#host.queue(async () => {
      const found: Record<string, unknown> = { ...(this.#owned.value.fields() as object) };
      const { device } = this.#host;
      const size = this.#arrays.reduce((sum, [, , , length]) => sum + length * 4, 0);
      const copy = device.createBuffer({ size: Math.max(4, size), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      try {
        const encoder = device.createCommandEncoder();
        let at = 0;
        for (const [, , buffer, length] of this.#arrays) {
          if (length) encoder.copyBufferToBuffer(buffer, 0, copy, at, length * 4);
          at += length * 4;
        }
        device.queue.submit([encoder.finish()]);
        await copy.mapAsync(GPUMapMode.READ);
        const bytes = copy.getMappedRange();
        at = 0;
        for (const [name, kind, , length] of this.#arrays) {
          found[name] = new kinds[kind](bytes, at, length).slice();
          at += length * 4;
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
  }

  #run<T>(work: (engine: GpuMeshEngine, handle: MeshHandle, cache: GpuMeshCache) => Promise<T> | T): Promise<T> {
    return this.#host.queue((engine) => work(engine, this.#handle.value, this.#cache.value));
  }

  /** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. The hits stay on the GPU until you call `read`. */
  raycast(rays: Numbers, maxDistance = Infinity): Promise<GpuRayHits> {
    return this.#run((engine, handle, cache) => new GpuRayHits(this.#host, engine.raycast(handle, cache, floats(rays), maxDistance), rays.length / 6));
  }

  /** The nearest place on the surface for each point (x, y, z). They stay on the GPU until you call `read`. */
  closestPoints(points: Numbers): Promise<GpuNearestPoints> {
    return this.#run(async (engine, handle, cache) => new GpuNearestPoints(this.#host, await engine.closest(handle, cache, floats(points)), points.length / 3));
  }

  /** Which points (x, y, z) are inside the closed mesh. The answer stays on the GPU until you call `read`. */
  contains(points: Numbers): Promise<GpuInside> {
    return this.#run(async (engine, handle, cache) => new GpuInside(this.#host, await engine.contains(handle, cache, floats(points)), points.length / 3));
  }

  /** Whether the mesh is closed, its faults, size, area and volume. */
  inspect(): Promise<MeshReport> {
    return this.#run(async (engine, handle, cache) => meshReport(await engine.inspect(handle, cache)));
  }

  /** Fewer triangles for nearly the same shape. The GPU measures, the CPU puts the new triangles together. */
  simplify(options: SimplifyOptions): Promise<MeshData> {
    return this.#run(async (engine, handle, cache) => take(await engine.simplify(handle, cache, ...simplifyTarget(options))));
  }

  /** Joins loose triangles, removes duplicates, fills holes and turns every face outwards. The GPU finds the faults, the CPU mends them. */
  repair({ holes = 'all' }: RepairOptions = {}): Promise<RepairResult> {
    return this.#run(async (engine, handle) => finishRepair(await engine.repair(handle, holes !== 'none'), holes === 'all', (mesh) => this.#host.handle(mesh)));
  }

  /** Cuts the mesh in two along a plane. The GPU sorts the triangles, the CPU cuts those on the plane. */
  split(plane: Plane, { cap = true, capMaterial = 0 }: SplitOptions = {}): Promise<SplitResult> {
    return this.#run(async (engine, handle, cache) => {
      if (cap) checkClosed(handle, 'The mesh', 'cap: false');
      return splitResult(await engine.split(handle, cache, Float64Array.from(plane.point), Float64Array.from(plane.normal), cap, capMaterial));
    });
  }

  /** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
  slice(plane: Plane): Promise<Contour[]>;
  slice(planes: { points: Numbers[]; normal: Numbers }): Promise<Contour[][]>;
  slice(planes: Plane | { points: Numbers[]; normal: Numbers }): Promise<Contour[] | Contour[][]> {
    return this.#run(async (engine, handle, cache) => {
      const points = layerPoints('points' in planes ? planes.points : [planes.point]);
      const layers = contourLayers(await engine.slice(handle, cache, points, Float64Array.from(planes.normal)));
      return 'points' in planes ? layers : layers[0];
    });
  }

  // New meshes

  /** Takes noise and steps out of the surface. The new mesh stays on the GPU until you call `read`. */
  smooth({ iterations = 10, keepVolume = true }: SmoothOptions = {}): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#kept((engine, handle, cache) => engine.smooth(handle, cache, iterations, keepVolume), whole<MeshData>);
  }

  /** Only the triangles with these numbers. The new mesh stays on the GPU until you call `read`. */
  extract(triangles: Numbers): Promise<GpuResult<MeshData, MeshOnGpu>> {
    return this.#kept((engine, handle, cache) => engine.extract(handle, cache, uints(triangles)), whole<MeshData>);
  }

  /** More triangles, and a rounder shape. The GPU finds the new places, the CPU connects them. */
  subdivide({ levels = 1, smooth = true }: SubdivideOptions = {}): Promise<MeshData> {
    return this.#run((engine, handle) => engine.subdivide(handle, levels, smooth));
  }

  /** Moves the surface outwards, or inwards with a negative distance. The GPU looks for places where it then cuts itself, the CPU moves it. */
  offset(distance: number): Promise<OffsetResult> {
    return this.#run((engine, handle) => engine.offset(handle, distance));
  }

  /** Makes a closed plate out of an open surface. The GPU looks for places where it cuts itself, the CPU builds it. */
  thicken(thickness: number, side: 'both' | 'front' | 'back' = 'both'): Promise<OffsetResult> {
    return this.#run((engine, handle) => engine.thicken(handle, thickness, side));
  }

  /** Joins equal vertices, and removes flat and double triangles. Joining near ones exists on the CPU only. */
  weld(): Promise<MeshData> {
    return this.#run((engine, handle) => engine.weld(handle));
  }

  /** Turns all faces outwards. The GPU decides which, the CPU turns them. */
  orient(): Promise<MeshData & { flipped: number }> {
    return this.#run((engine, handle, cache) => engine.orient(handle, cache));
  }

  /** Moves some vertices to `targets` (x, y, z each); the surface follows smoothly. */
  deform(vertices: Numbers, targets: Numbers): Promise<DeformResult> {
    return this.#run((engine, handle, cache) => engine.deform(handle, cache, uints(vertices), floats(targets)));
  }

  /** One mesh for each connected part. The GPU finds the parts, the CPU takes them apart. */
  separate(): Promise<MeshData[]> {
    return this.#run((engine, handle, cache) => engine.separate(handle, cache));
  }

  // Knowledge about the mesh. It stays on the GPU until you call `read`.

  /** The connected part that each triangle belongs to. */
  components(): Promise<GpuResult<TriangleLabels, { labels: GPUBuffer }>> {
    return this.#kept((engine, handle, cache) => engine.components(handle, cache), whole<TriangleLabels>);
  }

  /** Divides the surface along edges that are sharper than `angle` degrees. */
  segment(angle = 30): Promise<GpuResult<TriangleLabels, { labels: GPUBuffer }>> {
    return this.#kept((engine, handle, cache) => engine.segment(handle, cache, angle), whole<TriangleLabels>);
  }

  /** How strongly the surface bends at each vertex. */
  curvature(): Promise<GpuResult<Curvature, { [K in keyof Curvature]: GPUBuffer }>> {
    return this.#kept((engine, handle, cache) => engine.curvature(handle, cache), whole<Curvature>);
  }

  /** The way along the surface from the nearest of the `sources` (vertices) to every vertex, up to a few percent too long. */
  geodesicDistances(sources: Numbers): Promise<GpuResult<Float32Array>> {
    return this.#kept((engine, handle, cache) => engine.geodesics(handle, cache, uints(sources)), onlyValues);
  }

  /** The edges that are sharper than `angle` degrees: x, y, z of both ends. */
  sharpEdges(angle = 30): Promise<GpuResult<Float32Array>> {
    return this.#kept((engine, handle, cache) => engine.sharpEdges(handle, cache, angle), onlyValues);
  }

  /** A smooth normal for every vertex: x, y, z. */
  vertexNormals(): Promise<GpuResult<Float32Array>> {
    return this.#kept((engine, handle, cache) => engine.vertexNormals(handle, cache), onlyValues);
  }

  /** The flat normal of every triangle: x, y, z. */
  faceNormals(): Promise<GpuResult<Float32Array>> {
    return this.#kept((engine, handle, cache) => engine.faceNormals(handle, cache), onlyValues);
  }

  /** Points spread evenly over the surface. The same `seed` gives the same points. */
  sampleSurface(count: number, seed = 0): Promise<GpuResult<SurfaceSamples, { [K in keyof SurfaceSamples]: GPUBuffer }>> {
    return this.#kept((engine, handle, cache) => engine.sample(handle, cache, count, seed), whole<SurfaceSamples>);
  }

  /** The distance from each point (x, y, z) to the closed mesh, negative inside. */
  signedDistances(points: Numbers): Promise<GpuResult<Float32Array>> {
    return this.#kept((engine, handle, cache) => engine.signedDistances(handle, cache, floats(points)), onlyValues);
  }

  /** The distance to the mesh on a grid around it. */
  distanceField({ size = [64, 64, 64], padding, signed = true }: FieldOptions = {}): Promise<GpuResult<Field>> {
    return this.#kept((engine, handle, cache) => {
      if (signed) checkClosed(handle, 'The mesh', 'signed: false');
      return engine.distanceField(handle, cache, uints(size), padding ?? boxOf({ positions: handle.positions(), indices: new Uint32Array() }) / 10, signed);
    }, whole<Field>);
  }

  /** The bytes of a binary PLY file. The GPU writes meshes that have only positions and indices, and the CPU all others. */
  ply(): Promise<Uint8Array> {
    return this.#run(async (engine, handle) => (await engine.ply(handle)) ?? handle.write('ply'));
  }

  /** The vertices near each vertex: within one or two edges (`rings`), or within a `distance`. */
  vertexNeighbors({ rings = 1, distance }: { rings?: 1 | 2; distance?: number } = {}): Promise<NeighborLists> {
    return this.#run((engine, handle) => engine.neighbors(handle, rings, distance));
  }

  /** The movement that lays points, or the vertices of a mesh, onto this mesh (ICP registration). */
  align(source: Numbers | MeshData, { method = 'planes', start = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], iterations = 50 }: AlignOptions = {}): Promise<Alignment> {
    return this.#run((engine, handle, cache) => engine.align(handle, cache, pointsOf(source), method, floats(start), iterations));
  }

  /** New positions for all vertices. For animated meshes: rays and nearest points then go on without preparing the mesh again. */
  moveVertices(positions: Numbers): Promise<void> {
    return this.#run((engine, handle, cache) => engine.moveVertices(handle, cache, floats(positions)));
  }

  #kept<T, B>(work: (engine: GpuMeshEngine, handle: MeshHandle, cache: GpuMeshCache) => Promise<GpuArrays>, finish: (found: never) => T): Promise<GpuResult<T, B>> {
    return this.#run(async (...own) => new GpuResult<T, B>(this.#host, await work(...own), finish));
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
