/** The operations on one mesh, on the GPU. */
import type { GpuMeshCache, GpuMeshEngine, Hits, MeshHandle, Nearest } from '../wasm-gpu/crater_js_gpu.js';
import { asCraterError, checkClosed, checkMesh, contourLayers, finishRepair, floats, layerPoints, meshReport, nearestPoints, rayHits, simplifyTarget, splitResult, take } from './decode.ts';
import { CraterError, type Contour, type MeshData, type MeshReport, type NearestPoints, type Numbers, type Plane, type RayHits, type RepairOptions, type RepairResult, type SimplifyOptions, type SplitOptions, type SplitResult } from './types.ts';

/** @internal What a `GpuMesh` needs from the `CraterGpu` that made it. */
export interface Host {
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

  /** Frees the memory. Results that you still hold stay valid. */
  dispose(): void {
    // An operation that is running still uses the mesh.
    void this.#host.queue(() => {
      this.#handle.free();
      this.#cache.free();
    });
  }
}
