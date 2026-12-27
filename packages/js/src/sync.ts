/**
 * Crater without a worker: every call returns its result at once. Use it in
 * scripts and in workers of your own; on a page it would hold up drawing.
 */
import init, { BooleanEngine, MeshHandle } from '../wasm/crater_js.js';
import { scalesEvenly, transformed } from './matrix.ts';
import { seal } from './seal.ts';
import { CraterError } from './types.ts';
import type {
  BooleanOptions, BooleanResult, Contour, FileFormat, LoadOptions, MeshData, MeshReport, NearestPoints,
  Numbers, Operand, Plane, RayHits, RepairOptions, RepairResult, SimplifyOptions, SplitOptions, SplitResult,
} from './types.ts';

export * from './types.ts';

const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

let started: Promise<Crater> | undefined;

/** Loads the WebAssembly file, once. */
export function load(options: LoadOptions = {}): Promise<Crater> {
  started ??= (async () => {
    await init({ module_or_path: options.wasm ?? readFile() });
    return new Crater();
  })();
  // A failed download can be tried again.
  started.catch(() => (started = undefined));
  return started;
}

/** `fetch` cannot open files in Node. Everywhere else the generated code finds the file itself. */
function readFile(): Uint8Array<ArrayBuffer> | undefined {
  if (!import.meta.url.startsWith('file:') || typeof process === 'undefined') return undefined;
  const fs = process.getBuiltinModule?.('node:fs');
  return fs && new Uint8Array(fs.readFileSync(new URL('../wasm/crater_js_bg.wasm', import.meta.url)));
}

const read = (handle: MeshHandle): MeshData => {
  const mesh: MeshData = { positions: handle.positions(), indices: handle.indices() };
  const more = { normals: handle.normals(), tangents: handle.tangents(), uvs: handle.uvs(), colors: handle.colors(), materials: handle.materials() };
  for (const [name, values] of Object.entries(more)) if (values) Object.assign(mesh, { [name]: values });
  return mesh;
};

const floats = (values: Numbers) => (values instanceof Float32Array ? values : Float32Array.from(values));

/** The operations. Get one with `load`. */
export class Crater {
  #engine = new BooleanEngine();
  /** What was prepared for a mesh stays as long as the mesh object does. */
  #handles = new WeakMap<MeshData, MeshHandle>();

  /** The volume of all meshes together. */
  union(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): BooleanResult {
    return this.#boolean('union', mesh, others, options);
  }

  /** `mesh` without the volume of the others. */
  subtract(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): BooleanResult {
    return this.#boolean('subtract', mesh, others, options);
  }

  /** The volume that all meshes share. */
  intersect(mesh: Operand, others: Operand | Operand[], options?: BooleanOptions): BooleanResult {
    return this.#boolean('intersect', mesh, others, options);
  }

  #boolean(operation: string, mesh: Operand, others: Operand | Operand[], options: BooleanOptions = {}): BooleanResult {
    return run(() => {
      const temporary: MeshHandle[] = [];
      const place = (operand: Operand, name: string) => {
        const placed = 'mesh' in operand ? operand : { mesh: operand, matrix: IDENTITY };
        if (placed.matrix.length !== 16) throw new CraterError('a matrix has 16 numbers');
        const even = scalesEvenly(placed.matrix);
        // The engine takes no stretching or shearing, so that goes into a copy.
        const handle = even ? this.#handle(placed.mesh) : create(transformed(placed.mesh, placed.matrix));
        if (!even) temporary.push(handle);
        const faults = options.allowOpen ? 0 : handle.faults();
        if (faults) throw new CraterError(`${name} is not closed: ${faults} of its edges do not join exactly two triangles. Repair it first, or pass allowOpen.`, 'open-mesh');
        return { handle, matrix: even ? floats(placed.matrix) : IDENTITY };
      };
      try {
        const list = Array.isArray(others) ? others : [others];
        let left = place(mesh, 'The first mesh');
        let operands = new Uint16Array(left.handle.indices().length / 3);
        list.forEach((other, i) => {
          const right = place(other, list.length > 1 ? `Mesh ${i + 2}` : 'The second mesh');
          // Nothing is left to cut.
          if (!operands.length && operation !== 'union') return;
          const output = this.#engine.compute(operation, left.handle, left.matrix, right.handle, right.matrix);
          const handle = output.take()!;
          temporary.push(handle);
          const before = operands;
          operands = Uint16Array.from(output.origins(), (from) => (from === 0xffffffff ? i + 1 : before[from]));
          output.free();
          left = { handle, matrix: IDENTITY };
        });
        if (list.length) return { ...read(left.handle), operands };
        return { ...transformed('mesh' in mesh ? mesh.mesh : mesh, 'mesh' in mesh ? mesh.matrix : IDENTITY), operands };
      } finally {
        for (const handle of temporary) handle.free();
      }
    });
  }

  /** Joins loose triangles, removes duplicates, fills holes and turns every face outwards. */
  repair(mesh: MeshData, { holes = 'all' }: RepairOptions = {}): RepairResult {
    return run(() => {
      const first = this.#handle(mesh).repair(holes !== 'none');
      const counts = { holesFilled: first.holes_filled, trianglesRemoved: first.triangles_removed, trianglesFlipped: first.triangles_flipped };
      let handle = first.take()!;
      first.free();
      if (holes === 'all' && handle.faults()) {
        const closed = seal(read(handle));
        counts.holesFilled += closed.holes;
        counts.trianglesRemoved += closed.removed;
        handle.free();
        if (!closed.indices.length) throw new CraterError('Nothing is left after the repair: the mesh is flat or empty');
        // Faces that could not agree before may do so now.
        const sealed = create(closed);
        const again = sealed.repair(true);
        sealed.free();
        counts.trianglesFlipped += again.triangles_flipped;
        handle = again.take()!;
        again.free();
      }
      const result = { mesh: read(handle), closed: handle.faults() === 0, ...counts };
      handle.free();
      return result;
    });
  }

  /** Fewer triangles for nearly the same shape. Keeps UVs, colours and materials, and looks up the normals again. */
  simplify(mesh: MeshData, { ratio, triangles }: SimplifyOptions): MeshData {
    return run(() => {
      const target = triangles ?? ratio;
      if (target === undefined || !(target > 0) || (triangles === undefined && target > 1)) {
        throw new CraterError('simplify needs a ratio above 0 and up to 1, or a number of triangles');
      }
      return take(this.#handle(mesh).simplify(target, triangles !== undefined));
    });
  }

  /** Cuts the mesh in two along a plane. */
  split(mesh: MeshData, plane: Plane, { cap = true, capMaterial = 0 }: SplitOptions = {}): SplitResult {
    return run(() => {
      const handle = this.#handle(mesh);
      const faults = cap ? handle.faults() : 0;
      if (faults) throw new CraterError(`The mesh is not closed: ${faults} of its edges do not join exactly two triangles. Repair it first, or pass cap: false.`, 'open-mesh');
      const parts = handle.split(Float64Array.from(plane.point), Float64Array.from(plane.normal), cap, capMaterial);
      const [front, back] = [parts.front(), parts.back()];
      parts.free();
      return { front: front ? take(front) : null, back: back ? take(back) : null };
    });
  }

  /** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
  slice(mesh: MeshData, plane: Plane): Contour[];
  slice(mesh: MeshData, planes: { points: Numbers[]; normal: Numbers }): Contour[][];
  slice(mesh: MeshData, planes: Plane | { points: Numbers[]; normal: Numbers }): Contour[] | Contour[][] {
    return run(() => {
      const points = 'points' in planes ? planes.points : [planes.point];
      if (points.some((point) => point.length !== 3)) throw new CraterError('a point or direction has three numbers');
      const flat = new Float64Array(points.length * 3);
      points.forEach((point, i) => flat.set(point, i * 3));
      const found = this.#handle(mesh).slice(flat, Float64Array.from(planes.normal));
      const [all, sizes, closed] = [found.points(), found.sizes(), found.closed()];
      let [line, at] = [0, 0];
      const layers = Array.from(found.layers(), (count) =>
        Array.from({ length: count }, (): Contour => {
          const end = at + sizes[line] * 3;
          const contour = { points: all.slice(at, end), closed: closed[line] === 1 };
          at = end;
          line++;
          return contour;
        }),
      );
      found.free();
      return 'points' in planes ? layers : layers[0];
    });
  }

  /** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. */
  raycast(mesh: MeshData, rays: Numbers, maxDistance = Infinity): RayHits {
    return run(() => {
      const found = this.#handle(mesh).raycast(floats(rays), maxDistance);
      const ids = new Uint32Array(found.buffer);
      const n = found.length / 8;
      const hits = { distances: new Float32Array(n), triangles: new Int32Array(n), points: new Float32Array(n * 3), normals: new Float32Array(n * 3) };
      for (let i = 0; i < n; i++) {
        const at = i * 8;
        const miss = found[at] < 0;
        hits.distances[i] = miss ? Infinity : found[at];
        hits.triangles[i] = miss ? -1 : ids[at + 1];
        hits.points.set(found.subarray(at + 2, at + 5), i * 3);
        hits.normals.set(found.subarray(at + 5, at + 8), i * 3);
      }
      return hits;
    });
  }

  /** The nearest place on the surface for each point (x, y, z). */
  closestPoints(mesh: MeshData, points: Numbers): NearestPoints {
    return run(() => {
      const found = this.#handle(mesh).closest(floats(points));
      const ids = new Uint32Array(found.buffer);
      const n = found.length / 5;
      const nearest = { distances: new Float32Array(n), triangles: new Int32Array(n), points: new Float32Array(n * 3) };
      for (let i = 0; i < n; i++) {
        nearest.distances[i] = found[i * 5];
        nearest.triangles[i] = ids[i * 5 + 1];
        nearest.points.set(found.subarray(i * 5 + 2, i * 5 + 5), i * 3);
      }
      return nearest;
    });
  }

  /** 1 for each point (x, y, z) inside the closed mesh, 0 for the others. */
  contains(mesh: MeshData, points: Numbers): Uint8Array {
    return run(() => this.#handle(mesh).contains(floats(points)));
  }

  /** Whether the mesh is closed, its faults, size, area and volume. */
  inspect(mesh: MeshData): MeshReport {
    return run(() => {
      const [triangles, openEdges, nonManifoldEdges, flippedEdges, area, volume, ...box] = this.#handle(mesh).inspect();
      return {
        triangles, closed: openEdges + nonManifoldEdges + flippedEdges === 0, openEdges, nonManifoldEdges, flippedEdges, area, volume,
        min: [box[0], box[1], box[2]], max: [box[3], box[4], box[5]],
      };
    });
  }

  /** Opens an STL, OBJ or PLY file. */
  readMesh(file: ArrayBuffer | Uint8Array): MeshData {
    return run(() => take(MeshHandle.read(file instanceof Uint8Array ? file : new Uint8Array(file))));
  }

  /** The bytes of a file. `stl` and `ply` are the binary forms. */
  writeMesh(mesh: MeshData, format: FileFormat): Uint8Array {
    return run(() => this.#handle(mesh).write(format));
  }

  /** Frees what was prepared for a mesh. Needed only after changing its arrays, or to free memory early. */
  release(mesh: MeshData): void {
    this.#handles.get(mesh)?.free();
    this.#handles.delete(mesh);
  }

  #handle(mesh: MeshData): MeshHandle {
    let handle = this.#handles.get(mesh);
    if (!handle) {
      handle = create(mesh);
      this.#handles.set(mesh, handle);
    }
    return handle;
  }
}

function create(mesh: MeshData): MeshHandle {
  if (!(mesh?.positions instanceof Float32Array) || !(mesh.indices instanceof Uint32Array)) {
    throw new CraterError('A mesh needs positions as a Float32Array and indices as a Uint32Array');
  }
  return new MeshHandle(mesh.positions, mesh.indices, mesh.normals, mesh.tangents, mesh.uvs, mesh.colors, mesh.materials);
}

/** The mesh of a handle that is not needed any more. */
function take(handle: MeshHandle): MeshData {
  const mesh = read(handle);
  handle.free();
  return mesh;
}

function run<T>(work: () => T): T {
  try {
    return work();
  } catch (error) {
    if (error instanceof CraterError) throw error;
    if (error instanceof WebAssembly.RuntimeError) {
      throw new CraterError(`Crater stopped with an internal error (${error.message}). Please report it with the mesh.`, 'crashed');
    }
    throw new CraterError(error instanceof Error ? error.message : String(error));
  }
}
