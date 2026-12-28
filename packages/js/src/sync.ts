/**
 * Crater without a worker: every call returns its result at once. Use it in
 * scripts and in workers of your own; on a page it would hold up drawing.
 */
import init, { BooleanEngine, MeshHandle } from '../wasm/crater_js.js';
import { asCraterError, checkClosed, checkMesh, contourLayers, finishRepair, floats, layerPoints, meshReport, nearestPoints, rayHits, read, simplifyTarget, splitResult, take } from './decode.ts';
import { scalesEvenly, transformed } from './matrix.ts';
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
        if (!options.allowOpen) checkClosed(handle, name, 'allowOpen');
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
    return run(() => finishRepair(this.#handle(mesh).repair(holes !== 'none'), holes === 'all', create));
  }

  /** Fewer triangles for nearly the same shape. Keeps UVs, colours and materials, and looks up the normals again. */
  simplify(mesh: MeshData, options: SimplifyOptions): MeshData {
    return run(() => take(this.#handle(mesh).simplify(...simplifyTarget(options))));
  }

  /** Cuts the mesh in two along a plane. */
  split(mesh: MeshData, plane: Plane, { cap = true, capMaterial = 0 }: SplitOptions = {}): SplitResult {
    return run(() => {
      const handle = this.#handle(mesh);
      if (cap) checkClosed(handle, 'The mesh', 'cap: false');
      return splitResult(handle.split(Float64Array.from(plane.point), Float64Array.from(plane.normal), cap, capMaterial));
    });
  }

  /** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
  slice(mesh: MeshData, plane: Plane): Contour[];
  slice(mesh: MeshData, planes: { points: Numbers[]; normal: Numbers }): Contour[][];
  slice(mesh: MeshData, planes: Plane | { points: Numbers[]; normal: Numbers }): Contour[] | Contour[][] {
    return run(() => {
      const points = layerPoints('points' in planes ? planes.points : [planes.point]);
      const layers = contourLayers(this.#handle(mesh).slice(points, Float64Array.from(planes.normal)));
      return 'points' in planes ? layers : layers[0];
    });
  }

  /** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. */
  raycast(mesh: MeshData, rays: Numbers, maxDistance = Infinity): RayHits {
    return run(() => rayHits(this.#handle(mesh).raycast(floats(rays), maxDistance)));
  }

  /** The nearest place on the surface for each point (x, y, z). */
  closestPoints(mesh: MeshData, points: Numbers): NearestPoints {
    return run(() => nearestPoints(this.#handle(mesh).closest(floats(points))));
  }

  /** 1 for each point (x, y, z) inside the closed mesh, 0 for the others. */
  contains(mesh: MeshData, points: Numbers): Uint8Array {
    return run(() => this.#handle(mesh).contains(floats(points)));
  }

  /** Whether the mesh is closed, its faults, size, area and volume. */
  inspect(mesh: MeshData): MeshReport {
    return run(() => meshReport(this.#handle(mesh).inspect()));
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
  checkMesh(mesh);
  return new MeshHandle(mesh.positions, mesh.indices, mesh.normals, mesh.tangents, mesh.uvs, mesh.colors, mesh.materials);
}

function run<T>(work: () => T): T {
  try {
    return work();
  } catch (error) {
    throw asCraterError(error);
  }
}
