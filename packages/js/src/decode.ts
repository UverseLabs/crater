/** Turns what the WebAssembly files return into the results of the package. Both builds use it, so that the CPU and the GPU cannot drift apart. */
import type { Contours, MeshHandle, RepairedMesh, SplitParts } from '../wasm/crater_js.js';
import { seal } from './seal.ts';
import { CraterError, type Contour, type MeshData, type MeshReport, type NearestPoints, type Numbers, type RayHits, type RepairResult, type SimplifyOptions, type SplitResult } from './types.ts';

export const floats = (values: Numbers) => (values instanceof Float32Array ? values : Float32Array.from(values));

export const read = (handle: MeshHandle): MeshData => {
  const mesh: MeshData = { positions: handle.positions(), indices: handle.indices() };
  const more = { normals: handle.normals(), tangents: handle.tangents(), uvs: handle.uvs(), colors: handle.colors(), materials: handle.materials() };
  for (const [name, values] of Object.entries(more)) if (values) Object.assign(mesh, { [name]: values });
  return mesh;
};

/** The mesh of a handle that is not needed any more. */
export function take(handle: MeshHandle): MeshData {
  const mesh = read(handle);
  handle.free();
  return mesh;
}

export function checkMesh(mesh: MeshData): void {
  if (!(mesh?.positions instanceof Float32Array) || !(mesh.indices instanceof Uint32Array)) {
    throw new CraterError('A mesh needs positions as a Float32Array and indices as a Uint32Array');
  }
}

export function checkClosed(handle: MeshHandle, name: string, instead: string): void {
  const faults = handle.faults();
  if (faults) throw new CraterError(`${name} is not closed: ${faults} of its edges do not join exactly two triangles. Repair it first, or pass ${instead}.`, 'open-mesh');
}

/** The mesh and the triangle count or share to aim for. */
export function simplifyTarget({ ratio, triangles }: SimplifyOptions): [target: number, isCount: boolean] {
  const target = triangles ?? ratio;
  if (target === undefined || !(target > 0) || (triangles === undefined && target > 1)) {
    throw new CraterError('simplify needs a ratio above 0 and up to 1, or a number of triangles');
  }
  return [target, triangles !== undefined];
}

/** Closes the holes that are not flat and counts what happened. */
export function finishRepair(first: RepairedMesh, all: boolean, create: (mesh: MeshData) => MeshHandle): RepairResult {
  const counts = { holesFilled: first.holes_filled, trianglesRemoved: first.triangles_removed, trianglesFlipped: first.triangles_flipped };
  let handle = first.take()!;
  first.free();
  if (all && handle.faults()) {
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
}

export function splitResult(parts: SplitParts): SplitResult {
  const [front, back] = [parts.front(), parts.back()];
  parts.free();
  return { front: front ? take(front) : null, back: back ? take(back) : null };
}

/** All points in one list. */
export function layerPoints(points: Numbers[]): Float64Array {
  if (points.some((point) => point.length !== 3)) throw new CraterError('a point or direction has three numbers');
  const flat = new Float64Array(points.length * 3);
  points.forEach((point, i) => flat.set(point, i * 3));
  return flat;
}

export function contourLayers(found: Contours): Contour[][] {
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
  return layers;
}

export function rayHits(found: Float32Array): RayHits {
  const ids = new Uint32Array(found.buffer, found.byteOffset, found.length);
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
}

export function nearestPoints(found: Float32Array): NearestPoints {
  const ids = new Uint32Array(found.buffer, found.byteOffset, found.length);
  const n = found.length / 5;
  const nearest = { distances: new Float32Array(n), triangles: new Int32Array(n), points: new Float32Array(n * 3) };
  for (let i = 0; i < n; i++) {
    nearest.distances[i] = found[i * 5];
    nearest.triangles[i] = ids[i * 5 + 1];
    nearest.points.set(found.subarray(i * 5 + 2, i * 5 + 5), i * 3);
  }
  return nearest;
}

export function meshReport(numbers: Float64Array): MeshReport {
  const [triangles, openEdges, nonManifoldEdges, flippedEdges, area, volume, ...box] = numbers;
  return {
    triangles, closed: openEdges + nonManifoldEdges + flippedEdges === 0, openEdges, nonManifoldEdges, flippedEdges, area, volume,
    min: [box[0], box[1], box[2]], max: [box[3], box[4], box[5]],
  };
}

/** Every failure as a `CraterError`. */
export function asCraterError(error: unknown): CraterError {
  if (error instanceof CraterError) return error;
  if (error instanceof WebAssembly.RuntimeError) {
    return new CraterError(`Crater stopped with an internal error (${error.message}). Please report it with the mesh.`, 'crashed');
  }
  const message = error instanceof Error ? error.message : String(error);
  return new CraterError(message, GPU_FAULT.test(message) ? 'gpu-failed' : undefined);
}

/** How the engine words what the graphics card did not do, in contrast to what the caller did wrong. */
const GPU_FAULT = /WebGPU|GPU (mesh copy )?execution failed|GPU device|device limit|allocation failed|could not allocate|invalid status|returned an invalid/;
