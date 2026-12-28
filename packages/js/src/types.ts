/** An indexed triangle mesh. Treat the arrays as read-only once you passed them to Crater, or call `release` after changing them. */
export interface MeshData {
  /** x, y, z per vertex. */
  positions: Float32Array;
  /** Three vertices per triangle, counterclockwise seen from outside. */
  indices: Uint32Array;
  /** x, y, z per vertex. */
  normals?: Float32Array;
  /** x, y, z, side per vertex. */
  tangents?: Float32Array;
  /** u, v per vertex. */
  uvs?: Float32Array;
  /** r, g, b, a per vertex. */
  colors?: Float32Array;
  /** One number per triangle. */
  materials?: Uint32Array;
}

/** Any iterable list of numbers with a length. */
export type Numbers = ArrayLike<number>;

/** A mesh at a place: a column-major 4 × 4 matrix, as three.js and glTF store it. */
export interface PlacedMesh {
  mesh: MeshData;
  matrix: Numbers;
}

export type Operand = MeshData | PlacedMesh;

export interface BooleanOptions {
  /**
   * Accept meshes that are not closed. The result can then have holes or miss
   * parts, because an open surface has no clear inside. Default: false.
   */
  allowOpen?: boolean;
}

export interface BooleanResult extends MeshData {
  /** Which mesh each triangle comes from: 0 is the first one, 1 the next, and so on. */
  operands: Uint16Array;
}

export interface MeshReport {
  triangles: number;
  /** Closed, and every triangle agrees with its neighbours about the outside. */
  closed: boolean;
  /** Edges with one triangle. */
  openEdges: number;
  /** Edges with more than two triangles. */
  nonManifoldEdges: number;
  /** Edges whose two triangles disagree about which side is outside. */
  flippedEdges: number;
  area: number;
  /** Meaningful when `closed`. */
  volume: number;
  min: [number, number, number];
  max: [number, number, number];
}

export interface RepairOptions {
  /** Which holes to fill: `all` of them, only the `flat` ones, or `none`. Default: all. */
  holes?: 'all' | 'flat' | 'none';
}

export interface RepairResult {
  /** The repaired shape, one vertex per position. Normals, UVs and colours are not kept. */
  mesh: MeshData;
  closed: boolean;
  holesFilled: number;
  trianglesRemoved: number;
  trianglesFlipped: number;
}

export interface SimplifyOptions {
  /** The share of triangles to keep, above 0 and up to 1. */
  ratio?: number;
  /** The number of triangles to aim for, instead of `ratio`. */
  triangles?: number;
}

export interface Plane {
  point: Numbers;
  normal: Numbers;
}

export interface SplitOptions {
  /** Close both halves with a flat face. The mesh must be closed. Default: true. */
  cap?: boolean;
  /** The number the new faces get in `materials`, when the mesh has materials. Default: 0. */
  capMaterial?: number;
}

export interface SplitResult {
  /** The part the normal points to, or `null` when nothing is there. */
  front: MeshData | null;
  back: MeshData | null;
}

export interface Contour {
  /** x, y, z per point. */
  points: Float64Array;
  /** The last point connects to the first. */
  closed: boolean;
}

export interface RayHits {
  /** Distance along each ray, `Infinity` for a miss. */
  distances: Float32Array;
  /** The triangle each ray hits, -1 for a miss. */
  triangles: Int32Array;
  /** x, y, z per ray. */
  points: Float32Array;
  /** The flat normal of the triangle, x, y, z per ray. */
  normals: Float32Array;
}

export interface NearestPoints {
  distances: Float32Array;
  triangles: Int32Array;
  /** x, y, z per point. */
  points: Float32Array;
}

export type FileFormat = 'stl' | 'stl-ascii' | 'obj' | 'ply' | 'ply-ascii';

export interface LoadOptions {
  /** Where the WebAssembly file is, or its bytes, when your bundler does not find it by itself. */
  wasm?: string | URL | BufferSource | WebAssembly.Module;
}

/** `open-mesh`: a mesh is not closed; `repair` can help. `invalid`: the input makes no sense. `crashed`: Crater itself failed. `no-gpu`: there is no WebGPU here. */
export type CraterErrorCode = 'open-mesh' | 'invalid' | 'crashed' | 'no-gpu';

export class CraterError extends Error {
  override name = 'CraterError';
  constructor(
    message: string,
    readonly code: CraterErrorCode = 'invalid',
  ) {
    super(message);
  }
}
