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

export interface RemeshOptions {
  /** The length every edge should have. */
  edgeLength: number;
  /** More rounds make the triangles more even. Default: 5. */
  iterations?: number;
  /** Edges sharper than this many degrees stay where they are. Default: 30. */
  sharpAngle?: number;
}

export interface SmoothOptions {
  /** Default: 10. */
  iterations?: number;
  /** Do not let the mesh shrink. Default: true. */
  keepVolume?: boolean;
}

export interface SubdivideOptions {
  /** Each level makes four triangles out of one. Default: 1. */
  levels?: number;
  /** Round the shape (Loop subdivision) instead of only adding triangles. Default: true. */
  smooth?: boolean;
}

export interface OffsetResult extends MeshData {
  /** Pairs of triangles that cut each other in the result. Empty when it is clean. */
  crossings: Uint32Array;
}

export interface DeformResult extends MeshData {
  converged: boolean;
}

/** One number per triangle. */
export interface TriangleLabels {
  count: number;
  /** From 0 to `count` - 1. -1 for triangles without any area. */
  labels: Int32Array;
}

/** One number per vertex, `NaN` where it is not defined, as on open edges. */
export interface Curvature {
  /** Positive where the surface bulges outwards. */
  mean: Float32Array;
  gaussian: Float32Array;
  /** The smaller of the two main curvatures. */
  min: Float32Array;
  /** The larger of the two main curvatures. */
  max: Float32Array;
}

export interface SurfaceSamples {
  /** x, y, z per sample. */
  points: Float32Array;
  /** x, y, z per sample. */
  normals: Float32Array;
  /** The triangle each sample is on. */
  triangles: Uint32Array;
}

/** Numbers on a grid. x runs fastest, then y, then z. */
export interface Field {
  values: Float32Array | Float64Array;
  /** The number of values along x, y and z. */
  size: Numbers;
  /** Where the first value is. */
  min: Numbers;
  /** Where the last value is. */
  max: Numbers;
}

export interface FieldOptions {
  /** The number of values along x, y and z. Default: 64 each. */
  size?: Numbers;
  /** The space around the mesh. Default: a tenth of its largest side. */
  padding?: number;
  /** Negative inside the mesh, which must be closed. Default: true. */
  signed?: boolean;
}

export interface MeshDistance {
  /** Between the two surfaces, 0 where they touch. */
  distance: number;
  touching: boolean;
  /** Both meshes are closed and share some volume, even if their surfaces do not touch. */
  overlapping: boolean;
  /** The nearest place on the first mesh. */
  pointA: Float64Array;
  /** The nearest place on the second mesh. */
  pointB: Float64Array;
  triangleA: number;
  triangleB: number;
}

export interface MeshComparison {
  /** The average distance between the surfaces. */
  mean: number;
  /** The root mean square distance. */
  rms: number;
  /** The largest distance that was measured (Hausdorff distance). */
  max: number;
  /** The largest distance cannot be above this. */
  maxAtMost: number;
}

export interface AlignOptions {
  /**
   * `planes` slides along the surface and is the fastest, `points` is the
   * classic ICP, and `scaled` also finds the size. Default: planes.
   */
  method?: 'planes' | 'points' | 'scaled';
  /** Where to start, column-major. Aligning needs a start that is roughly right. Default: no movement. */
  start?: Numbers;
  /** Default: 50. */
  iterations?: number;
}

export interface Alignment {
  /** Moves the points onto the mesh. Column-major. */
  matrix: Float32Array;
  iterations: number;
  scale: number;
}

/** A list for each item, all in one array: list `i` is `offsets[i]` to `offsets[i + 1]`. */
export interface NeighborLists {
  offsets: Uint32Array;
  vertices: Uint32Array;
}

export interface AllRayHits {
  /** The hits of ray `i` are `offsets[i]` to `offsets[i + 1]`, nearest first. */
  offsets: Uint32Array;
  distances: Float32Array;
  triangles: Uint32Array;
  points: Float32Array;
  normals: Float32Array;
}

export interface OrientedBox {
  center: Float64Array;
  /** Three directions of length 1. */
  axes: Float64Array[];
  /** The full length along each axis. */
  size: Float64Array;
}

export interface PointNeighbors {
  /** The neighbours of query `i` are `offsets[i]` to `offsets[i + 1]`. */
  offsets: Uint32Array;
  points: Uint32Array;
  distances: Float32Array;
}

export interface ReducedPoints {
  points: Float32Array;
  /** Where each of the old points went. */
  indices: Uint32Array;
}

export interface OutlierOptions {
  /** How many neighbours count. Default: 16. */
  neighbors?: number;
  /** Points whose neighbours are this many standard deviations farther away than usual are outliers. Default: 2. */
  deviations?: number;
  /** Instead: points with fewer than `neighbors` others within this distance are outliers. */
  distance?: number;
}

export interface TriangulateOptions {
  /** Add points until no angle is smaller than this many degrees. */
  minAngle?: number;
  /** Add points until no triangle is larger. */
  maxArea?: number;
}

export interface FlatMesh {
  /** x, y per point. */
  points: Float64Array;
  indices: Uint32Array;
}

export type FileFormat = 'stl' | 'stl-ascii' | 'obj' | 'ply' | 'ply-ascii';

export interface LoadOptions {
  /** Where the WebAssembly file is, or its bytes, when your bundler does not find it by itself. */
  wasm?: string | URL | BufferSource | WebAssembly.Module;
}

/** `open-mesh`: a mesh is not closed; `repair` can help. `invalid`: the input makes no sense. `crashed`: Crater itself failed. `no-gpu`: there is no WebGPU here. `gpu-failed`: the graphics card or its driver refused some work, or the mesh is too large for it; the CPU's functions still work. */
export type CraterErrorCode = 'open-mesh' | 'invalid' | 'crashed' | 'no-gpu' | 'gpu-failed';

export class CraterError extends Error {
  override name = 'CraterError';
  constructor(
    message: string,
    readonly code: CraterErrorCode = 'invalid',
  ) {
    super(message);
  }
}
