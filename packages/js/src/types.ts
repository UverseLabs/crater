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
  /**
   * These meshes are open surfaces, like a cutting plane or a curtain, and
   * the space behind them counts as their inside. A sheet has to reach past
   * the other mesh on every side and be flat, folded once, or curved with
   * slopes below 45°; otherwise there is an error. Two sheets cannot cut each
   * other. Default: none of them.
   */
  sheets?: 'first' | 'others';
}

export type BooleanOperation = 'union' | 'subtract' | 'intersect';

/** One step of `booleanChain`: what to do with which mesh. */
export interface BooleanStep {
  operation: BooleanOperation;
  mesh: Operand;
  /** The mesh is an open surface, and the space behind it counts as its inside. */
  sheet?: boolean;
}

export interface FieldBooleanOptions extends BooleanOptions {
  /** Grid steps along the longest side, 8 to 512. Default: 64. */
  resolution?: number;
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
  /** Which holes to fill: `all` of them, only the `flat` ones with up to 256 edges, or `none`. Default: all. */
  holes?: 'all' | 'flat' | 'none';
  /** Join open edges that are at most this far apart. Default: only equal ones. */
  stitch?: number;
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
  /** Keep the rims of open surfaces. Default: true. */
  keepBorders?: boolean;
  /** Keep the lines where UVs, colours or materials change. Default: true. */
  keepSeams?: boolean;
  /** Stop before one step costs more than this: squared distance times area. */
  maxError?: number;
  /** No triangle may turn by more than this many degrees in one step. */
  maxTurn?: number;
  /** Take many steps at once. The triangles become less even. Default: false. */
  fast?: boolean;
  /** Put new vertices only on the edges they replace, and not at the best place nearby. Default: false. */
  onEdges?: boolean;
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
  /** Vertices this close to the plane count as on it. Default: 0. */
  tolerance?: number;
}

export interface SliceOptions {
  /** Vertices this close to a plane count as on it. Default: 0. */
  tolerance?: number;
  /** Also return the edges inside of faces that lie flat in the plane. Default: false. */
  flatEdges?: boolean;
}

export interface SheetOptions {
  /** The mesh is an open surface, and the space behind it counts as its inside. Default: false. */
  sheet?: boolean;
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
  /** Open rims keep their shape and all their vertices, and only long edges get new ones. With `false`, vertices on rims may also move along or disappear. Default: true. */
  keepBorders?: boolean;
  /** Vertices that stay exactly where they are. */
  protect?: Numbers;
  /** One number per triangle. The borders between different numbers stay. */
  regions?: Numbers;
}

export interface SmoothOptions {
  /** Default: 10. */
  iterations?: number;
  /** Do not let the mesh shrink. Default: true. */
  keepVolume?: boolean;
  /** How far each round moves a vertex, above 0 and up to 1. Default: 0.5. */
  strength?: number;
  /** What open rims do: stay `fixed`, move like the rest (`free`), or `slide` along the rim. Default: fixed. */
  borders?: 'fixed' | 'free' | 'slide';
  /** Whether near neighbours count more (`distance`). Default: equal. */
  weights?: 'equal' | 'distance';
}

export interface SubdivideOptions {
  /** Each level makes four triangles out of one. Default: 1. */
  levels?: number;
  /** Round the shape (Loop subdivision) instead of only adding triangles. Default: true. */
  smooth?: boolean;
  /** Leave open rims where they are instead of rounding them. Default: false. */
  keepBorders?: boolean;
}

export interface OffsetOptions {
  /** Vertices whose faces point in opposite directions have no clear way to go: `stop` with an error, or let them `stay`. Default: stop. */
  unclear?: 'stop' | 'stay';
}

export interface ThickenOptions extends OffsetOptions {
  /** The number the new side walls get in `materials`. Default: that of the triangle at the rim. */
  wallMaterial?: number;
}

/** Where triangles of two meshes meet. */
export interface Contacts {
  /** Pairs of triangles: first mesh, second mesh. */
  triangles: Uint32Array;
  /** The points of contact i are number `offsets[i]` to `offsets[i + 1]`: one point, the two ends of a line, or the corners of a shared area. */
  offsets: Uint32Array;
  /** x, y, z per point. */
  points: Float32Array;
  /** 1 where both triangles lie in one plane. */
  flat: Uint8Array;
}

export interface ConnectOptions {
  /** Whether parts that share only a corner are one part (`corners`). Default: edges. */
  connectedBy?: 'edges' | 'corners';
}

export interface DeformOptions {
  /** Only these vertices may follow. Default: all. */
  free?: Numbers;
  /** Whether short edges hold tighter (`length`). Default: equal. */
  weights?: 'equal' | 'length';
}

export interface SegmentOptions {
  /** Edges sharper than this many degrees divide the surface. Default: 30. */
  angle?: number;
  /** Divide where the material changes, too. Default: false. */
  materials?: boolean;
  /** One number per triangle. Regions do not cross from one number to another. */
  groups?: Numbers;
  /** One value per triangle, for `curvatureStep`. */
  curvature?: Numbers;
  /** Divide where `curvature` changes by more than this. */
  curvatureStep?: number;
  /** Divide where the mean vertex normals of two neighbours differ by more than this many degrees. Vertices at one place count with the mean of their normals. */
  normalAngle?: number;
}

export interface SampleOptions {
  /** Which numbers place the points: one from each of many equal parts of the surface (`strata`), or the `halton` sequence. For points that keep apart, use `minDistance`. Default: strata. */
  pattern?: 'strata' | 'halton';
  /** No two samples are closer. There can then be fewer than asked for. */
  minDistance?: number;
}

export interface CollisionOptions {
  /** Triangles this close count as touching. Default: 0. */
  tolerance?: number;
  /** Triangles in one plane count never (`ignore`), when they share area (`overlap`), or already when they `touch`. Default: overlap. */
  flat?: 'ignore' | 'overlap' | 'touch';
}

export interface NeighborOptions {
  /** How many edges away. Default: 1. */
  rings?: number;
  /** Instead: how far away. */
  distance?: number;
  /** Only the last ring, not the ones before it. Default: false. */
  only?: boolean;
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
  /**
   * Negative inside the mesh, which must be closed. `winding` also counts
   * places where parts overlap as inside, and `sheet` takes the back of an
   * open surface as the inside. Default: true.
   */
  signed?: boolean | 'winding' | 'sheet';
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
  /** From the first mesh to the second only. */
  rmsAToB: number;
  rmsBToA: number;
  maxAToB: number;
  maxBToA: number;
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
  /** Use only this share of the points, the nearest ones. Less is good for scans that overlap in part. Default: 0.9. */
  share?: number;
  /** Ignore points that are farther away. */
  maxDistance?: number;
  /** Use at most this many points per round, or `Infinity` for all. Default: 4096. */
  samples?: number;
  /** How to weaken points that do not fit. Default: huber. */
  robust?: 'none' | 'huber' | 'cauchy' | 'tukey';
  /** The distance from which `robust` weakens points. Default: 0.05. */
  robustSize?: number;
  /** For `planes`: flat normals or the mesh's own smooth ones. Default: smooth ones where the mesh has them. */
  normals?: 'flat' | 'smooth';
  /** For `planes`: larger values take smaller, safer steps. */
  damping?: number;
  /** For `scaled`: the smallest size to try. */
  minScale?: number;
  /** For `scaled`: the largest size to try. */
  maxScale?: number;
}

export interface AlignPointsOptions {
  /**
   * `boxes` finds a rough place from the boxes around both clouds, and with
   * `scale` the size, too. `soft` is an exact fit where every point follows
   * several others; it needs a start that is roughly right. `both` does one
   * after the other, and with a `scale` only the first. Default: both.
   */
  method?: 'boxes' | 'soft' | 'both';
  /** For `soft`: where to start, column-major. Default: no movement. */
  start?: Numbers;
  /** For `soft`. Default: 50. */
  iterations?: number;
  /** For `boxes` and `both`: also find the size. Default: false. */
  scale?: boolean;
  /** For `soft`: how many points each one follows. Default: 4. */
  neighbors?: number;
  /** For `soft`: from which distance on they count less. Default: 0.05. */
  softness?: number;
  /** Use only this share of the points, the nearest ones. Default: 0.9. */
  share?: number;
  /** For `soft` and `both`: ignore points that are farther away. */
  maxDistance?: number;
}

export interface FitOptions {
  /** One number per pair: how much it counts. */
  weights?: Numbers;
  /** Also find the size. Default: false. */
  scale?: boolean;
  /** Return the best turn for mirrored points instead of an error. Default: false. */
  allowMirrored?: boolean;
}

export interface PointFit {
  /** Moves the first points onto the second ones. Column-major. */
  matrix: Float32Array;
  scale: number;
  /** The root mean square distance that is left. */
  rms: number;
  /** The largest distance that is left. */
  max: number;
}

export interface PointComparison {
  /** The root mean square distance in both directions. */
  rms: number;
  max: number;
  rmsAToB: number;
  rmsBToA: number;
  /** How many points of each cloud counted. */
  usedA: number;
  usedB: number;
}

export interface PointReport {
  points: number;
  /** Different positions. */
  places: number;
  center: Float64Array;
  /** 3 × 3 numbers: how the points spread along and between the axes. */
  covariance: Float64Array;
  min: Float64Array;
  max: Float64Array;
}

/** What `inspect` leaves out. Equal vertices count once. */
export interface MeshMeasures {
  /** `null` when the mesh is not closed. */
  centerOfMass: Float64Array | null;
  /** The average of all vertices. */
  vertexCenter: Float64Array;
  /** 3 × 3 numbers: how the vertices spread along and between the axes. */
  vertexCovariance: Float64Array;
  vertices: number;
  edges: number;
  shortestEdge: number;
  longestEdge: number;
  averageEdge: number;
  /** All edges together. */
  edgeLength: number;
  /** The area of the smallest triangle. */
  smallestTriangle: number;
  largestTriangle: number;
  /** Connected parts. */
  parts: number;
  /** Closed or open lines of open edges. */
  rims: number;
  /** Ways through the shape: 1 for a ring, 0 for a ball. `null` for a surface that has none by definition. */
  tunnels: number | null;
  /** Vertices where the surface touches itself in a point. */
  pinchedVertices: number;
  /** Pairs of triangles with the same corners. */
  doubleTriangles: Uint32Array;
}

/** x, y, z per vertex, `NaN` where the surface has no clear direction. */
export interface CurvatureDirections {
  /** Along the smaller curvature. */
  min: Float32Array;
  /** Along the larger curvature. */
  max: Float32Array;
}

export interface FeatureLines {
  lines: Contour[];
  /** x, y, z of the places where lines meet or end. */
  corners: Float64Array;
  /** The patch of surface between the lines that each triangle is in. */
  patches: TriangleLabels;
}

/** A mesh with new edges in it. */
export interface ImprintResult extends MeshData {
  /** The triangle of the old mesh that each new one is a piece of. */
  sources: Uint32Array;
  /** The new edges: x, y, z of both ends. */
  edges: Float64Array;
}

export interface MeshNetwork {
  /** `meshes` are the numbers of the meshes that cross along the line. */
  lines: (Contour & { meshes: Uint32Array })[];
  /** x, y, z of the places where lines meet. */
  corners: Float64Array;
}

/** Flat faces with any number of corners. */
export interface Polygons {
  /** x, y, z per vertex, also as 64-bit numbers. */
  points: Numbers;
  /** The number of corners of each face. */
  sizes: Numbers;
  /** The vertices of all faces in a row, counterclockwise seen from outside. */
  corners: Numbers;
}

export interface PolygonOptions {
  /** `best` also works for faces with dents; `fan` is only right for faces without. Default: best. */
  method?: 'best' | 'fan';
  /** Accept faces that are not quite flat. Default: true. */
  bent?: boolean;
  /** Move the mesh to the origin and scale it, for places far away such as map coordinates. Default: false. */
  recenter?: boolean;
}

export interface PolygonMesh extends MeshData {
  /** The face of each triangle. */
  faces: Uint32Array;
  /** The old position is `origin + position * scale`. */
  origin: Float64Array;
  scale: number;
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

export interface UniquePointOptions {
  /** x, y, z per point. */
  normals?: Numbers;
  /** Normals up to this many degrees apart count as equal. Default: only the same numbers. */
  normalAngle?: number;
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
  /** Lines inside the outline that must become edges: x, y of both ends. */
  lines?: Numbers;
}

export interface ReconstructOptions {
  /** How many points shape each place. Default: 12. */
  neighbors?: number;
  /** Points that are farther away than this do not count. Default: found from the cloud. */
  radius?: number;
  /** How fast the influence of a point fades with its distance. Default: 0.15. */
  falloff?: number;
  /** Grid steps of free space around the cloud. Default: 2.5. */
  padding?: number;
}

export interface NormalOptions {
  /** Default: 16. */
  neighbors?: number;
  /** All normals point away from this place, for example one inside the shape. */
  awayFrom?: Numbers;
  /** All normals point to this place, for example the scanner. */
  towards?: Numbers;
}

export interface DownsampleOptions {
  /** What stays of each cube: the `average`, the point `nearest` to it, or the `first` one. Default: average. */
  keep?: 'average' | 'nearest' | 'first';
  /** A corner of the grid. Default: 0, 0, 0. */
  origin?: Numbers;
}

export interface FlatMesh {
  /** x, y per point. */
  points: Float64Array;
  indices: Uint32Array;
}

export type FileFormat = 'stl' | 'stl-ascii' | 'obj' | 'ply' | 'ply-ascii' | 'ply-big-endian' | 'crater';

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
