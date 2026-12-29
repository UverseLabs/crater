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

/** Something in a mesh that an operation can refuse. */
export type Defect =
  /** Edges with one triangle. */
  | 'open'
  /** Edges with more than two triangles. */
  | 'branching'
  /** Neighbours that disagree about which side is outside. */
  | 'conflicting'
  /** Triangles without area. */
  | 'flat'
  /** Triangles with the same corners as another one. */
  | 'duplicate'
  /** Vertices where the surface touches itself in a point. */
  | 'pinched'
  /** Vertices that no triangle uses. */
  | 'unused'
  /** More than one connected part. */
  | 'separate'
  /** Triangles that cut each other. */
  | 'crossing'
  /** Edges sharper than `creaseAngle`. */
  | 'creases'
  /** More than one material on a part. */
  | 'materials';

/** Every operation that works on the surface of a mesh has these. */
export interface CheckOptions {
  /** Give an error instead of a result when a mesh has one of these. Default: none of them. */
  reject?: Defect[];
  /** For `creases` in `reject`, in degrees. Default: 30. */
  creaseAngle?: number;
}

/** Above certain sizes Crater refuses to start, so that a mistake does not fill the memory. */
export interface LimitOptions {
  /** `4` allows four times as much of everything. Default: 1. */
  limits?: number;
}

/** What counts as meeting. */
export interface MeetOptions extends LimitOptions, CheckOptions {
  /** Triangles this close count as touching. Default: 0. */
  tolerance?: number;
  /** The same as a share of the size of the triangles. Default: 0. */
  relativeTolerance?: number;
  /** Triangles in one plane give no lines (`ignore`), the outline of the area they share (`areas`), or `all`: also the points and lines where they only touch. Default: areas. */
  flat?: 'ignore' | 'areas' | 'all';
}

/** For lines. `contacts` returns the areas that flat parts share. */
export interface MeetLineOptions extends Omit<MeetOptions, 'flat'> {
  /** With `all`, also the lines where two triangles in one plane only touch. Default: ignore. */
  flat?: 'ignore' | 'all';
}

export interface SelfMeetLineOptions extends MeetLineOptions, Pick<SelfMeetOptions, 'skip'> {}

export interface SelfMeetOptions extends MeetOptions {
  /** Which neighbours do not count: those that share a `corner`, those that share an `edge`, or `none`. Default: corner. */
  skip?: 'corner' | 'edge' | 'none';
}

export interface BooleanOptions extends CheckOptions {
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

/** For `booleanChain`. The settings of `MeetOptions` belong to the cut of all surfaces at once. */
export interface ChainOptions extends MeetOptions {
  /** Accept meshes that are not closed, as in `BooleanOptions`. Default: false. */
  allowOpen?: boolean;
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

export interface RepairOptions extends CheckOptions, LimitOptions {
  /** Which holes to fill: `all` of them, only the `flat` ones, or `none`. Default: all. */
  holes?: 'all' | 'flat' | 'none';
  /** Join open edges that are at most this far apart. Default: only equal ones. */
  stitch?: number;
  /** With `false`, not even equal open edges are joined. Default: true. */
  join?: boolean;
  /** The most edges a hole can have to count as `flat`. Default: 256. */
  maxHoleEdges?: number;
  /** With `holes: 'flat'`: give an error when a hole cannot be filled, instead of leaving it open. Default: false. */
  strict?: boolean;
  /** Which material new triangles get in a mesh with materials: the most `common` one at the rim, the one with the `lowest` number, or that of the rim if it is the `same` all around; otherwise the hole stays open. Needs `holes: 'flat'`; with `all`, new triangles get that of their neighbours. Default: common. */
  holeMaterial?: 'common' | 'lowest' | 'same';
  /** Double triangles go (`remove`), stay (`keep`), or are an error (`stop`). `keep` needs `holes: 'flat'` or `'none'`. Default: remove. */
  duplicates?: 'remove' | 'keep' | 'stop';
}

export interface RepairResult {
  /** The repaired shape, one vertex per position. Normals, UVs and colours are not kept. */
  mesh: MeshData;
  closed: boolean;
  holesFilled: number;
  trianglesRemoved: number;
  trianglesFlipped: number;
  /** For every triangle of the result the old one, or -1 where a hole was filled. */
  sources: Int32Array;
  /** For every old vertex the one in the result, or -1 when it is gone. */
  vertices: Int32Array;
}

export interface SimplifyOptions extends CheckOptions {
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
  /** Where more than two triangles share an edge, or parts touch in one point only, vertices stay (`fixed`), take part like the others (`free`), or are an error (`stop`). Default: fixed. */
  branching?: 'fixed' | 'free' | 'stop';
  /** The same for edges whose two triangles disagree about which side is outside. Default: fixed. */
  conflicting?: 'fixed' | 'free' | 'stop';
  /** Leave out steps after which a triangle would have no more than this area. Default: 0. */
  minArea?: number;
  /** Two vertices that become one mix their UVs and colours. With `false`, those of one of them stay as they are. Default: true. */
  blend?: boolean;
  /** Keep vertices that no triangle uses. Default: false. */
  keepUnused?: boolean;
}

export interface Plane {
  point: Numbers;
  normal: Numbers;
}

export interface SplitOptions extends CheckOptions {
  /** Close both halves with a flat face. The mesh must be closed. Default: true. */
  cap?: boolean;
  /** The number the new faces get in `materials`, when the mesh has materials. Default: 0. */
  capMaterial?: number;
  /** Vertices this close to the plane count as on it. Default: 0. */
  tolerance?: number;
}

export interface SliceOptions extends CheckOptions {
  /** Vertices this close to a plane count as on it. Default: 0. */
  tolerance?: number;
  /** Also return the edges inside of faces that lie flat in the plane. Default: false. */
  flatEdges?: boolean;
}

/** For lines of values. */
export interface LevelOptions extends SliceOptions, LimitOptions {}

export interface SheetOptions extends CheckOptions {
  /** The mesh is an open surface, and the space behind it counts as its inside. Default: false. */
  sheet?: boolean;
}

export interface ContainsOptions extends SheetOptions {
  /** Points this close to the surface count as on it, and get a 2. Default: none do. */
  onSurface?: number;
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
  /**
   * What each piece between two points is. For `slice` and `isolines`: 0 goes
   * through a triangle, 1 is an edge at the rim of a flat part, 2 an edge
   * within one, 3 an edge with more than two triangles. For lines between
   * surfaces: 0 where they cross, 1 at the rim of a flat contact.
   */
  kinds?: Uint8Array;
  /** The triangle under each piece, or for lines between two surfaces one triangle of each: two numbers per piece. */
  triangles?: Uint32Array;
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

export interface RemeshOptions extends CheckOptions, LimitOptions {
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
  /** Whether sharp edges stay (`keep`) or are rounded like the rest (`ignore`). Default: keep. */
  creases?: 'keep' | 'ignore';
  /** Edges change direction only where the surface stays `close` to the old one, or wherever it helps (`free`). Default: close. */
  flips?: 'close' | 'free';
  /** Edges longer than this many times `edgeLength` are split. Default: 4/3. */
  splitAbove?: number;
  /** Edges shorter than this many times `edgeLength` go. Default: 4/5. */
  collapseBelow?: number;
  /** No triangle may turn by this many degrees or more in one step. Default: 90. */
  maxTurn?: number;
  /** How far each round moves a vertex, from 0 to 1. Default: 0.2. */
  strength?: number;
}

export interface SmoothOptions extends CheckOptions {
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
  /** What vertices do at edges with more than two triangles, as for `borders`. Default: fixed. */
  branching?: 'fixed' | 'free' | 'slide';
  /** What vertices do where neighbours disagree about the outside. Default: fixed. */
  conflicting?: 'fixed' | 'free' | 'slide';
  /** What vertices of triangles without area do. Default: fixed. */
  flat?: 'fixed' | 'free' | 'slide';
  /** For `slide`: vertices stay where the line bends by more than this many degrees. Default: 60. */
  maxBend?: number;
  /** Stop when no vertex moves by more than this in a round. Default: 0. */
  stopBelow?: number;
}

export interface SubdivideOptions extends CheckOptions, LimitOptions {
  /** Each level makes four triangles out of one. Default: 1. */
  levels?: number;
  /** Round the shape (Loop subdivision) instead of only adding triangles. Default: true. */
  smooth?: boolean;
  /** Leave open rims where they are instead of rounding them. Default: false. */
  keepBorders?: boolean;
  /** Vertices where the surface is not a simple one stay in place (`keep`) or are an error (`stop`). Default: keep. */
  irregular?: 'keep' | 'stop';
}

export interface OffsetOptions extends CheckOptions, LimitOptions {
  /** Vertices whose faces point in opposite directions have no clear way to go: `stop` with an error, or let them `stay`. Default: stop. */
  unclear?: 'stop' | 'stay';
  /** How to look for places where the result cuts itself: `exact`, only by the `boxes` around the triangles, which finds too many and leaves out neighbours, or not at all (`none`). Default: exact. */
  crossings?: 'exact' | 'boxes' | 'none';
  /** Give an error when the result cuts itself. Default: false. */
  stopOnCrossing?: boolean;
  /** The normals of the result: new ones for each of its `layers`, those of the `source`, or `none`. Default: layers. */
  normals?: 'layers' | 'source' | 'none';
}

export interface ThickenOptions extends OffsetOptions {
  /** The number the new side walls get in `materials`. Default: that of the triangle at the rim. */
  wallMaterial?: number;
  /** Whether the side walls have `sharp` edges or vertices `shared` with the plate. Default: sharp. */
  walls?: 'sharp' | 'shared';
}

export interface WeldOptions extends CheckOptions {
  /** All vertices at one place give their normal, UV and colour, and not only the first. Default: false. */
  average?: boolean;
  /** Which double triangles stay: all (`keep`), or not those with the `same` side outside, or none with `any` side. Default: same. */
  duplicates?: 'keep' | 'same' | 'any';
  /** Triangles go when their area is not above this. -1 keeps even those without any. Default: 0. */
  flatBelow?: number;
  /** Keep vertices that no triangle uses. Default: false. */
  keepUnused?: boolean;
}

export interface OrientOptions extends CheckOptions {
  /** With `false`, faces only turn to the same side as their neighbours. Default: true. */
  outwards?: boolean;
}

export interface ExtractOptions extends CheckOptions, LimitOptions {
  /** Keep all vertices, so that their numbers stay the same. Default: false. */
  keepVertices?: boolean;
}

/** All settings need `fill`; without it, only `reject` works. */
export interface ShellOptions extends MeetOptions {
  /**
   * What counts as inside. Without it, every closed part counts as solid on
   * its own. `winding` takes the parts together as their triangles face, and
   * `parity` everything with an odd number of walls around it.
   */
  fill?: 'winding' | 'parity';
}

export interface VolumeOptions extends CheckOptions, LimitOptions {
  /** What happens to loose open pieces. Default: connect. */
  open?: 'connect' | 'ignore' | 'stop';
  /** Also return the space around everything, as a mesh that faces inwards. Default: false. */
  outside?: boolean;
  /** Faces that lie exactly on each other stay as many walls instead of one. Default: false. */
  keepStacks?: boolean;
}

export interface MergeOptions extends CheckOptions, LimitOptions {}

export interface MergeResult extends MeshData {
  /** The first vertex of each of the old meshes. */
  vertexStarts: Uint32Array;
  /** The first triangle of each of the old meshes. */
  triangleStarts: Uint32Array;
}

export interface CurvatureOptions extends CheckOptions {
  /** How the surface is shared out among the vertices. Default: voronoi. */
  areas?: 'voronoi' | 'barycentric';
  /** Places that bend less than this count as flat in `kinds`. Default: 1e-9. */
  flatBelow?: number;
  /** Also return `kinds`, `shapeIndex` and `curvedness`. Default: false. */
  details?: boolean;
}

export interface CurvatureDirectionOptions extends CheckOptions, LimitOptions {
  /** Look at the vertices within this many edges. Default: 1. */
  rings?: number;
  areas?: 'voronoi' | 'barycentric';
  /** Places whose two curvatures are nearly equal, up to this share, have no direction. Default: 0.000001. */
  roundBelow?: number;
}

export interface GeodesicOptions extends CheckOptions {
  /** The shortest way of all, and slower. */
  exact?: boolean;
  /** Only walk along the edges of the mesh. Default: false. */
  edgesOnly?: boolean;
  /** Whether the edges of triangles without area count (`keep`) or not (`skip`). Default: keep. */
  flat?: 'keep' | 'skip';
}

export interface PathOptions extends GeodesicOptions {
  /** Return a `SurfacePath` instead of only the points. Default: false. */
  details?: boolean;
}

/** A way along the surface. */
export interface SurfacePath {
  /** x, y, z per point. */
  points: Float64Array;
  /** How far each point is from the start. */
  along: Float64Array;
  distance: number;
  /** Where each point lies: 0 on a vertex, 1 on an edge, 2 in the middle of an edge, 3 in the middle of a triangle. */
  kinds: Uint8Array;
  /** Two numbers per point: both ends of the edge, or twice the vertex or triangle. */
  places: Uint32Array;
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

export interface ConnectOptions extends CheckOptions {
  /** Whether parts that share only a corner are one part (`corners`). Default: edges. */
  connectedBy?: 'edges' | 'corners';
}

export interface DeformOptions extends CheckOptions, LimitOptions {
  /** Only these vertices may follow. Default: all. */
  free?: Numbers;
  /** Whether short edges hold tighter (`length`). Default: equal. */
  weights?: 'equal' | 'length';
  /** The most steps of the solver. Default: 1024. */
  iterations?: number;
  /** Stop when the error is at most this share of the first one. Default: 1e-10. */
  tolerance?: number;
  /** Stop when the error is at most this. Default: 1e-12. */
  absoluteTolerance?: number;
}

export interface SegmentOptions extends CheckOptions, LimitOptions {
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

export interface SampleOptions extends CheckOptions {
  /** Which numbers place the points: one from each of many equal parts of the surface (`strata`), or the `halton` sequence. For points that keep apart, use `minDistance`. Default: strata. */
  pattern?: 'strata' | 'halton';
  /** No two samples are closer. There can then be fewer than asked for. */
  minDistance?: number;
  /** With `minDistance`: how often to look for a place for each sample. Default: 32. */
  attempts?: number;
  /** With `minDistance`: give an error when not all samples find a place. Default: false. */
  exactCount?: boolean;
}

export interface CollisionOptions extends CheckOptions {
  /** Triangles this close count as touching. Default: 0. */
  tolerance?: number;
  /** The same as a share of the size of the triangles. Default: 1e-9. */
  relativeTolerance?: number;
  /** Triangles in one plane count never (`ignore`), when they share area (`overlap`), or already when they `touch`. Default: overlap. */
  flat?: 'ignore' | 'overlap' | 'touch';
}

export interface ContactOptions extends CollisionOptions {
  /** Stops at the first contact, to learn quickly whether two meshes touch. Default: false. */
  first?: boolean;
}

export interface SelfCollisionOptions extends CollisionOptions {
  /** Which neighbours do not count: those that share a `corner`, those that share an `edge`, or `none`. Default: corner. */
  skip?: 'corner' | 'edge' | 'none';
}

export interface NeighborOptions extends CheckOptions, LimitOptions {
  /** How many edges away. Default: 1. */
  rings?: number;
  /** Instead: how far away. */
  distance?: number;
  /** Only the last ring, not the ones before it. Default: false. */
  only?: boolean;
  /** The vertex itself is in its own list, too. Default: false. */
  self?: boolean;
}

export interface OffsetResult extends MeshData {
  /** Pairs of triangles that cut each other in the result. Empty when it is clean. */
  crossings: Uint32Array;
  /** For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other, 255 only their boxes touch. */
  crossingKinds: Uint8Array;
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
  /** With `details`: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge, 6 a valley. */
  kinds?: Uint8Array;
  /** With `details`: from -1 (hollow) over 0 (saddle) to 1 (bump). */
  shapeIndex?: Float32Array;
  /** With `details`: how strongly the place bends in all. */
  curvedness?: Float32Array;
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
  /** From `distanceField` with `triangles`: the nearest triangle for each value. */
  triangles?: Uint32Array;
}

export interface FieldOptions extends CheckOptions, LimitOptions {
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
  /** Also return the nearest triangle for each value. Default: false. */
  triangles?: boolean;
}

export interface DistanceOptions extends CheckOptions, LimitOptions {
  /** Meshes this close count as touching. Default: 0. */
  tolerance?: number;
  /** Look for the nearest place without rounding on the way, and round only the result. Slower. Default: false. */
  exact?: boolean;
}

export interface CompareOptions extends CheckOptions, LimitOptions {
  /** Measure only from the first mesh to the second. The numbers for the way back are `NaN`. Default: false. */
  oneWay?: boolean;
}

export interface OrientedBoxOptions extends LimitOptions {
  /** Look along every face of the convex hull. It takes longer and finds a smaller box. Default: false. */
  tight?: boolean;
}

export interface MeasureOptions extends CheckOptions, LimitOptions {
  /** Also look for places where the mesh cuts or touches itself. Default: false. */
  crossings?: boolean;
}

export interface FeatureOptions extends CheckOptions {
  /** Default: sharp. */
  kind?: 'sharp' | 'materials' | 'uvs' | 'normals';
  /** In degrees. Default: 30. */
  angle?: number;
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

/** When a fit starts and stops. */
export interface FitLimits extends LimitOptions {
  /** Give an error when fewer points than this find a partner. */
  minPoints?: number;
  /** Stop when a step moves by no more than this and turns by no more than `minTurn`. Default: 0.00001. */
  minMove?: number;
  /** In degrees. Default: 0.0006. */
  minTurn?: number;
  /** Stop when the distance that is left is at most this. Default: 0.0000001. */
  stopBelow?: number;
  /** From which share on points on a line or in one place are refused. */
  degenerate?: number;
  /** Return the best turn for mirrored points instead of an error. Default: false. */
  allowMirrored?: boolean;
}

export interface AlignOptions extends CheckOptions, FitLimits {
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
  /** For `planes`: flat normals, the mesh's own smooth ones, or `either`: smooth ones where the mesh has them. Default: either. */
  normals?: 'flat' | 'smooth' | 'either';
  /** For `planes`: larger values take smaller, safer steps. */
  damping?: number;
  /** For `scaled`: the smallest size to try. */
  minScale?: number;
  /** For `scaled`: the largest size to try. */
  maxScale?: number;
  /** For `scaled`: whether a size outside of these limits is an error (`stop`) or is set to the limit (`clamp`). Default: stop. */
  scaleLimit?: 'stop' | 'clamp';
  /** For `scaled`: like `minMove`, the smallest change of size that counts, as a share. Default: 0.00001. */
  minScaleStep?: number;
  /** For `scaled`: how alike both shapes must be for a size to make sense. */
  minCorrelation?: number;
  /** For `planes`: give an error when one step would turn by more than this many degrees. Default: about 29. */
  maxTurnStep?: number;
  /** For `planes`: give an error when one step would move by more than this. Default: no limit. */
  maxMoveStep?: number;
  /** For `planes`: give an error when the surface holds the points in some direction by less than this share, as a plane does sideways. Default: 1e-12. */
  rank?: number;
}

export interface AlignPointsOptions extends FitLimits {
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
  /** Use at most this many points, or `Infinity` for all. */
  samples?: number;
  /** For `soft` and `both`: how to weaken points that do not fit. Default: huber. */
  robust?: 'none' | 'huber' | 'cauchy' | 'tukey';
  /** The distance from which `robust` weakens points. Default: 0.05. */
  robustSize?: number;
  /** With `scale`: the smallest size to try. */
  minScale?: number;
  /** With `scale`: the largest size to try. */
  maxScale?: number;
}

/** `limits` needs `scale`. */
export interface FitOptions extends LimitOptions {
  /** From which share on points on a line or in one place are refused. */
  degenerate?: number;
  /** With `scale`: the smallest size that counts. */
  minScale?: number;
  /** With `scale`: the largest size that counts. */
  maxScale?: number;
  /** With `scale`: whether a size outside of these limits is an error (`stop`) or is set to the limit (`clamp`). Default: stop. */
  scaleLimit?: 'stop' | 'clamp';
  /** With `scale`: how alike both shapes must be for a size to make sense. */
  minCorrelation?: number;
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

export interface ComparePointsOptions extends LimitOptions {
  /** Count only this share of the points, the nearest ones. Default: 1. */
  share?: number;
  /** Count only points that are no farther. */
  maxDistance?: number;
  /** Look at no more than this many points of each cloud. Default: all. */
  samples?: number;
  /** Also return which points belong together. Default: false. */
  pairs?: boolean;
}

/** Which points of two clouds are nearest to each other. */
export interface PointPairs {
  /** Two numbers per pair: the point, and the nearest one in the other cloud. */
  points: Uint32Array;
  distances: Float32Array;
  /** 0 for pairs that `share` or `maxDistance` left out. */
  used: Uint8Array;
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
  /** With `pairs`. */
  pairsAToB?: PointPairs;
  /** With `pairs`. */
  pairsBToA?: PointPairs;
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
  /** With `crossings`: pairs of triangles that meet where they should not. */
  crossings?: Uint32Array;
  /** With `crossings`, for each pair: 0 they cross, 1 they share area in one plane, 2 they only touch. */
  crossingKinds?: Uint8Array;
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
  /** Where triangles of two meshes lie in one plane: the area they share. */
  areas: { meshes: Uint32Array; triangles: Uint32Array; points: Float64Array }[];
  /** x, y, z of the places where triangles meet in a point only. */
  touches: Float64Array;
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

export interface PolygonOptions extends LimitOptions {
  /** `best` also works for faces with dents; `fan` is only right for faces without. Default: best. */
  method?: 'best' | 'fan';
  /** Accept faces that are not quite flat. Default: true. */
  bent?: boolean;
  /** With `bent: false`: faces whose corners are no farther than this from one plane still count as flat. */
  maxDent?: number;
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
  /** The root mean square distance that is left. For the method `planes`, straight to the surface. */
  rms: number;
  /** False when it stopped only because of `iterations`. */
  converged: boolean;
}

/** A list for each item, all in one array: list `i` is `offsets[i]` to `offsets[i + 1]`. */
export interface NeighborLists {
  offsets: Uint32Array;
  vertices: Uint32Array;
  /** How many edges away each of them is. Not there with a `distance`. */
  hops?: Uint32Array;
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

export interface UniquePointOptions extends LimitOptions {
  /** x, y, z per point. */
  normals?: Numbers;
  /** Normals up to this many degrees apart count as equal. Default: only the same numbers. */
  normalAngle?: number;
}

export interface OutlierOptions extends LimitOptions {
  /** How many neighbours count. Default: 16. */
  neighbors?: number;
  /** Points whose neighbours are this many standard deviations farther away than usual are outliers. Default: 2. */
  deviations?: number;
  /** Instead: points with fewer than `neighbors` others within this distance are outliers. */
  distance?: number;
}

export interface TriangulateOptions extends LimitOptions {
  /** Add points until no angle is smaller than this many degrees. */
  minAngle?: number;
  /** Add points until no triangle is larger. */
  maxArea?: number;
  /** Lines inside the outline that must become edges: x, y of both ends. */
  lines?: Numbers;
  /** With `minAngle` or `maxArea`: the most points to add. */
  maxPoints?: number;
  /** With `minAngle` or `maxArea`: give an error when they cannot be reached. Default: false. */
  strict?: boolean;
}

export interface TriangulatePointsOptions extends LimitOptions {
  /** Whether repeated points count once (`merge`) or are an error (`stop`). Default: merge. */
  duplicates?: 'merge' | 'stop';
}

export interface HullOptions {
  /** Points that are not numbers are an error (`stop`) or left out (`skip`). Default: stop. */
  invalid?: 'stop' | 'skip';
  /** Whether repeated points count once (`merge`) or are an error (`stop`). Default: merge. */
  duplicates?: 'merge' | 'stop';
}

export interface ReadOptions extends LimitOptions {
  /** Faces with more than three corners in OBJ and PLY files: `cut` them well, make a `fan`, which is only right for faces without dents, or give an error (`stop`). Default: cut. */
  polygons?: 'cut' | 'fan' | 'stop';
  /** Join equal vertices of an STL file. Default: false. */
  weld?: boolean;
  /** Give an error where only some vertices have a normal, UV or colour, or a UV has a third number, instead of leaving them out. Default: false. */
  strict?: boolean;
  /** Accept bytes after the end of the mesh. Default: false. */
  ignoreTrailing?: boolean;
}

/** With `details`. */
export interface ReconstructResult extends MeshData {
  /** The points that shape each vertex, and how much: vertex v has those from `offsets[v]` to `offsets[v + 1]`. Colours of a scan move to the surface this way. */
  sources: { offsets: Uint32Array; points: Uint32Array; weights: Float64Array };
  /** How far the points are from the surface: the root mean square, and the largest. */
  rms: number;
  max: number;
}

export interface ReconstructOptions extends LimitOptions {
  /** Return a `ReconstructResult`. Default: false. */
  details?: boolean;
  /** How many points shape each place. Default: 12. */
  neighbors?: number;
  /** Points that are farther away than this do not count. Default: found from the cloud. */
  radius?: number;
  /** How fast the influence of a point fades with its distance. Default: 0.15. */
  falloff?: number;
  /** Grid steps of free space around the cloud. Default: 2.5. */
  padding?: number;
  /** Repeated points count once (`merge`), all count (`keep`), or they are an error (`stop`). Default: merge. */
  duplicates?: 'merge' | 'keep' | 'stop';
  /** Take the surface at this signed distance from the points. Default: 0. */
  level?: number;
  /** The size to work with when all points are at one place. Default: 1. */
  degenerateScale?: number;
}

export interface NormalOptions {
  /** Default: 16. */
  neighbors?: number;
  /** All normals point away from this place, for example one inside the shape. */
  awayFrom?: Numbers;
  /** All normals point to this place, for example the scanner. */
  towards?: Numbers;
  /** Leave each normal on the side where it falls, which can differ between neighbours. Default: false. */
  unoriented?: boolean;
}

export interface DownsampleOptions extends LimitOptions {
  /** What stays of each cube: the `average`, the point `nearest` to it, or the `first` one. Default: average. */
  keep?: 'average' | 'nearest' | 'first';
  /** A corner of the grid. Default: 0, 0, 0. */
  origin?: Numbers;
}

export interface FlatMesh {
  /** x, y per point. */
  points: Float64Array;
  indices: Uint32Array;
  /** For each edge of each triangle, from corner to corner: 0 inside, 1 on the outline, 2 on the first hole and so on, -1 on the first of the `lines` and so on. */
  edges: Int32Array;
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
