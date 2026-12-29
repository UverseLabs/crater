/**
 * Crater without a worker: every call returns its result at once. Use it in
 * scripts and in workers of your own; on a page it would hold up drawing.
 */
import init, * as wasm from '../wasm/crater_js.js';
import { BooleanEngine, Group, MeshHandle, Merger } from '../wasm/crater_js.js';
import { asCraterError, checkClosed, checkDefects, checkMesh, contourLayers, finishRepair, floats, layerPoints, meshReport, nearestPoints, rayHits, read, simplifyTarget, splitResult, take } from './decode.ts';
import { scalesEvenly, transformed } from './matrix.ts';
import { alignment, boxOf, cloudAlignment, doubles, fieldSize, mending, pointsOf, sheetsOf, shapes, signRule, uints, type Shapes } from './arguments.ts';
import { extras, none, without } from './settings.ts';
import { CraterError } from './types.ts';
import type {
  AlignOptions, AlignPointsOptions, Alignment, AllRayHits, BooleanOperation, BooleanOptions, BooleanResult, BooleanStep, ChainOptions, CheckOptions, CollisionOptions, CompareOptions, ContainsOptions,
  ComparePointsOptions, ConnectOptions, ContactOptions, Contacts, Contour, Curvature, CurvatureDirectionOptions, CurvatureDirections, CurvatureOptions, DeformOptions, DeformResult,
  DistanceOptions, DownsampleOptions, ExtractOptions, FeatureLines, FeatureOptions, Field, FieldBooleanOptions, FieldOptions, FileFormat, FitOptions, FlatMesh,
  GeodesicOptions, HullOptions, ImprintResult, LevelOptions, LimitOptions, LoadOptions, MeasureOptions, MeetLineOptions, MeetOptions, MergeOptions, MergeResult, MeshComparison, MeshData,
  MeshDistance, MeshMeasures, MeshNetwork, MeshReport, NearestPoints, NeighborLists, NeighborOptions, NormalOptions, Numbers, OffsetOptions, OffsetResult, Operand,
  OrientOptions, OrientedBox, OrientedBoxOptions, OutlierOptions, PathOptions, Plane, PointComparison, PointFit, PointNeighbors, PointReport, PolygonMesh, PolygonOptions, Polygons, RayHits,
  ReadOptions, ReconstructOptions, ReconstructResult, ReducedPoints, RemeshOptions, RepairOptions, RepairResult, SampleOptions, SegmentOptions, SelfCollisionOptions, SelfMeetLineOptions, SelfMeetOptions,
  SheetOptions, ShellOptions, SimplifyOptions, SliceOptions, SmoothOptions, SplitOptions, SplitResult, SubdivideOptions, SurfacePath, SurfaceSamples, ThickenOptions,
  TriangleLabels, TriangulateOptions, TriangulatePointsOptions, UniquePointOptions, VolumeOptions, WeldOptions,
} from './types.ts';

export * from './types.ts';
export type { Shapes } from './arguments.ts';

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
        const placed = this.#place(operand, temporary, options);
        const sheet = sheetsOf(options.sheets, name === 'The first mesh')[name === 'The first mesh' ? 0 : 1];
        if (!options.allowOpen && !sheet) checkClosed(placed.handle, name, 'allowOpen');
        return placed;
      };
      try {
        const list = Array.isArray(others) ? others : [others];
        let left = place(mesh, 'The first mesh');
        let operands = new Uint16Array(left.handle.indices().length / 3);
        list.forEach((other, i) => {
          const right = place(other, list.length > 1 ? `Mesh ${i + 2}` : 'The second mesh');
          // Nothing is left to cut.
          if (!operands.length && operation !== 'union') return;
          const output = this.#engine.compute(operation, left.handle, left.matrix, right.handle, right.matrix, sheetsOf(options.sheets, i === 0));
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

  /**
   * Several Booleans in a row: the first mesh, and what to do with each of
   * the next ones. All surfaces are cut at once where that works, and one
   * after the other where it does not. With any of the settings of
   * `MeetOptions`, only all at once.
   */
  booleanChain(mesh: Operand, steps: BooleanStep[], { allowOpen, ...options }: ChainOptions = {}): BooleanResult {
    return run(() => {
      const settings = extras('booleanChain', options);
      const temporary: MeshHandle[] = [];
      const group = new Group();
      try {
        const all = [{ mesh, operation: undefined, sheet: false }, ...steps];
        const placed = all.map((step, i) => {
          const own = this.#place(step.mesh, temporary, options);
          if (!allowOpen && !step.sheet) checkClosed(own.handle, i ? `Mesh ${i + 1}` : 'The first mesh', 'allowOpen');
          group.add(own.handle, own.matrix, step.operation, step.sheet ?? false);
          return own;
        });
        if (steps.length) {
          try {
            const { operands, ...result } = group.chain(settings) as MeshData & { operands: Uint32Array };
            return { ...result, operands: Uint16Array.from(operands) };
          } catch (error) {
            // The other way knows none of the settings.
            if (asCraterError(error).code === 'crashed' || Object.keys(settings).length) throw error;
          }
        }
        let left = placed[0];
        let operands = new Uint16Array(left.handle.indices().length / 3);
        steps.forEach(({ operation, sheet }, i) => {
          if (!operands.length && operation !== 'union') return;
          const right = placed[i + 1];
          const output = this.#engine.compute(operation, left.handle, left.matrix, right.handle, right.matrix, Uint8Array.of(0, sheet ? 1 : 0));
          const handle = output.take()!;
          temporary.push(handle);
          const before = operands;
          operands = Uint16Array.from(output.origins(), (from) => (from === 0xffffffff ? i + 1 : before[from]));
          output.free();
          left = { handle, matrix: IDENTITY };
        });
        if (steps.length) return { ...read(left.handle), operands };
        return { ...transformed('mesh' in mesh ? mesh.mesh : mesh, 'mesh' in mesh ? mesh.matrix : IDENTITY), operands };
      } finally {
        group.free();
        for (const handle of temporary) handle.free();
      }
    });
  }

  /**
   * An approximate Boolean for shapes that need no sharp edges: both meshes
   * become distances on a grid, and the result gets a whole new surface,
   * without UVs, colours or materials. Details below one grid step are lost.
   */
  fieldBoolean(operation: BooleanOperation, a: Operand, b: Operand, { resolution = 64, sheets, allowOpen, ...options }: FieldBooleanOptions = {}): MeshData {
    return this.#pair(a, b, options, (a, placeA, b, placeB) => {
      const open = sheetsOf(sheets, true);
      if (!allowOpen && !open[0]) checkClosed(a, 'The first mesh', 'allowOpen');
      if (!allowOpen && !open[1]) checkClosed(b, 'The second mesh', 'allowOpen');
      return this.#engine.field(operation, a, placeA, b, placeB, resolution, open);
    });
  }

  /** Joins loose triangles, removes duplicates, fills holes and turns every face outwards. */
  repair(mesh: MeshData, options?: RepairOptions): RepairResult {
    return run(() => {
      const { all, fill, stitch, settings } = mending(options);
      return finishRepair(this.#handle(mesh, options).repair(fill, stitch, settings), all, create);
    });
  }

  /** Fewer triangles for nearly the same shape. Keeps UVs, colours and materials, and looks up the normals again. */
  simplify(mesh: MeshData, { ratio, triangles, ...rest }: SimplifyOptions): MeshData {
    return run(() => take(this.#handle(mesh, rest).simplify(...simplifyTarget({ ratio, triangles }), extras('simplify', rest))));
  }

  /** Cuts the mesh in two along a plane. */
  split(mesh: MeshData, plane: Plane, { cap = true, capMaterial = 0, ...rest }: SplitOptions = {}): SplitResult {
    return run(() => {
      const handle = this.#handle(mesh, rest);
      if (cap) checkClosed(handle, 'The mesh', 'cap: false');
      return splitResult(handle.split(Float64Array.from(plane.point), Float64Array.from(plane.normal), cap, capMaterial, extras('split', rest)));
    });
  }

  /** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
  slice(mesh: MeshData, plane: Plane, options?: SliceOptions): Contour[];
  slice(mesh: MeshData, planes: { points: Numbers[]; normal: Numbers }, options?: SliceOptions): Contour[][];
  slice(mesh: MeshData, planes: Plane | { points: Numbers[]; normal: Numbers }, options?: SliceOptions): Contour[] | Contour[][] {
    return run(() => {
      const points = layerPoints('points' in planes ? planes.points : [planes.point]);
      const layers = contourLayers(this.#handle(mesh, options).slice(points, Float64Array.from(planes.normal), extras('slice', options)));
      return 'points' in planes ? layers : layers[0];
    });
  }

  /** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. */
  raycast(mesh: MeshData, rays: Numbers, maxDistance = Infinity, options?: CheckOptions): RayHits {
    return run(() => (none('raycast', options), rayHits(this.#handle(mesh, options).raycast(floats(rays), maxDistance))));
  }

  /** The nearest place on the surface for each point (x, y, z). */
  closestPoints(mesh: MeshData, points: Numbers, options?: CheckOptions): NearestPoints {
    return run(() => (none('closestPoints', options), nearestPoints(this.#handle(mesh, options).closest(floats(points)))));
  }

  /** 1 for each point (x, y, z) inside the closed mesh, 0 for the others, and with `onSurface` 2 for those on its surface. */
  contains(mesh: MeshData, points: Numbers, options?: ContainsOptions): Uint8Array {
    return run(() => this.#handle(mesh, options).contains(floats(points), extras('contains', options)));
  }

  /** Whether the mesh is closed, its faults, size, area and volume. */
  inspect(mesh: MeshData): MeshReport {
    return run(() => meshReport(this.#handle(mesh).inspect()));
  }

  // New meshes from one mesh

  /** Even triangles of one size. Sharp edges, holes, UVs, colours and materials stay. */
  remesh(mesh: MeshData, { edgeLength, iterations = 5, sharpAngle = 30, ...rest }: RemeshOptions): MeshData {
    return run(() => this.#handle(mesh, rest).remesh(edgeLength, iterations, sharpAngle, extras('remesh', rest)));
  }

  /** Takes noise and steps out of the surface. */
  smooth(mesh: MeshData, { iterations = 10, keepVolume = true, ...rest }: SmoothOptions = {}): MeshData {
    return run(() => this.#handle(mesh, rest).smooth(iterations, keepVolume, extras('smooth', rest)));
  }

  /** More triangles, and a rounder shape. */
  subdivide(mesh: MeshData, { levels = 1, smooth = true, ...rest }: SubdivideOptions = {}): MeshData {
    return run(() => this.#handle(mesh, rest).subdivide(levels, smooth, extras('subdivide', rest)));
  }

  /** Moves the surface outwards, or inwards with a negative distance. */
  offset(mesh: MeshData, distance: number, options?: OffsetOptions): OffsetResult {
    return run(() => this.#handle(mesh, options).offset(distance, extras('offset', options)));
  }

  /** Makes a closed plate out of an open surface. `side` says where the new material goes. */
  thicken(mesh: MeshData, thickness: number, side: 'both' | 'front' | 'back' = 'both', options?: ThickenOptions): OffsetResult {
    return run(() => this.#handle(mesh, options).thicken(thickness, side, extras('thicken', options)));
  }

  /** Joins equal vertices, or all that are closer than `distance`, and removes flat and double triangles. The first vertex gives its normal, UV and colour, or all of them the `average`. */
  weld(mesh: MeshData, distance = 0, options?: WeldOptions): MeshData {
    return run(() => this.#handle(mesh, options).weld(distance, extras('weld', options)));
  }

  /** Turns all faces outwards, or with `outwards: false` only to the same side as their neighbours. `flipped` counts the triangles that changed. */
  orient(mesh: MeshData, options?: OrientOptions): MeshData & { flipped: number } {
    return run(() => this.#handle(mesh, options).orient(extras('orient', options)));
  }

  /** Turns every triangle around, so that inside and outside change places. Normals turn, too. */
  flip(mesh: MeshData, options?: CheckOptions): MeshData {
    return run(() => (none('flip', options), this.#handle(mesh, options).flip()));
  }

  /** Puts several meshes into one, without cutting them. */
  merge(meshes: Operand[], options?: MergeOptions): MergeResult {
    return run(() => {
      const settings = extras('merge', options);
      const merger = new Merger();
      const temporary: MeshHandle[] = [];
      try {
        for (const mesh of meshes) {
          const placed = this.#place(mesh, temporary, options);
          merger.add(placed.handle, placed.matrix);
        }
        return merger.finish(settings);
      } finally {
        for (const handle of temporary) handle.free();
      }
    });
  }

  /** Only the triangles with these numbers. */
  extract(mesh: MeshData, triangles: Numbers, options?: ExtractOptions): MeshData {
    return run(() => this.#handle(mesh, options).extract(uints(triangles), extras('extract', options)));
  }

  /** Moves some vertices to `targets` (x, y, z each); the surface follows smoothly. Vertices that should not move need a target, too. */
  deform(mesh: MeshData, vertices: Numbers, targets: Numbers, options?: DeformOptions): DeformResult {
    return run(() => this.#handle(mesh, options).deform(uints(vertices), floats(targets), extras('deform', options)));
  }

  /** Only what can be seen from outside: joins parts that overlap and removes everything within. The mesh must be closed, and no connected part may cut through itself. */
  outerShell(mesh: MeshData, options?: ShellOptions): MeshData {
    return run(() => this.#handle(mesh, options).outerShell(extras('outerShell', options)));
  }

  /** One mesh for each connected part. */
  separate(mesh: MeshData, options?: ConnectOptions): MeshData[] {
    return run(() => this.#handle(mesh, options).separate(extras('separate', options)));
  }

  /** One closed mesh for each space that the surface encloses. Loose open pieces go into the space around them, or with `open` they are left out (`ignore`) or an error (`stop`). */
  volumes(mesh: MeshData, options?: VolumeOptions): MeshData[] {
    return run(() => this.#handle(mesh, options).volumes(extras('volumes', options)));
  }

  /** The parts of the surface between neighbouring levels of `values`, one value per vertex. */
  isobands(mesh: MeshData, values: Numbers, levels: Numbers, options?: CheckOptions & LimitOptions): (MeshData | null)[] {
    return run(() => this.#handle(mesh, options).isobands(doubles(values), doubles(levels), extras('isobands', options)));
  }

  // Knowledge about a mesh

  /** The connected part that each triangle belongs to. */
  components(mesh: MeshData, options?: ConnectOptions): TriangleLabels {
    return run(() => this.#handle(mesh, options).components(extras('components', options)));
  }

  /** Divides the surface along edges that are sharper than an angle in degrees, and where the options say. */
  segment(mesh: MeshData, options: number | SegmentOptions = {}): TriangleLabels {
    const { angle = 30, ...rest } = typeof options === 'number' ? { angle: options } : options;
    return run(() => this.#handle(mesh, rest).segment(angle, extras('segment', rest)));
  }

  /**
   * Regions that grow from start triangles, up to sharp edges and to each
   * other. `labels` gives each start triangle a number; by default 0, 1, 2 …
   * Triangles that no region reaches get -1, or with `rest` regions of their own.
   */
  segmentFrom(mesh: MeshData, triangles: Numbers, { labels, angle = 30, rest = false, ...options }: SegmentOptions & { labels?: Numbers; rest?: boolean } = {}): TriangleLabels {
    return run(() => this.#handle(mesh, options).segmentFrom(uints(triangles), uints(labels ?? Array.from(triangles, (_, i) => i)), angle, rest, extras('segmentFrom', options)));
  }

  /** How strongly the surface bends at each vertex. `areas` is how the surface is shared out among the vertices. */
  curvature(mesh: MeshData, options?: CurvatureOptions): Curvature {
    return run(() => this.#handle(mesh, options).curvature(extras('curvature', options)));
  }

  /** The directions in which the surface bends least and most at each vertex, from the vertices within a number of edges (`rings`). */
  curvatureDirections(mesh: MeshData, { rings = 1, ...rest }: CurvatureDirectionOptions = {}): CurvatureDirections {
    return run(() => this.#handle(mesh, rest).curvatureDirections(rings, extras('curvatureDirections', rest)));
  }

  /** The way along the surface from the nearest of the `sources` (vertices) to every vertex. Without `exact` it is faster and up to a few percent longer. */
  geodesicDistances(mesh: MeshData, sources: Numbers, { exact = false, ...rest }: GeodesicOptions = {}): Float32Array {
    return run(() => this.#handle(mesh, rest).geodesics(uints(sources), exact, extras('geodesicDistances', rest)));
  }

  /** The shortest way along the surface between two vertices: x, y, z per point. `null` when the vertices are not connected. With `exact: false` it is faster and up to a few percent longer. */
  geodesicPath(mesh: MeshData, from: number, to: number, options: PathOptions & { details: true }): SurfacePath | null;
  geodesicPath(mesh: MeshData, from: number, to: number, options?: PathOptions & { details?: false }): Float64Array | null;
  geodesicPath(mesh: MeshData, from: number, to: number, options?: PathOptions): SurfacePath | Float64Array | null;
  geodesicPath(mesh: MeshData, from: number, to: number, { exact = true, details = false, ...rest }: PathOptions = {}): SurfacePath | Float64Array | null {
    return run(() => {
      const path: SurfacePath | null = this.#handle(mesh, rest).geodesicPath(from, to, exact, extras('geodesicPath', rest));
      return details ? path : (path?.points ?? null);
    });
  }

  /** For every vertex the nearest of the `sources` (vertices) along the surface, as its place in the list. -1 where none can be reached. */
  nearestSources(mesh: MeshData, sources: Numbers, options?: GeodesicOptions): Int32Array {
    return run(() => this.#handle(mesh, options).nearestSources(uints(sources), extras('nearestSources', options)));
  }

  /** The triangles of two meshes that touch or cut each other, as pairs: first mesh, second mesh. */
  collisions(a: Operand, b: Operand, options?: CollisionOptions): Uint32Array {
    return this.#pair(a, b, options, (a, placeA, b, placeB) => a.collisions(placeA, b, placeB, extras('collisions', options)));
  }

  /** Like `collisions`, with the points where each pair meets. */
  contacts(a: Operand, b: Operand, options?: ContactOptions): Contacts {
    return this.#pair(a, b, options, (a, placeA, b, placeB) => a.contacts(placeA, b, placeB, extras('contacts', options)));
  }

  /** The triangles of one mesh that cut each other, as pairs. */
  selfCollisions(mesh: MeshData, options?: SelfCollisionOptions): Uint32Array {
    return run(() => this.#handle(mesh, options).selfCollisions(extras('selfCollisions', options)));
  }

  /** The lines where two meshes cut each other. */
  intersectionLines(a: Operand, b: Operand, options?: MeetLineOptions): Contour[] {
    return this.#pair(a, b, options, (a, placeA, b, placeB) => contourLayers(a.crossingLines(placeA, b, placeB, extras('intersectionLines', options)))[0]);
  }

  /** The lines where a mesh cuts itself. */
  selfIntersectionLines(mesh: MeshData, options?: SelfMeetLineOptions): Contour[] {
    return run(() => contourLayers(this.#handle(mesh, options).selfCrossingLines(extras('selfIntersectionLines', options)))[0]);
  }

  /** The lines where any two of several meshes cut each other, joined into one net. */
  intersectionNetwork(meshes: Operand[], options?: MeetOptions): MeshNetwork {
    return run(() => {
      const settings = extras('intersectionNetwork', options);
      const temporary: MeshHandle[] = [];
      const group = new Group();
      try {
        for (const mesh of meshes) {
          const { handle, matrix } = this.#place(mesh, temporary, options);
          group.add(handle, matrix, undefined, false);
        }
        return group.lines(settings);
      } finally {
        group.free();
        for (const handle of temporary) handle.free();
      }
    });
  }

  /** Cuts the lines where two meshes cross into the triangles of both, and removes nothing. Rounding can leave new triangles without area. Both results stand where the meshes are placed. */
  imprint(a: Operand, b: Operand, options?: MeetOptions): [ImprintResult, ImprintResult] {
    // In one common space the engine can work with exact points.
    const [first, second] = [a, b].map((operand) => ('mesh' in operand ? transformed(operand.mesh, operand.matrix) : operand));
    return this.#pair(first, second, options, (a, placeA, b, placeB) => a.imprint(placeA, b, placeB, extras('imprint', options)));
  }

  /** The same for a mesh that cuts itself. */
  selfImprint(mesh: MeshData, options?: SelfMeetOptions): ImprintResult {
    return run(() => this.#handle(mesh, options).selfImprint(extras('selfImprint', options)));
  }

  /** The smallest distance between two meshes, and where it is. */
  distance(a: Operand, b: Operand, options?: DistanceOptions): MeshDistance {
    return this.#pair(a, b, options, (a, placeA, b, placeB) => a.distance(placeA, b, placeB, extras('distance', options)));
  }

  /** How different two surfaces are, for example before and after `simplify`. `detail` squared points are measured on every triangle. */
  compare(a: Operand, b: Operand, detail = 2, options?: CompareOptions): MeshComparison {
    return this.#pair(a, b, options, (a, placeA, b, placeB) => a.compare(placeA, b, placeB, detail, extras('compare', options)));
  }

  /** The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP registration). */
  align(source: Numbers | MeshData, target: MeshData, options?: AlignOptions): Alignment {
    return run(() => this.#handle(target, options).align(pointsOf(source), ...alignment(options)));
  }

  /** The movement that lays one point cloud onto another, without a mesh. */
  alignPoints(source: Numbers | MeshData, target: Numbers | MeshData, options: AlignPointsOptions = {}): Alignment {
    return run(() => {
      const [points, goal] = [pointsOf(source), pointsOf(target)];
      const { method, start, iterations, settings } = cloudAlignment(options);
      const fit = (method: string, start: Float32Array): Alignment => wasm.alignPoints(points, goal, method, start, iterations, settings);
      if (method !== 'both') return fit(method, start);
      const rough = fit('boxes', start);
      if (options.scale) return rough;
      const fine = fit('soft', rough.matrix);
      return { ...fine, iterations: fine.iterations + rough.iterations };
    });
  }

  /** The movement that brings point 0 of one list to point 0 of the other, 1 to 1, and so on, as well as possible. */
  fitPoints(source: Numbers, target: Numbers, { weights, scale = false, ...rest }: FitOptions = {}): PointFit {
    return run(() => wasm.fitPoints(floats(source), floats(target), weights && floats(weights), scale, extras('fitPoints', rest, { scale })));
  }

  /** The edges that are sharper than `angle` degrees: x, y, z of both ends, ready for `LineSegments`. */
  sharpEdges(mesh: MeshData, angle = 30, options?: CheckOptions): Float32Array {
    return run(() => (none('sharpEdges', options), this.#handle(mesh, options).sharpEdges(angle)));
  }

  /** Lines along `sharp` and open edges, or along the borders of `materials`, `uvs` or `normals`, with the corners where they meet and the patches of surface between them. */
  featureLines(mesh: MeshData, { kind = 'sharp', angle = 30, ...rest }: FeatureOptions = {}): FeatureLines {
    return run(() => (none('featureLines', rest), this.#handle(mesh, rest).featureLines(kind, angle)));
  }

  /** Every edge once: x, y, z of both ends, ready for `LineSegments`. */
  edges(mesh: MeshData, options?: CheckOptions): Float32Array {
    return run(() => (none('edges', options), this.#handle(mesh, options).edges()));
  }

  /** The three neighbours of every triangle, across its first, second and third edge. -1 where there is none or more than one. */
  triangleNeighbors(mesh: MeshData, options?: CheckOptions): Int32Array {
    return run(() => (none('triangleNeighbors', options), this.#handle(mesh, options).triangleNeighbors()));
  }

  /** More numbers than `inspect`: centre of mass, edge lengths, parts, tunnels and faults. */
  measure(mesh: MeshData, options?: MeasureOptions): MeshMeasures {
    return run(() => this.#handle(mesh, options).measure(extras('measure', options)));
  }

  /** The rims of holes and of open surfaces, in the direction of the triangles along them. */
  openEdges(mesh: MeshData, options?: CheckOptions): Contour[] {
    return run(() => (none('openEdges', options), contourLayers(this.#handle(mesh, options).openEdges())[0]));
  }

  /** The lines where `values`, one per vertex, reach each of the levels. */
  isolines(mesh: MeshData, values: Numbers, levels: Numbers, options?: LevelOptions): Contour[][] {
    return run(() => contourLayers(this.#handle(mesh, options).isolines(doubles(values), doubles(levels), extras('isolines', options))));
  }

  /** A smooth normal for every vertex: x, y, z. `weights` says which faces count more: large ones (`area`), wide corners (`angle`), or none (`equal`). Default: area. */
  vertexNormals(mesh: MeshData, options?: CheckOptions & { weights?: 'area' | 'angle' | 'equal' }): Float32Array {
    return run(() => this.#handle(mesh, options).vertexNormals(extras('vertexNormals', options)));
  }

  /** The flat normal of every triangle: x, y, z. */
  faceNormals(mesh: MeshData, options?: CheckOptions): Float32Array {
    return run(() => (none('faceNormals', options), this.#handle(mesh, options).faceNormals()));
  }

  /** Points spread evenly over the surface. The same `seed` gives the same points. */
  sampleSurface(mesh: MeshData, count: number, seed = 0, options?: SampleOptions): SurfaceSamples {
    return run(() => this.#handle(mesh, options).sample(count, seed, extras('sampleSurface', options)));
  }

  /** The distance from each point (x, y, z) to the closed mesh, negative inside. */
  signedDistances(mesh: MeshData, points: Numbers, options?: SheetOptions): Float32Array {
    return run(() => this.#handle(mesh, options).signedDistances(floats(points), extras('signedDistances', options)));
  }

  /** How often the closed surface goes around each point (x, y, z): 0 outside, 1 inside, 2 where two parts overlap, -1 where the faces point inwards. */
  windingNumbers(mesh: MeshData, points: Numbers, options?: CheckOptions): Int32Array {
    return run(() => (none('windingNumbers', options), this.#handle(mesh, options).windingNumbers(floats(points))));
  }

  /** The distance to the mesh on a grid around it. */
  distanceField(mesh: MeshData, { size = [64, 64, 64], padding, signed = true, ...rest }: FieldOptions = {}): Field {
    return run(() => {
      const handle = this.#handle(mesh, rest);
      if (signed && signed !== 'sheet') checkClosed(handle, 'The mesh', 'signed: false');
      return handle.distanceField(uints(size), padding ?? boxOf(mesh) / 10, signRule(signed), extras('distanceField', rest));
    });
  }

  /** The vertices near each vertex: within a number of edges (`rings`), or within a `distance`. */
  vertexNeighbors(mesh: MeshData, { rings = 1, distance, only = false, ...rest }: NeighborOptions = {}): NeighborLists {
    return run(() => this.#handle(mesh, rest).neighbors(rings, distance, only, extras('vertexNeighbors', rest)));
  }

  /** Every triangle on each ray, not only the first. A ray through an edge hits the triangles on both sides. `rays` as for `raycast`. */
  raycastAll(mesh: MeshData, rays: Numbers, maxDistance = Infinity, options?: CheckOptions): AllRayHits {
    return run(() => (none('raycastAll', options), this.#handle(mesh, options).raycastAll(floats(rays), maxDistance)));
  }

  /** Writes new positions into the mesh. For animated meshes: rays and nearest points then go on without preparing the mesh again. */
  moveVertices(mesh: MeshData, positions: Numbers = mesh.positions): void {
    run(() => {
      const values = floats(positions);
      this.#handle(mesh).moveVertices(values);
      if (values !== mesh.positions) mesh.positions.set(values);
    });
  }

  // Meshes from other things

  /** The smallest convex mesh around points or around a mesh. */
  convexHull(points: Numbers | MeshData, options?: HullOptions): MeshData {
    return run(() => wasm.convexHull(pointsOf(points), extras('convexHull', options)));
  }

  /** The corners of the convex outline around flat points (x, y), counterclockwise, as numbers of the points. */
  convexHull2d(points: Numbers, options?: HullOptions): Uint32Array {
    return run(() => wasm.convexHull2d(floats(points), extras('convexHull2d', options)));
  }

  /** The space that one convex shape covers while it moves over another. Shapes that are not convex count as their hull. */
  minkowskiSum(a: Numbers | MeshData, b: Numbers | MeshData, options?: LimitOptions): MeshData {
    return run(() => wasm.minkowski(pointsOf(a), pointsOf(b), false, extras('minkowski', options)));
  }

  /** All differences between points of two convex shapes. It contains the origin exactly when the shapes touch. */
  minkowskiDifference(a: Numbers | MeshData, b: Numbers | MeshData, options?: LimitOptions): MeshData {
    return run(() => wasm.minkowski(pointsOf(a), pointsOf(b), true, extras('minkowski', options)));
  }

  /** The surface where a field has the value `level`. Smaller values are inside. */
  levelSet(field: Field, level = 0, options?: LimitOptions): MeshData {
    return run(() => wasm.levelSet(doubles(field.values), fieldSize(field), doubles(field.min), doubles(field.max), level, extras('levelSet', options)));
  }

  /** A surface through scanned points. `normals` point outwards. `resolution` is the number of grid steps per side. */
  reconstruct(points: Numbers, normals: Numbers, resolution: number | undefined, options: ReconstructOptions & { details: true }): ReconstructResult;
  reconstruct(points: Numbers, normals: Numbers, resolution?: number, options?: ReconstructOptions): MeshData;
  reconstruct(points: Numbers, normals: Numbers, resolution = 64, options?: ReconstructOptions): MeshData {
    return run(() => wasm.reconstruct(floats(points), floats(normals), resolution, extras('reconstruct', options)));
  }

  /** The box that fits points or a mesh best. `tight` takes longer and finds a smaller one. */
  orientedBox(points: Numbers | MeshData, { tight = false, ...rest }: OrientedBoxOptions = {}): OrientedBox {
    return run(() => wasm.orientedBox(pointsOf(points), tight, extras('orientedBox', rest, { tight })));
  }

  /** Triangles for a flat outline. `outline` and each of the `holes` hold x, y per corner. */
  triangulate(outline: Numbers, holes: Numbers[] = [], { minAngle, maxArea, lines = [], ...rest }: TriangulateOptions = {}): FlatMesh {
    return run(() => {
      if (minAngle === undefined && maxArea === undefined) without(rest, 'maxPoints strict', 'needs `minAngle` or `maxArea`');
      const rings = [outline, ...holes];
      return wasm.triangulate(Float64Array.from(rings.flatMap((ring) => Array.from(ring))), Uint32Array.from(rings, (ring) => ring.length / 2), minAngle, maxArea, doubles(lines), extras('triangulate', rest));
    });
  }

  /** Triangles between loose flat points (x, y), as few narrow ones as possible (Delaunay): three numbers of points per triangle. */
  triangulatePoints(points: Numbers, options?: TriangulatePointsOptions): Uint32Array {
    return run(() => wasm.triangulatePoints(doubles(points), extras('triangulatePoints', options)));
  }

  /** A mesh from faces with any number of corners, as other programs export them. */
  fromPolygons({ points, sizes, corners }: Polygons, options?: PolygonOptions): PolygonMesh {
    return run(() => wasm.fromPolygons(doubles(points), uints(sizes), uints(corners), extras('fromPolygons', options)));
  }

  /** A box, sphere, cylinder, torus or another shape, closed, with normals and, except for the sphere, UVs. */
  shape<K extends keyof Shapes>(kind: K, options?: Shapes[K]): MeshData {
    return run(() => {
      const { sizes = [], segments = [], path = [], caps = true } = shapes[kind]((options ?? {}) as never);
      return wasm.makeShape(kind, floats(sizes), uints(segments), floats(path), caps === true ? 'both' : caps || 'none');
    });
  }

  // Point clouds: x, y, z per point

  /** The nearest points of the cloud for each query: a `count` of them, or all within a `distance`. */
  pointNeighbors(points: Numbers, queries: Numbers = points, { count = 1, distance }: { count?: number; distance?: number } = {}): PointNeighbors {
    return run(() => wasm.pointNeighbors(floats(points), floats(queries), count, distance));
  }

  /** A normal for every point, from its neighbours. `awayFrom` or `towards` a place says which way they point. */
  estimateNormals(points: Numbers, { neighbors = 16, awayFrom, towards, ...rest }: NormalOptions = {}): Float32Array {
    return run(() => wasm.estimateNormals(floats(points), neighbors, floats(towards ?? awayFrom ?? []), !!towards, extras('estimateNormals', rest)));
  }

  /** One averaged point for every cube of this size. */
  downsample(points: Numbers, size: number, options?: DownsampleOptions): ReducedPoints {
    return run(() => wasm.downsample(floats(points), size, extras('downsample', options)));
  }

  /** The cloud without repeated points. With `normals`, points at one place only count as repeated when their normals are equal, too. */
  uniquePoints(points: Numbers, options?: UniquePointOptions): ReducedPoints {
    return run(() => wasm.uniquePoints(floats(points), extras('uniquePoints', options)));
  }

  /** The numbers of the points that are far away from the others. */
  outliers(points: Numbers, { neighbors = 16, deviations = 2, distance, ...rest }: OutlierOptions = {}): Uint32Array {
    return run(() => wasm.outliers(floats(points), neighbors, distance, deviations, extras('outliers', rest)));
  }

  /** How far two clouds are from each other. `share` counts only the nearest points, for example 0.9 of them, and `maxDistance` only those that are no farther. */
  comparePoints(a: Numbers | MeshData, b: Numbers | MeshData, options?: ComparePointsOptions): PointComparison {
    return run(() => wasm.comparePoints(pointsOf(a), pointsOf(b), extras('comparePoints', options)));
  }

  /** The centre, box and spread of a cloud, and how many places its points have. */
  measurePoints(points: Numbers): PointReport {
    return run(() => wasm.measurePoints(floats(points)));
  }

  // Files

  /** Opens an STL, OBJ or PLY file, or Crater's own format. */
  readMesh(file: ArrayBuffer | Uint8Array, options?: ReadOptions): MeshData {
    return run(() => take(MeshHandle.read(file instanceof Uint8Array ? file : new Uint8Array(file), extras('readMesh', options))));
  }

  /** The bytes of a file. `stl` and `ply` are the binary forms. `crater` is Crater's own format. */
  writeMesh(mesh: MeshData, format: FileFormat, options?: CheckOptions): Uint8Array {
    return run(() => (none('writeMesh', options), this.#handle(mesh, options).write(format)));
  }

  /** Frees what was prepared for a mesh. Needed only after changing its arrays, or to free memory early. */
  release(mesh: MeshData): void {
    this.#handles.get(mesh)?.free();
    this.#handles.delete(mesh);
  }

  /** `temporary` gets the handles that the caller has to free. */
  #place(operand: Operand, temporary: MeshHandle[], options?: CheckOptions): { handle: MeshHandle; matrix: Float32Array } {
    const placed = 'mesh' in operand ? operand : { mesh: operand, matrix: IDENTITY };
    if (placed.matrix.length !== 16) throw new CraterError('a matrix has 16 numbers');
    if (scalesEvenly(placed.matrix)) return { handle: this.#handle(placed.mesh, options), matrix: floats(placed.matrix) };
    // The engine takes no stretching or shearing, so that goes into a copy.
    const handle = create(transformed(placed.mesh, placed.matrix));
    temporary.push(handle);
    checkDefects(handle, options);
    return { handle, matrix: IDENTITY };
  }

  #pair<T>(a: Operand, b: Operand, options: CheckOptions | undefined, work: (a: MeshHandle, placeA: Float32Array, b: MeshHandle, placeB: Float32Array) => T): T {
    return run(() => {
      const temporary: MeshHandle[] = [];
      try {
        const [left, right] = [this.#place(a, temporary, options), this.#place(b, temporary, options)];
        return work(left.handle, left.matrix, right.handle, right.matrix);
      } finally {
        for (const handle of temporary) handle.free();
      }
    });
  }

  #handle(mesh: MeshData, options?: CheckOptions): MeshHandle {
    let handle = this.#handles.get(mesh);
    if (!handle) {
      handle = create(mesh);
      this.#handles.set(mesh, handle);
    }
    checkDefects(handle, options);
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
