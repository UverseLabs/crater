/**
 * Crater without a worker: every call returns its result at once. Use it in
 * scripts and in workers of your own; on a page it would hold up drawing.
 */
import init, * as wasm from '../wasm/crater_js.js';
import { BooleanEngine, MeshHandle, Merger } from '../wasm/crater_js.js';
import { asCraterError, checkClosed, checkMesh, contourLayers, finishRepair, floats, layerPoints, meshReport, nearestPoints, rayHits, read, simplifyTarget, splitResult, take } from './decode.ts';
import { scalesEvenly, transformed } from './matrix.ts';
import { boxOf, doubles, fieldSize, pointsOf, shapes, uints, type Shapes } from './arguments.ts';
import { CraterError } from './types.ts';
import type {
  AlignOptions, Alignment, AllRayHits, BooleanOptions, BooleanResult, Contour, Curvature, DeformResult, Field, FieldOptions, FileFormat, FlatMesh,
  LoadOptions, MeshComparison, MeshData, MeshDistance, MeshReport, NearestPoints, NeighborLists, Numbers, OffsetResult, Operand, OrientedBox,
  OutlierOptions, Plane, PointNeighbors, RayHits, ReducedPoints, RemeshOptions, RepairOptions, RepairResult, SimplifyOptions, SmoothOptions,
  SplitOptions, SplitResult, SubdivideOptions, SurfaceSamples, TriangleLabels, TriangulateOptions,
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
        const placed = this.#place(operand, temporary);
        if (!options.allowOpen) checkClosed(placed.handle, name, 'allowOpen');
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

  // New meshes from one mesh

  /** Even triangles of one size. Sharp edges, holes, UVs, colours and materials stay. */
  remesh(mesh: MeshData, { edgeLength, iterations = 5, sharpAngle = 30 }: RemeshOptions): MeshData {
    return run(() => this.#handle(mesh).remesh(edgeLength, iterations, sharpAngle));
  }

  /** Takes noise and steps out of the surface. */
  smooth(mesh: MeshData, { iterations = 10, keepVolume = true }: SmoothOptions = {}): MeshData {
    return run(() => this.#handle(mesh).smooth(iterations, keepVolume));
  }

  /** More triangles, and a rounder shape. */
  subdivide(mesh: MeshData, { levels = 1, smooth = true }: SubdivideOptions = {}): MeshData {
    return run(() => this.#handle(mesh).subdivide(levels, smooth));
  }

  /** Moves the surface outwards, or inwards with a negative distance. */
  offset(mesh: MeshData, distance: number): OffsetResult {
    return run(() => this.#handle(mesh).offset(distance));
  }

  /** Makes a closed plate out of an open surface. `side` says where the new material goes. */
  thicken(mesh: MeshData, thickness: number, side: 'both' | 'front' | 'back' = 'both'): OffsetResult {
    return run(() => this.#handle(mesh).thicken(thickness, side));
  }

  /** Joins equal vertices, or all that are closer than `distance`, and removes flat and double triangles. */
  weld(mesh: MeshData, distance = 0): MeshData {
    return run(() => this.#handle(mesh).weld(distance));
  }

  /** Turns all faces outwards. `flipped` counts the triangles that changed. */
  orient(mesh: MeshData): MeshData & { flipped: number } {
    return run(() => this.#handle(mesh).orient());
  }

  /** Puts several meshes into one, without cutting them. */
  merge(meshes: Operand[]): MeshData {
    return run(() => {
      const merger = new Merger();
      const temporary: MeshHandle[] = [];
      try {
        for (const mesh of meshes) {
          const placed = this.#place(mesh, temporary);
          merger.add(placed.handle, placed.matrix);
        }
        return merger.finish();
      } finally {
        for (const handle of temporary) handle.free();
      }
    });
  }

  /** Only the triangles with these numbers. */
  extract(mesh: MeshData, triangles: Numbers): MeshData {
    return run(() => this.#handle(mesh).extract(uints(triangles)));
  }

  /** Moves some vertices to `targets` (x, y, z each); the surface follows smoothly. Vertices that should not move need a target, too. */
  deform(mesh: MeshData, vertices: Numbers, targets: Numbers): DeformResult {
    return run(() => this.#handle(mesh).deform(uints(vertices), floats(targets)));
  }

  /** Only what can be seen from outside: joins parts that overlap and removes everything within. The mesh must be closed, and no connected part may cut through itself. */
  outerShell(mesh: MeshData): MeshData {
    return run(() => this.#handle(mesh).outerShell());
  }

  /** One mesh for each connected part. */
  separate(mesh: MeshData): MeshData[] {
    return run(() => this.#handle(mesh).separate());
  }

  /** One closed mesh for each space that the surface encloses. */
  volumes(mesh: MeshData): MeshData[] {
    return run(() => this.#handle(mesh).volumes());
  }

  /** The parts of the surface between neighbouring levels of `values`, one value per vertex. */
  isobands(mesh: MeshData, values: Numbers, levels: Numbers): (MeshData | null)[] {
    return run(() => this.#handle(mesh).isobands(doubles(values), doubles(levels)));
  }

  // Knowledge about a mesh

  /** The connected part that each triangle belongs to. */
  components(mesh: MeshData): TriangleLabels {
    return run(() => this.#handle(mesh).components());
  }

  /** Divides the surface along edges that are sharper than `angle` degrees. */
  segment(mesh: MeshData, angle = 30): TriangleLabels {
    return run(() => this.#handle(mesh).segment(angle));
  }

  /** How strongly the surface bends at each vertex. */
  curvature(mesh: MeshData): Curvature {
    return run(() => this.#handle(mesh).curvature());
  }

  /** The way along the surface from the nearest of the `sources` (vertices) to every vertex. Without `exact` it is faster and up to a few percent longer. */
  geodesicDistances(mesh: MeshData, sources: Numbers, { exact = false }: { exact?: boolean } = {}): Float32Array {
    return run(() => this.#handle(mesh).geodesics(uints(sources), exact));
  }

  /** The shortest way along the surface between two vertices: x, y, z per point. `null` when the vertices are not connected. */
  geodesicPath(mesh: MeshData, from: number, to: number): Float64Array | null {
    return run(() => this.#handle(mesh).geodesicPath(from, to) ?? null);
  }

  /** The triangles of two meshes that touch or cut each other, as pairs: first mesh, second mesh. */
  collisions(a: Operand, b: Operand): Uint32Array {
    return this.#pair(a, b, (a, placeA, b, placeB) => a.collisions(placeA, b, placeB));
  }

  /** The triangles of one mesh that cut each other, as pairs. */
  selfCollisions(mesh: MeshData): Uint32Array {
    return run(() => this.#handle(mesh).selfCollisions());
  }

  /** The lines where two meshes cut each other. */
  intersectionLines(a: Operand, b: Operand): Contour[] {
    return this.#pair(a, b, (a, placeA, b, placeB) => contourLayers(a.crossingLines(placeA, b, placeB))[0]);
  }

  /** The lines where a mesh cuts itself. */
  selfIntersectionLines(mesh: MeshData): Contour[] {
    return run(() => contourLayers(this.#handle(mesh).selfCrossingLines())[0]);
  }

  /** The smallest distance between two meshes, and where it is. */
  distance(a: Operand, b: Operand): MeshDistance {
    return this.#pair(a, b, (a, placeA, b, placeB) => a.distance(placeA, b, placeB));
  }

  /** How different two surfaces are, for example before and after `simplify`. `detail` squared points are measured on every triangle. */
  compare(a: Operand, b: Operand, detail = 2): MeshComparison {
    return this.#pair(a, b, (a, placeA, b, placeB) => a.compare(placeA, b, placeB, detail));
  }

  /** The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP registration). */
  align(source: Numbers | MeshData, target: MeshData, { method = 'planes', start = IDENTITY, iterations = 50 }: AlignOptions = {}): Alignment {
    return run(() => this.#handle(target).align(pointsOf(source), method, floats(start), iterations));
  }

  /** The edges that are sharper than `angle` degrees: x, y, z of both ends, ready for `LineSegments`. */
  sharpEdges(mesh: MeshData, angle = 30): Float32Array {
    return run(() => this.#handle(mesh).sharpEdges(angle));
  }

  /** The rims of holes and of open surfaces. */
  openEdges(mesh: MeshData): Contour[] {
    return run(() => contourLayers(this.#handle(mesh).openEdges())[0]);
  }

  /** The lines where `values`, one per vertex, reach each of the levels. */
  isolines(mesh: MeshData, values: Numbers, levels: Numbers): Contour[][] {
    return run(() => contourLayers(this.#handle(mesh).isolines(doubles(values), doubles(levels))));
  }

  /** A smooth normal for every vertex: x, y, z. */
  vertexNormals(mesh: MeshData): Float32Array {
    return run(() => this.#handle(mesh).vertexNormals());
  }

  /** The flat normal of every triangle: x, y, z. */
  faceNormals(mesh: MeshData): Float32Array {
    return run(() => this.#handle(mesh).faceNormals());
  }

  /** Points spread evenly over the surface. The same `seed` gives the same points. */
  sampleSurface(mesh: MeshData, count: number, seed = 0): SurfaceSamples {
    return run(() => this.#handle(mesh).sample(count, seed));
  }

  /** The distance from each point (x, y, z) to the closed mesh, negative inside. */
  signedDistances(mesh: MeshData, points: Numbers): Float32Array {
    return run(() => this.#handle(mesh).signedDistances(floats(points)));
  }

  /** The distance to the mesh on a grid around it. */
  distanceField(mesh: MeshData, { size = [64, 64, 64], padding, signed = true }: FieldOptions = {}): Field {
    return run(() => {
      const handle = this.#handle(mesh);
      if (signed) checkClosed(handle, 'The mesh', 'signed: false');
      return handle.distanceField(uints(size), padding ?? boxOf(mesh) / 10, signed);
    });
  }

  /** The vertices near each vertex: within a number of edges (`rings`), or within a `distance`. */
  vertexNeighbors(mesh: MeshData, { rings = 1, distance }: { rings?: number; distance?: number } = {}): NeighborLists {
    return run(() => this.#handle(mesh).neighbors(rings, distance));
  }

  /** Every triangle on each ray, not only the first. A ray through an edge hits the triangles on both sides. `rays` as for `raycast`. */
  raycastAll(mesh: MeshData, rays: Numbers, maxDistance = Infinity): AllRayHits {
    return run(() => this.#handle(mesh).raycastAll(floats(rays), maxDistance));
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
  convexHull(points: Numbers | MeshData): MeshData {
    return run(() => wasm.convexHull(pointsOf(points)));
  }

  /** The corners of the convex outline around flat points (x, y), counterclockwise, as numbers of the points. */
  convexHull2d(points: Numbers): Uint32Array {
    return run(() => wasm.convexHull2d(floats(points)));
  }

  /** The space that one convex shape covers while it moves over another. Shapes that are not convex count as their hull. */
  minkowskiSum(a: Numbers | MeshData, b: Numbers | MeshData): MeshData {
    return run(() => wasm.minkowski(pointsOf(a), pointsOf(b), false));
  }

  /** All differences between points of two convex shapes. It contains the origin exactly when the shapes touch. */
  minkowskiDifference(a: Numbers | MeshData, b: Numbers | MeshData): MeshData {
    return run(() => wasm.minkowski(pointsOf(a), pointsOf(b), true));
  }

  /** The surface where a field has the value `level`. Smaller values are inside. */
  levelSet(field: Field, level = 0): MeshData {
    return run(() => wasm.levelSet(doubles(field.values), fieldSize(field), doubles(field.min), doubles(field.max), level));
  }

  /** A surface through scanned points. `normals` point outwards. `resolution` is the number of grid steps per side. */
  reconstruct(points: Numbers, normals: Numbers, resolution = 64): MeshData {
    return run(() => wasm.reconstruct(floats(points), floats(normals), resolution));
  }

  /** The box that fits points or a mesh best. `tight` takes longer and finds a smaller one. */
  orientedBox(points: Numbers | MeshData, { tight = false }: { tight?: boolean } = {}): OrientedBox {
    return run(() => wasm.orientedBox(pointsOf(points), tight));
  }

  /** Triangles for a flat outline. `outline` and each of the `holes` hold x, y per corner. */
  triangulate(outline: Numbers, holes: Numbers[] = [], { minAngle, maxArea }: TriangulateOptions = {}): FlatMesh {
    return run(() => {
      const rings = [outline, ...holes];
      return wasm.triangulate(Float64Array.from(rings.flatMap((ring) => Array.from(ring))), Uint32Array.from(rings, (ring) => ring.length / 2), minAngle, maxArea);
    });
  }

  /** A box, sphere, cylinder, torus or another shape, closed, with normals and, except for the sphere, UVs. */
  shape<K extends keyof Shapes>(kind: K, options?: Shapes[K]): MeshData {
    return run(() => {
      const { sizes = [], segments = [], path = [], caps = true } = shapes[kind]((options ?? {}) as never);
      return wasm.makeShape(kind, floats(sizes), uints(segments), floats(path), caps);
    });
  }

  // Point clouds: x, y, z per point

  /** The nearest points of the cloud for each query: a `count` of them, or all within a `distance`. */
  pointNeighbors(points: Numbers, queries: Numbers = points, { count = 1, distance }: { count?: number; distance?: number } = {}): PointNeighbors {
    return run(() => wasm.pointNeighbors(floats(points), floats(queries), count, distance));
  }

  /** A normal for every point, from its neighbours. With `awayFrom`, a place inside, all of them point outwards. */
  estimateNormals(points: Numbers, { neighbors = 16, awayFrom = [] }: { neighbors?: number; awayFrom?: Numbers } = {}): Float32Array {
    return run(() => wasm.estimateNormals(floats(points), neighbors, floats(awayFrom)));
  }

  /** One averaged point for every cube of this size. */
  downsample(points: Numbers, size: number): ReducedPoints {
    return run(() => wasm.downsample(floats(points), size));
  }

  /** The cloud without repeated points. */
  uniquePoints(points: Numbers): ReducedPoints {
    return run(() => wasm.uniquePoints(floats(points)));
  }

  /** The numbers of the points that are far away from the others. */
  outliers(points: Numbers, { neighbors = 16, deviations = 2, distance }: OutlierOptions = {}): Uint32Array {
    return run(() => wasm.outliers(floats(points), neighbors, distance, deviations));
  }

  // Files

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

  /** `temporary` gets the handles that the caller has to free. */
  #place(operand: Operand, temporary: MeshHandle[]): { handle: MeshHandle; matrix: Float32Array } {
    const placed = 'mesh' in operand ? operand : { mesh: operand, matrix: IDENTITY };
    if (placed.matrix.length !== 16) throw new CraterError('a matrix has 16 numbers');
    if (scalesEvenly(placed.matrix)) return { handle: this.#handle(placed.mesh), matrix: floats(placed.matrix) };
    // The engine takes no stretching or shearing, so that goes into a copy.
    const handle = create(transformed(placed.mesh, placed.matrix));
    temporary.push(handle);
    return { handle, matrix: IDENTITY };
  }

  #pair<T>(a: Operand, b: Operand, work: (a: MeshHandle, placeA: Float32Array, b: MeshHandle, placeB: Float32Array) => T): T {
    return run(() => {
      const temporary: MeshHandle[] = [];
      try {
        const [left, right] = [this.#place(a, temporary), this.#place(b, temporary)];
        return work(left.handle, left.matrix, right.handle, right.matrix);
      } finally {
        for (const handle of temporary) handle.free();
      }
    });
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
