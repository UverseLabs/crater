/**
 * Mesh geometry in the background. Every function returns a promise; the work
 * runs in one worker that starts with the first call. Where there are no
 * workers, as in Node, it runs in place.
 */
import { forWorker, mapMeshes, type MeshRef, type Reply, type Request } from './protocol.ts';
import type { Shapes } from './arguments.ts';
import { CraterError, load, type Crater } from './sync.ts';
import type {
  BooleanOptions, BooleanResult, CheckOptions, ContainsOptions, Contour, FileFormat, LoadOptions, MeshData, MeshReport, NearestPoints,
  Numbers, Operand, PathOptions, Plane, RayHits, ReadOptions, RepairOptions, RepairResult, SimplifyOptions, SliceOptions, SplitOptions, SplitResult, SurfacePath,
} from './types.ts';

export * from './types.ts';
export type { Shapes } from './arguments.ts';

type Method = Exclude<keyof Crater, 'release'>;

interface Backend {
  call(method: Method, args: unknown[]): Promise<unknown>;
  release(mesh: MeshData): void;
}

export interface ConfigureOptions extends LoadOptions {
  /** `false` runs everything on the calling thread. A function starts the worker your own way: it must load `@uverse.dev/crater`'s worker file. */
  worker?: boolean | (() => Worker);
}

let settings: ConfigureOptions = {};
let backend: Promise<Backend> | undefined;

/** Call this before anything else, and only when the defaults do not fit. */
export function configure(options: ConfigureOptions): void {
  if (backend) throw new CraterError('configure must be called before the first operation');
  settings = options;
}

/** Starts the worker and downloads the WebAssembly file now, so that the first operation does not wait. */
export async function ready(): Promise<void> {
  await connect();
}

function connect(): Promise<Backend> {
  if (!backend) {
    const starting = start();
    backend = starting;
    // A failed download can be tried again.
    starting.catch(() => backend === starting && (backend = undefined));
  }
  return backend;
}

async function start(): Promise<Backend> {
  if (settings.worker !== false && typeof Worker !== 'undefined') {
    const worker = await startWorker();
    if (worker) return worker;
  }
  const crater = await load(settings);
  return {
    call: async (method, args) => (crater[method] as (...args: unknown[]) => unknown)(...args),
    release: (mesh) => crater.release(mesh),
  };
}

function openWorker(): Worker {
  if (typeof settings.worker === 'function') return settings.worker();
  const here = new URL(import.meta.url);
  if (here.origin === globalThis.location?.origin) {
    // Bundlers look for exactly this form, and for no other mention of the file.
    return new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  }
  // A page may not start a worker from another site, such as a CDN, but its own worker may import one.
  const file = here.href.replace(/[^/]*$/, 'worker.js');
  const local = URL.createObjectURL(new Blob([`import ${JSON.stringify(file)}`], { type: 'text/javascript' }));
  return new Worker(local, { type: 'module' });
}

/** Resolves to nothing when the page does not allow the worker, for example through its security policy. */
function startWorker(): Promise<Backend | undefined> {
  return new Promise((resolve) => {
    let worker: Worker;
    try {
      worker = openWorker();
    } catch {
      return resolve(undefined);
    }
    const send = (request: Request) => worker.postMessage(request);
    const waiting = new Map<number, { resolve(value: unknown): void; reject(error: Error): void }>();
    const ids = new WeakMap<MeshData, number>();
    const gone = new FinalizationRegistry<number>((id) => send({ forget: id }));
    let last = 0;
    let started = false;

    const stop = (reason: CraterError) => {
      worker.terminate();
      backend = undefined;
      for (const { reject } of waiting.values()) reject(reason);
      waiting.clear();
    };
    const handler: Backend = {
      call: (method, args) =>
        new Promise((done, reject) => {
          const id = ++last;
          const sent: MeshData[] = [];
          const encoded = mapMeshes(args, (value): MeshRef | undefined => {
            if (!('positions' in value)) return undefined;
            const mesh = value as MeshData;
            const known = ids.get(mesh);
            if (known !== undefined) return { $mesh: known };
            const { positions, indices, normals, tangents, uvs, colors, materials } = mesh;
            ids.set(mesh, ++last);
            sent.push(mesh);
            return { $mesh: last, data: { positions, indices, normals, tangents, uvs, colors, materials } };
          }) as unknown[];
          waiting.set(id, { resolve: done, reject });
          try {
            send({ id, method, args: encoded });
          } catch (error) {
            waiting.delete(id);
            for (const mesh of sent) ids.delete(mesh);
            return reject(new CraterError(String(error)));
          }
          for (const mesh of sent) gone.register(mesh, ids.get(mesh)!, mesh);
        }),
      release: (mesh) => {
        const id = ids.get(mesh);
        if (id === undefined) return;
        ids.delete(mesh);
        gone.unregister(mesh);
        send({ forget: id });
      },
    };

    worker.onmessage = ({ data: reply }: MessageEvent<Reply>) => {
      if ('ready' in reply) {
        started = true;
        return resolve(handler);
      }
      if ('failed' in reply) {
        worker.terminate();
        return resolve(undefined);
      }
      const call = waiting.get(reply.id);
      waiting.delete(reply.id);
      if ('value' in reply) return call?.resolve(reply.value);
      const error = new CraterError(reply.error.message, reply.error.code);
      call?.reject(error);
      // The memory of a crashed instance cannot be trusted. The next call starts a new worker.
      if (error.code === 'crashed') stop(error);
    };
    worker.onerror = (event) => {
      event.preventDefault?.();
      if (started) return stop(new CraterError(`The worker stopped: ${event.message}`, 'crashed'));
      worker.terminate();
      resolve(undefined);
    };
    send({ load: forWorker(settings) });
  });
}

const call = async <T>(method: Method, ...args: unknown[]) => (await connect()).call(method, args) as Promise<T>;

/** The volume of all meshes together. */
export const union = (mesh: Operand, others: Operand | Operand[], options?: BooleanOptions) => call<BooleanResult>('union', mesh, others, options);

/** `mesh` without the volume of the others. */
export const subtract = (mesh: Operand, others: Operand | Operand[], options?: BooleanOptions) => call<BooleanResult>('subtract', mesh, others, options);

/** The volume that all meshes share. */
export const intersect = (mesh: Operand, others: Operand | Operand[], options?: BooleanOptions) => call<BooleanResult>('intersect', mesh, others, options);

/** Joins loose triangles, removes duplicates, fills holes and turns every face outwards. */
export const repair = (mesh: MeshData, options?: RepairOptions) => call<RepairResult>('repair', mesh, options);

/** Fewer triangles for nearly the same shape. Keeps UVs, colours and materials, and looks up the normals again. */
export const simplify = (mesh: MeshData, options: SimplifyOptions) => call<MeshData>('simplify', mesh, options);

/** Cuts the mesh in two along a plane. */
export const split = (mesh: MeshData, plane: Plane, options?: SplitOptions) => call<SplitResult>('split', mesh, plane, options);

/** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
export function slice(mesh: MeshData, plane: Plane, options?: SliceOptions): Promise<Contour[]>;
export function slice(mesh: MeshData, planes: { points: Numbers[]; normal: Numbers }, options?: SliceOptions): Promise<Contour[][]>;
export function slice(mesh: MeshData, planes: object, options?: SliceOptions): Promise<Contour[] | Contour[][]> {
  return call('slice', mesh, planes, options);
}

/** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. */
export const raycast = (mesh: MeshData, rays: Numbers, maxDistance?: number, options?: CheckOptions) => call<RayHits>('raycast', mesh, rays, maxDistance, options);

/** The nearest place on the surface for each point (x, y, z). */
export const closestPoints = (mesh: MeshData, points: Numbers, options?: CheckOptions) => call<NearestPoints>('closestPoints', mesh, points, options);

/** 1 for each point (x, y, z) inside the closed mesh, 0 for the others, and with `onSurface` 2 for those on its surface. */
export const contains = (mesh: MeshData, points: Numbers, options?: ContainsOptions) => call<Uint8Array>('contains', mesh, points, options);

/** Whether the mesh is closed, its faults, size, area and volume. */
export const inspect = (mesh: MeshData) => call<MeshReport>('inspect', mesh);

/** The method of the same name in `Crater`, in the worker. */
const operation = <K extends Method>(name: K) => (...args: Parameters<Crater[K]>): Promise<ReturnType<Crater[K]>> => call(name, ...args);

/** Even triangles of one size. Sharp edges, holes, UVs, colours and materials stay. */
export const remesh = /* @__PURE__ */ operation('remesh');

/** Takes noise and steps out of the surface. */
export const smooth = /* @__PURE__ */ operation('smooth');

/** More triangles, and a rounder shape. */
export const subdivide = /* @__PURE__ */ operation('subdivide');

/** Moves the surface outwards, or inwards with a negative distance. */
export const offset = /* @__PURE__ */ operation('offset');

/** Makes a closed plate out of an open surface. `side` says where the new material goes. */
export const thicken = /* @__PURE__ */ operation('thicken');

/** Joins equal vertices, or all that are closer than `distance`, and removes flat and double triangles. The first vertex gives its normal, UV and colour, or all of them the `average`. */
export const weld = /* @__PURE__ */ operation('weld');

/** Turns all faces outwards, or with `outwards: false` only to the same side as their neighbours. `flipped` counts the triangles that changed. */
export const orient = /* @__PURE__ */ operation('orient');

/** Puts several meshes into one, without cutting them. */
export const merge = /* @__PURE__ */ operation('merge');

/** Only the triangles with these numbers. */
export const extract = /* @__PURE__ */ operation('extract');

/** Moves some vertices to `targets` (x, y, z each); the surface follows smoothly. Vertices that should not move need a target, too. */
export const deform = /* @__PURE__ */ operation('deform');

/** Only what can be seen from outside: joins parts that overlap and removes everything within. The mesh must be closed, and no connected part may cut through itself. */
export const outerShell = /* @__PURE__ */ operation('outerShell');

/** One mesh for each connected part. */
export const separate = /* @__PURE__ */ operation('separate');

/** One closed mesh for each space that the surface encloses. Loose open pieces go into the space around them, or with `open` they are left out (`ignore`) or an error (`stop`). */
export const volumes = /* @__PURE__ */ operation('volumes');

/** The parts of the surface between neighbouring levels of `values`, one value per vertex. */
export const isobands = /* @__PURE__ */ operation('isobands');

/** The connected part that each triangle belongs to. */
export const components = /* @__PURE__ */ operation('components');

/** Divides the surface along edges that are sharper than an angle in degrees, and where the options say. */
export const segment = /* @__PURE__ */ operation('segment');

/** How strongly the surface bends at each vertex. `areas` is how the surface is shared out among the vertices. */
export const curvature = /* @__PURE__ */ operation('curvature');

/** The way along the surface from the nearest of the `sources` (vertices) to every vertex. Without `exact` it is faster and up to a few percent longer. */
export const geodesicDistances = /* @__PURE__ */ operation('geodesicDistances');

/** The shortest way along the surface between two vertices: x, y, z per point. `null` when the vertices are not connected. With `exact: false` it is faster and up to a few percent longer. */
export function geodesicPath(mesh: MeshData, from: number, to: number, options: PathOptions & { details: true }): Promise<SurfacePath | null>;
export function geodesicPath(mesh: MeshData, from: number, to: number, options?: PathOptions & { details?: false }): Promise<Float64Array | null>;
export function geodesicPath(mesh: MeshData, from: number, to: number, options?: PathOptions): Promise<SurfacePath | Float64Array | null>;
export function geodesicPath(mesh: MeshData, from: number, to: number, options?: PathOptions): Promise<SurfacePath | Float64Array | null> {
  return call('geodesicPath', mesh, from, to, options);
}

/** The triangles of two meshes that touch or cut each other, as pairs: first mesh, second mesh. */
export const collisions = /* @__PURE__ */ operation('collisions');

/** Like `collisions`, with the points where each pair meets. */
export const contacts = /* @__PURE__ */ operation('contacts');

/** The triangles of one mesh that cut each other, as pairs. */
export const selfCollisions = /* @__PURE__ */ operation('selfCollisions');

/** The lines where two meshes cut each other. */
export const intersectionLines = /* @__PURE__ */ operation('intersectionLines');

/** The lines where a mesh cuts itself. */
export const selfIntersectionLines = /* @__PURE__ */ operation('selfIntersectionLines');

/** The smallest distance between two meshes, and where it is. */
export const distance = /* @__PURE__ */ operation('distance');

/** How different two surfaces are, for example before and after `simplify`. `detail` squared points are measured on every triangle. */
export const compare = /* @__PURE__ */ operation('compare');

/** The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP registration). */
export const align = /* @__PURE__ */ operation('align');

/** The edges that are sharper than `angle` degrees: x, y, z of both ends, ready for `LineSegments`. */
export const sharpEdges = /* @__PURE__ */ operation('sharpEdges');

/** The rims of holes and of open surfaces, in the direction of the triangles along them. */
export const openEdges = /* @__PURE__ */ operation('openEdges');

/** The lines where `values`, one per vertex, reach each of the levels. */
export const isolines = /* @__PURE__ */ operation('isolines');

/** A smooth normal for every vertex: x, y, z. `weights` says which faces count more: large ones (`area`), wide corners (`angle`), or none (`equal`). Default: area. */
export const vertexNormals = /* @__PURE__ */ operation('vertexNormals');

/** The flat normal of every triangle: x, y, z. */
export const faceNormals = /* @__PURE__ */ operation('faceNormals');

/** Points spread evenly over the surface. The same `seed` gives the same points. */
export const sampleSurface = /* @__PURE__ */ operation('sampleSurface');

/** The distance from each point (x, y, z) to the closed mesh, negative inside. */
export const signedDistances = /* @__PURE__ */ operation('signedDistances');

/** The distance to the mesh on a grid around it. */
export const distanceField = /* @__PURE__ */ operation('distanceField');

/** The vertices near each vertex: within a number of edges (`rings`), or within a `distance`. */
export const vertexNeighbors = /* @__PURE__ */ operation('vertexNeighbors');

/** Every triangle on each ray, not only the first. A ray through an edge hits the triangles on both sides. `rays` as for `raycast`. */
export const raycastAll = /* @__PURE__ */ operation('raycastAll');

/** The smallest convex mesh around points or around a mesh. */
export const convexHull = /* @__PURE__ */ operation('convexHull');

/** The corners of the convex outline around flat points (x, y), counterclockwise, as numbers of the points. */
export const convexHull2d = /* @__PURE__ */ operation('convexHull2d');

/** The space that one convex shape covers while it moves over another. Shapes that are not convex count as their hull. */
export const minkowskiSum = /* @__PURE__ */ operation('minkowskiSum');

/** All differences between points of two convex shapes. It contains the origin exactly when the shapes touch. */
export const minkowskiDifference = /* @__PURE__ */ operation('minkowskiDifference');

/** The surface where a field has the value `level`. Smaller values are inside. */
export const levelSet = /* @__PURE__ */ operation('levelSet');

/** A surface through scanned points. `normals` point outwards. `resolution` is the number of grid steps per side. */
export const reconstruct = /* @__PURE__ */ operation('reconstruct');

/** The box that fits points or a mesh best. `tight` takes longer and finds a smaller one. */
export const orientedBox = /* @__PURE__ */ operation('orientedBox');

/** Triangles for a flat outline. `outline` and each of the `holes` hold x, y per corner. */
export const triangulate = /* @__PURE__ */ operation('triangulate');

/** The nearest points of the cloud for each query: a `count` of them, or all within a `distance`. */
export const pointNeighbors = /* @__PURE__ */ operation('pointNeighbors');

/** A normal for every point, from its neighbours. `awayFrom` or `towards` a place says which way they point. */
export const estimateNormals = /* @__PURE__ */ operation('estimateNormals');

/** One averaged point for every cube of this size. */
export const downsample = /* @__PURE__ */ operation('downsample');

/** The cloud without repeated points. With `normals`, points at one place only count as repeated when their normals are equal, too. */
export const uniquePoints = /* @__PURE__ */ operation('uniquePoints');

/** The numbers of the points that are far away from the others. */
export const outliers = /* @__PURE__ */ operation('outliers');

/** Writes new positions into the mesh. For animated meshes: rays and nearest points then go on without preparing the mesh again. */
export async function moveVertices(mesh: MeshData, positions: Numbers = mesh.positions): Promise<void> {
  await call('moveVertices', mesh, positions);
  // The worker has a copy.
  if (positions !== mesh.positions) mesh.positions.set(positions);
}

/** A box, sphere, cylinder, torus or another shape, closed, with normals and, except for the sphere, UVs. */
export const shape = <K extends keyof Shapes>(kind: K, options?: Shapes[K]) => call<MeshData>('shape', kind, options);

/** Opens an STL, OBJ or PLY file. */
export const readMesh = (file: ArrayBuffer | Uint8Array, options?: ReadOptions) => call<MeshData>('readMesh', file, options);

/** The bytes of a file. `stl` and `ply` are the binary forms. */
export const writeMesh = (mesh: MeshData, format: FileFormat, options?: CheckOptions) => call<Uint8Array>('writeMesh', mesh, format, options);

/** Frees what was prepared for a mesh. Needed only after changing its arrays, or to free memory early. */
export async function release(mesh: MeshData): Promise<void> {
  if (backend) (await backend).release(mesh);
}

/**
 * Several Booleans in a row: the first mesh, and what to do with each of
 * the next ones. All surfaces are cut at once where that works, and one
 * after the other where it does not. With any of the settings of
 * `MeetOptions`, only all at once.
 */
export const booleanChain = /* @__PURE__ */ operation('booleanChain');

/**
 * An approximate Boolean for shapes that need no sharp edges: both meshes
 * become distances on a grid, and the result gets a whole new surface,
 * without UVs, colours or materials. Details below one grid step are lost.
 */
export const fieldBoolean = /* @__PURE__ */ operation('fieldBoolean');

/** Turns every triangle around, so that inside and outside change places. Normals turn, too. */
export const flip = /* @__PURE__ */ operation('flip');

/**
 * Regions that grow from start triangles, up to sharp edges and to each
 * other. `labels` gives each start triangle a number; by default 0, 1, 2 …
 * Triangles that no region reaches get -1, or with `rest` regions of their own.
 */
export const segmentFrom = /* @__PURE__ */ operation('segmentFrom');

/** The directions in which the surface bends least and most at each vertex, from the vertices within a number of edges (`rings`). */
export const curvatureDirections = /* @__PURE__ */ operation('curvatureDirections');

/** For every vertex the nearest of the `sources` (vertices) along the surface, as its place in the list. -1 where none can be reached. */
export const nearestSources = /* @__PURE__ */ operation('nearestSources');

/** The lines where any two of several meshes cut each other, joined into one net. */
export const intersectionNetwork = /* @__PURE__ */ operation('intersectionNetwork');

/** Cuts the lines where two meshes cross into the triangles of both, and removes nothing. Rounding can leave new triangles without area. Both results stand where the meshes are placed. */
export const imprint = /* @__PURE__ */ operation('imprint');

/** The same for a mesh that cuts itself. */
export const selfImprint = /* @__PURE__ */ operation('selfImprint');

/** The movement that lays one point cloud onto another, without a mesh. */
export const alignPoints = /* @__PURE__ */ operation('alignPoints');

/** The movement that brings point 0 of one list to point 0 of the other, 1 to 1, and so on, as well as possible. */
export const fitPoints = /* @__PURE__ */ operation('fitPoints');

/** Lines along `sharp` and open edges, or along the borders of `materials`, `uvs` or `normals`, with the corners where they meet and the patches of surface between them. */
export const featureLines = /* @__PURE__ */ operation('featureLines');

/** Every edge once: x, y, z of both ends, ready for `LineSegments`. */
export const edges = /* @__PURE__ */ operation('edges');

/** The three neighbours of every triangle, across its first, second and third edge. -1 where there is none or more than one. */
export const triangleNeighbors = /* @__PURE__ */ operation('triangleNeighbors');

/** More numbers than `inspect`: centre of mass, edge lengths, parts, tunnels and faults. */
export const measure = /* @__PURE__ */ operation('measure');

/** How often the closed surface goes around each point (x, y, z): 0 outside, 1 inside, 2 where two parts overlap, -1 where the faces point inwards. */
export const windingNumbers = /* @__PURE__ */ operation('windingNumbers');

/** Triangles between loose flat points (x, y), as few narrow ones as possible (Delaunay): three numbers of points per triangle. */
export const triangulatePoints = /* @__PURE__ */ operation('triangulatePoints');

/** A mesh from faces with any number of corners, as other programs export them. */
export const fromPolygons = /* @__PURE__ */ operation('fromPolygons');

/** How far two clouds are from each other. `share` counts only the nearest points, for example 0.9 of them, and `maxDistance` only those that are no farther. */
export const comparePoints = /* @__PURE__ */ operation('comparePoints');

/** The centre, box and spread of a cloud, and how many places its points have. */
export const measurePoints = /* @__PURE__ */ operation('measurePoints');
