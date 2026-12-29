/**
 * Every operation for three.js meshes. Three rules hold for all of them:
 *
 * - New meshes keep the place, the material and the name of the old one.
 *   Lengths that you pass in count in the mesh's own space, before its scale.
 * - Rays, points, planes, distances and lines are in world space.
 * - With `{ gpu }` the work runs on the GPU and the result comes back. The
 *   functions without this option exist on the CPU only.
 */
import { BufferAttribute, BufferGeometry, Matrix4, Mesh, Points, Quaternion, Vector2, Vector3, type Object3D, type Plane, type Ray, type Shape, type Vector3Like } from 'three';
import * as crater from './index.ts';
import type { CraterGpu } from './gpu.ts';
import { scalesEvenly, transformed } from './matrix.ts';
import { dataOf, materialsOf, moved, shared, show, toGeometry, toMeshData } from './three.ts';
import type {
  AlignOptions, AlignPointsOptions, BooleanOperation, CheckOptions, CollisionOptions, ComparePointsOptions, ConnectOptions, ContactOptions, Contour, Curvature, CurvatureDirectionOptions,
  CurvatureDirections, CurvatureOptions, DeformOptions, DistanceOptions, CompareOptions, ContainsOptions, OrientedBoxOptions, DownsampleOptions, ExtractOptions, FeatureOptions, Field, FieldBooleanOptions, FieldOptions,
  FitOptions, GeodesicOptions, HullOptions, LevelOptions, LimitOptions, MeasureOptions, MeetLineOptions, MeetOptions, MergeOptions, MeshComparison, MeshData, MeshMeasures, MeshReport,
  NeighborLists, NeighborOptions, NormalOptions, OffsetOptions, OrientOptions, OutlierOptions, PointComparison, PointReport, PolygonOptions, Polygons, ReadOptions,
  ReconstructOptions, RemeshOptions, SampleOptions, SegmentOptions, SelfCollisionOptions, SelfMeetLineOptions, SelfMeetOptions, Shapes, SheetOptions, ShellOptions, SliceOptions,
  SmoothOptions, SubdivideOptions, ThickenOptions, TriangleLabels, TriangulateOptions, TriangulatePointsOptions, UniquePointOptions, VolumeOptions, WeldOptions,
} from './index.ts';

/** Where the work runs. */
export interface Where {
  /** From `loadGpu`. Without it, the CPU works. */
  gpu?: CraterGpu;
}

export interface Hit {
  distance: number;
  /** In world space. */
  point: Vector3;
  /** The flat normal of the triangle, in world space. */
  normal: Vector3;
  /** The triangle. */
  faceIndex: number;
  object: Mesh;
}

export interface Nearest {
  distance: number;
  /** In world space. */
  point: Vector3;
  faceIndex: number;
  object: Mesh;
}

/** A line in world space. */
export interface Line {
  points: Vector3[];
  /** The last point connects to the first. */
  closed: boolean;
  /** What each piece between two points is, as in `Contour`. */
  kinds?: Uint8Array;
  /** The triangle under each piece, or for lines between two surfaces one triangle of each. */
  faceIndices?: Uint32Array;
}

/** A way along a surface. `kinds` and `places` are for the points, as in `SurfacePath`. */
export interface SurfaceLine extends Line {
  kinds: Uint8Array;
  places: Uint32Array;
  /** How far each point is from the start. */
  along: Float64Array;
  distance: number;
}

/** Points in world space: three.js vectors, the vertices of `Points` or a mesh, or plain x, y, z. */
export type PointSource = Vector3Like[] | Points | Mesh | Float32Array;

type List<T> = T | T[];
const all = <T>(list: List<T>) => (Array.isArray(list) ? list : [list]);

const flat = (points: Vector3Like[]) => Float32Array.from({ length: points.length * 3 }, (_, i) => points[Math.floor(i / 3)][(['x', 'y', 'z'] as const)[i % 3]]);

function vectors(values: ArrayLike<number>): Vector3[] {
  return Array.from({ length: values.length / 3 }, (_, i) => new Vector3(values[i * 3], values[i * 3 + 1], values[i * 3 + 2]));
}

function worldPoints(source: PointSource): Float32Array {
  if (source instanceof Float32Array) return source;
  if (Array.isArray(source)) return flat(source);
  source.updateWorldMatrix(true, false);
  const position = source.geometry.getAttribute('position');
  const [out, point] = [new Float32Array(position.count * 3), new Vector3()];
  for (let i = 0; i < position.count; i++) point.fromBufferAttribute(position, i).applyMatrix4(source.matrixWorld).toArray(out, i * 3);
  return out;
}

function pointGeometry(points: Float32Array, normals?: Float32Array): BufferGeometry {
  const geometry = new BufferGeometry().setAttribute('position', new BufferAttribute(points, 3));
  return normals ? geometry.setAttribute('normal', new BufferAttribute(normals, 3)) : geometry;
}

function placed(mesh: Mesh) {
  mesh.updateWorldMatrix(true, false);
  return { mesh: dataOf(mesh), matrix: mesh.matrixWorld.toArray() };
}

/** The last world-space copy of each mesh, so that a mesh at rest is prepared once. */
const standing = new WeakMap<MeshData, { matrix: string; data: MeshData }>();

/** The mesh with world coordinates, for lengths and areas under any scale. */
function inWorld(mesh: Mesh): MeshData {
  const { mesh: data, matrix } = placed(mesh);
  const key = matrix.join();
  let known = standing.get(data);
  if (known?.matrix !== key) {
    if (known) void crater.release(known.data);
    known = { matrix: key, data: transformed(data, matrix) };
    standing.set(data, known);
  }
  return known.data;
}

/** Rays and points go into the mesh's space where that keeps lengths comparable, so that a mesh may move without being prepared again. */
function around(mesh: Mesh) {
  const { mesh: own, matrix } = placed(mesh);
  const even = scalesEvenly(matrix) && mesh.matrixWorld.determinant() !== 0;
  const toWorld = even ? mesh.matrixWorld.clone() : new Matrix4();
  return { data: even ? own : inWorld(mesh), toWorld, toLocal: toWorld.clone().invert(), scale: Math.cbrt(Math.abs(toWorld.determinant())) };
}

function localRays(rays: Ray[], toLocal: Matrix4): Float32Array {
  const out = new Float32Array(rays.length * 6);
  const vector = new Vector3();
  rays.forEach(({ origin, direction }, i) => {
    vector.copy(origin).applyMatrix4(toLocal).toArray(out, i * 6);
    vector.copy(direction).transformDirection(toLocal).toArray(out, i * 6 + 3);
  });
  return out;
}

const localPoints = (points: PointSource, toLocal: Matrix4) => {
  const values = worldPoints(points).slice();
  const point = new Vector3();
  for (let i = 0; i < values.length; i += 3) point.fromArray(values, i).applyMatrix4(toLocal).toArray(values, i);
  return values;
};

const lines = (contours: Contour[], toWorld?: Matrix4): Line[] =>
  contours.map(({ points, closed, kinds, triangles }) => ({
    points: vectors(points).map((point) => (toWorld ? point.applyMatrix4(toWorld) : point)), closed, ...(kinds && { kinds, faceIndices: triangles }),
  }));

/** Lines as a geometry for `LineSegments`. */
export function toLineGeometry(list: Line[]): BufferGeometry {
  const points: Vector3[] = [];
  for (const { points: line, closed } of list) for (let i = 0; i + (closed ? 0 : 1) < line.length; i++) points.push(line[i], line[(i + 1) % line.length]);
  return pointGeometry(flat(points));
}

// New meshes from one mesh

const result = (mesh: Mesh, data: MeshData) => show(data, mesh.material, mesh);
/** For meshes that come without the materials of the old one. */
const plain = (mesh: Mesh, data: MeshData) => show(data, data.materials ? mesh.material : materialsOf(mesh)[0], mesh);

/** Even triangles of one size. Sharp edges, holes, UVs, colours and materials stay. CPU only. */
export async function remesh(mesh: Mesh, options: RemeshOptions): Promise<Mesh> {
  return result(mesh, await crater.remesh(dataOf(mesh), options));
}

/** Takes noise and steps out of the surface. */
export async function smooth(mesh: Mesh, { gpu, ...options }: SmoothOptions & Where = {}): Promise<Mesh> {
  return result(mesh, await (gpu ?? crater).smooth(dataOf(mesh), options));
}

/** More triangles, and a rounder shape. */
export async function subdivide(mesh: Mesh, { gpu, ...options }: SubdivideOptions & Where = {}): Promise<Mesh> {
  return result(mesh, await (gpu ?? crater).subdivide(dataOf(mesh), options));
}

/** Moves the surface outwards, or inwards with a negative distance. `crossings` are pairs of triangles that then cut each other. */
export async function offset(mesh: Mesh, distance: number, { gpu, ...options }: OffsetOptions & Where = {}): Promise<{ mesh: Mesh; crossings: Uint32Array; crossingKinds: Uint8Array }> {
  const found = await (gpu ?? crater).offset(dataOf(mesh), distance, options);
  return { mesh: result(mesh, found), crossings: found.crossings, crossingKinds: found.crossingKinds };
}

/** Makes a closed plate out of an open surface. Both sides keep the UVs, colours and materials. `wallMaterial` is a place in the mesh's list of materials. `crossings` are pairs of triangles that cut each other. */
export async function thicken(mesh: Mesh, thickness: number, { side = 'both', gpu, ...options }: { side?: 'both' | 'front' | 'back' } & ThickenOptions & Where = {}): Promise<{ mesh: Mesh; crossings: Uint32Array; crossingKinds: Uint8Array }> {
  const found = await (gpu ?? crater).thicken(dataOf(mesh), thickness, side, options);
  return { mesh: plain(mesh, found), crossings: found.crossings, crossingKinds: found.crossingKinds };
}

/** Joins equal vertices, or on the CPU all that are closer than `distance`, and removes flat and double triangles. The first vertex gives its normal, UV and colour, or all of them the `average`. */
export async function weld(mesh: Mesh, distance = 0, { gpu, ...options }: WeldOptions & Where = {}): Promise<Mesh> {
  return result(mesh, await (gpu ?? crater).weld(dataOf(mesh), distance, options));
}

/** Turns all faces outwards, or with `outwards: false` only to the same side as their neighbours. */
export async function orient(mesh: Mesh, { gpu, ...options }: OrientOptions & Where = {}): Promise<{ mesh: Mesh; flipped: number }> {
  const found = await (gpu ?? crater).orient(dataOf(mesh), options);
  return { mesh: result(mesh, found), flipped: found.flipped };
}

/** Moves some vertices to `targets` in world space; the surface follows smoothly. Vertices that should not move need a target, too. */
export async function deform(mesh: Mesh, vertices: number[], targets: Vector3Like[], { gpu, ...options }: DeformOptions & Where = {}): Promise<{ mesh: Mesh; converged: boolean }> {
  const { mesh: data } = placed(mesh);
  const local = localPoints(targets, new Matrix4().copy(mesh.matrixWorld).invert());
  const found = await (gpu ?? crater).deform(data, vertices, local, options);
  return { mesh: result(mesh, found), converged: found.converged };
}

/** Only these triangles. */
export async function extract(mesh: Mesh, triangles: ArrayLike<number>, { gpu, ...options }: ExtractOptions & Where = {}): Promise<Mesh> {
  return result(mesh, await (gpu ?? crater).extract(dataOf(mesh), triangles, options));
}

/** One mesh for each connected part. */
export async function separate(mesh: Mesh, { gpu, ...options }: ConnectOptions & Where = {}): Promise<Mesh[]> {
  return (await (gpu ?? crater).separate(dataOf(mesh), options)).map((part) => result(mesh, part));
}

/** Only what can be seen from outside: joins parts that overlap and removes everything within. The mesh must be closed, and no connected part may cut through itself. CPU only. */
export async function outerShell(mesh: Mesh, options?: ShellOptions): Promise<Mesh> {
  return plain(mesh, await crater.outerShell(dataOf(mesh), options));
}

/** One closed mesh for each space that the surface encloses. Loose open pieces go into the space around them, or with `open` they are left out (`ignore`) or an error (`stop`). CPU only. */
export async function volumes(mesh: Mesh, options?: VolumeOptions): Promise<Mesh[]> {
  return (await crater.volumes(dataOf(mesh), options)).map((part) => plain(mesh, part));
}

/** Turns every triangle around, so that inside and outside change places. CPU only. */
export const flip = async (mesh: Mesh, options?: CheckOptions): Promise<Mesh> => result(mesh, await crater.flip(dataOf(mesh), options));

/** Cuts the lines where two meshes cross into the triangles of both, and removes nothing. Rounding can leave new triangles without area. `edges` are the new edges in world space, for `LineSegments`, and `sources` the old triangle of each new one. CPU only. */
export async function imprint(a: Mesh, b: Mesh, options?: MeetOptions): Promise<{ mesh: Mesh; edges: BufferGeometry; sources: Uint32Array }[]> {
  const found = await crater.imprint(placed(a), placed(b), options);
  return found.map(({ edges, sources, ...data }, i) => {
    const mesh = i ? b : a;
    const back = transformed(data, mesh.matrixWorld.clone().invert().toArray());
    return { mesh: result(mesh, back), edges: pointGeometry(Float32Array.from(edges)), sources };
  });
}

/** The same for a mesh that cuts itself. The `edges` are in the mesh's own space. CPU only. */
export async function selfImprint(mesh: Mesh, options?: SelfMeetOptions): Promise<{ mesh: Mesh; edges: BufferGeometry; sources: Uint32Array }> {
  const { edges, sources, ...data } = await crater.selfImprint(dataOf(mesh), options);
  return { mesh: result(mesh, data), edges: pointGeometry(Float32Array.from(edges)), sources };
}

/** An approximate Boolean for shapes that need no sharp edges. The result has a whole new surface with the first mesh's material, and stands where the first mesh stands. */
export async function fieldBoolean(operation: BooleanOperation, a: Mesh, b: Mesh, { gpu, ...options }: FieldBooleanOptions & Where = {}): Promise<Mesh> {
  const [first, second] = [placed(a), placed(b)];
  if (a.matrixWorld.determinant() === 0) throw new crater.CraterError('The first mesh has a scale of 0');
  second.matrix = new Matrix4().copy(a.matrixWorld).invert().multiply(b.matrixWorld).toArray();
  return plain(a, await (gpu ?? crater).fieldBoolean(operation, first.mesh, second, options));
}

/** Puts several meshes into one, without cutting them. It keeps all materials and stands where the first one stands. `geometry.userData.vertexStarts` has the first vertex of each. */
export async function merge(meshes: Mesh[], { gpu, ...options }: MergeOptions & Where = {}): Promise<Mesh> {
  const [first] = meshes;
  if (!first) throw new crater.CraterError('merge needs at least one mesh');
  for (const mesh of meshes) mesh.updateWorldMatrix(true, false);
  if (first.matrixWorld.determinant() === 0) throw new crater.CraterError('The first mesh has a scale of 0');
  const toFirst = first.matrixWorld.clone().invert();
  const { materials, slots } = shared(meshes.map(materialsOf));
  const parts = meshes.map((mesh, i) => {
    const data = dataOf(mesh);
    const numbers = Uint32Array.from({ length: data.indices.length / 3 }, (_, t) => slots[i][data.materials?.[t] ?? 0] ?? 0);
    return { mesh: { ...data, materials: numbers }, matrix: new Matrix4().multiplyMatrices(toFirst, mesh.matrixWorld).toArray() };
  });
  const found = await (gpu ?? crater).merge(parts, options);
  if (materials.length === 1) delete found.materials;
  const merged = show(found, materials.length === 1 ? materials[0] : materials, first);
  merged.geometry.userData.vertexStarts = found.vertexStarts;
  return merged;
}

/** The parts of the surface between neighbouring levels of `values`, one value per vertex. CPU only. */
export async function isobands(mesh: Mesh, values: ArrayLike<number>, levels: number[], options?: CheckOptions & LimitOptions): Promise<(Mesh | null)[]> {
  return (await crater.isobands(dataOf(mesh), values, levels, options)).map((band) => band && plain(mesh, band));
}

/** Call this after you changed the positions of a geometry, for example of an animated mesh: rays and nearest points then go on without preparing the mesh again. Everything else in the geometry must stay, except for its normals. */
export async function moveVertices(mesh: Mesh, { gpu }: Where = {}): Promise<void> {
  const { data, positions } = moved(mesh.geometry, Array.isArray(mesh.material));
  if (positions) await (gpu ?? crater).moveVertices(data, positions);
}

// Knowledge about a mesh

/** Whether the mesh is closed, its faults, and its size, area and volume in world space. */
export const inspect = (mesh: Mesh, { gpu }: Where = {}): Promise<MeshReport> => (gpu ?? crater).inspect(inWorld(mesh));

/** The first hit of each ray, `null` for a miss. */
export async function raycast(mesh: Mesh, rays: List<Ray>, { maxDistance = Infinity, gpu, ...options }: { maxDistance?: number } & CheckOptions & Where = {}): Promise<(Hit | null)[]> {
  const { data, toWorld, toLocal, scale } = around(mesh);
  const found = await (gpu ?? crater).raycast(data, localRays(all(rays), toLocal), maxDistance / scale, options);
  return Array.from(found.triangles, (faceIndex, i) => (faceIndex < 0 ? null : hit(found, i, mesh, toWorld, scale)));
}

/** All hits of each ray, nearest first. A ray through an edge hits the triangles on both sides. CPU only. */
export async function raycastAll(mesh: Mesh, rays: List<Ray>, { maxDistance = Infinity, ...options }: { maxDistance?: number } & CheckOptions = {}): Promise<Hit[][]> {
  const { data, toWorld, toLocal, scale } = around(mesh);
  const found = await crater.raycastAll(data, localRays(all(rays), toLocal), maxDistance / scale, options);
  return Array.from({ length: found.offsets.length - 1 }, (_, ray) =>
    Array.from({ length: found.offsets[ray + 1] - found.offsets[ray] }, (_, i) => hit(found, found.offsets[ray] + i, mesh, toWorld, scale)));
}

function hit(found: { distances: Float32Array; points: Float32Array; normals: Float32Array; triangles: ArrayLike<number> }, i: number, object: Mesh, toWorld: Matrix4, scale: number): Hit {
  return {
    distance: found.distances[i] * scale,
    point: new Vector3().fromArray(found.points, i * 3).applyMatrix4(toWorld),
    normal: new Vector3().fromArray(found.normals, i * 3).transformDirection(toWorld),
    faceIndex: found.triangles[i],
    object,
  };
}

/** The nearest place on the surface for each point. */
export async function closestPoints(mesh: Mesh, points: PointSource, { gpu, ...options }: CheckOptions & Where = {}): Promise<Nearest[]> {
  const { data, toWorld, toLocal, scale } = around(mesh);
  const found = await (gpu ?? crater).closestPoints(data, localPoints(points, toLocal), options);
  return Array.from(found.triangles, (faceIndex, i) => ({ distance: found.distances[i] * scale, point: new Vector3().fromArray(found.points, i * 3).applyMatrix4(toWorld), faceIndex, object: mesh }));
}

/** Whether each point is inside the closed mesh. With `onSurface`, points on the surface count as inside. */
export async function contains(mesh: Mesh, points: PointSource, { gpu, onSurface, ...options }: ContainsOptions & Where = {}): Promise<boolean[]> {
  const { data, toLocal, scale } = around(mesh);
  return Array.from(await (gpu ?? crater).contains(data, localPoints(points, toLocal), { ...options, onSurface: onSurface === undefined ? undefined : onSurface / scale }), Boolean);
}

/** The distance from each point to the closed mesh, negative inside. */
export async function signedDistances(mesh: Mesh, points: PointSource, { gpu, ...options }: SheetOptions & Where = {}): Promise<Float32Array> {
  const { data, toLocal, scale } = around(mesh);
  return (await (gpu ?? crater).signedDistances(data, localPoints(points, toLocal), options)).map((distance) => distance * scale);
}

/** How often the closed surface goes around each point: 0 outside, 1 inside, 2 where two parts overlap, -1 where the faces point inwards. CPU only. */
export async function windingNumbers(mesh: Mesh, points: PointSource, options?: CheckOptions): Promise<Int32Array> {
  const { data, toLocal } = around(mesh);
  return crater.windingNumbers(data, localPoints(points, toLocal), options);
}

/** The distance to the mesh on a grid around it, in world space. */
export const distanceField = (mesh: Mesh, { gpu, ...options }: FieldOptions & Where = {}): Promise<Field> => (gpu ?? crater).distanceField(inWorld(mesh), options);

/** The outlines where planes cut the mesh: one list of lines for each plane. The planes must be parallel. */
export async function slice(mesh: Mesh, planes: List<Plane>, { gpu, ...options }: SliceOptions & Where = {}): Promise<Line[][]> {
  const data = inWorld(mesh);
  const list = all(planes);
  if (!list.length) return [];
  const { normal } = list[0];
  if (list.some((plane) => plane.normal.distanceTo(normal) > 1e-6)) throw new crater.CraterError('The planes of one call must be parallel');
  const points = list.map((plane) => plane.coplanarPoint(new Vector3()).toArray());
  return (await (gpu ?? crater).slice(data, { points, normal: normal.toArray() }, options)).map((layer) => lines(layer));
}

/** The connected part that each triangle belongs to. */
export const components = (mesh: Mesh, { gpu, ...options }: ConnectOptions & Where = {}): Promise<TriangleLabels> => (gpu ?? crater).components(dataOf(mesh), options);

/** Divides the surface along edges that are sharper than an angle in degrees, and where the options say. */
export const segment = (mesh: Mesh, options: number | SegmentOptions = {}, { gpu }: Where = {}): Promise<TriangleLabels> => (gpu ?? crater).segment(inWorld(mesh), options);

/** Regions that grow from start triangles, up to sharp edges and to each other. Triangles that no region reaches get -1, or with `rest` regions of their own. */
export const segmentFrom = (mesh: Mesh, triangles: ArrayLike<number>, { gpu, ...options }: SegmentOptions & { labels?: ArrayLike<number>; rest?: boolean } & Where = {}): Promise<TriangleLabels> => (gpu ?? crater).segmentFrom(inWorld(mesh), triangles, options);

/** How strongly the surface bends at each vertex, in world space. */
export const curvature = (mesh: Mesh, { gpu, ...options }: CurvatureOptions & Where = {}): Promise<Curvature> => (gpu ?? crater).curvature(inWorld(mesh), options);

/** The directions in which the surface bends least and most at each vertex, x, y, z in world space, from the vertices within a number of edges (`rings`). CPU only. */
export const curvatureDirections = (mesh: Mesh, options?: CurvatureDirectionOptions): Promise<CurvatureDirections> => crater.curvatureDirections(inWorld(mesh), options);

/** The way along the surface from the nearest of the `sources` (vertices) to every vertex, up to a few percent too long. `exact` is slower, exact, and exists on the CPU only. */
export const geodesicDistances = (mesh: Mesh, sources: number[], { gpu, ...options }: GeodesicOptions & Where = {}): Promise<Float32Array> => (gpu ?? crater).geodesicDistances(inWorld(mesh), sources, options);

/** The shortest way along the surface between two vertices, or `null` when they are not connected. With `exact: false` it is faster and up to a few percent longer; the GPU knows only this form and needs it to be asked for. */
export async function geodesicPath(mesh: Mesh, from: number, to: number, { gpu, exact = true, ...rest }: GeodesicOptions & Where = {}): Promise<SurfaceLine | null> {
  const options = { ...rest, exact, details: true } as const;
  const path = await (gpu ? gpu.geodesicPath(inWorld(mesh), from, to, options as typeof options & { exact: false }) : crater.geodesicPath(inWorld(mesh), from, to, options));
  return path && { ...path, points: vectors(path.points), closed: false };
}

/** For every vertex the nearest of the `sources` (vertices) along the surface, as its place in the list. -1 where none can be reached. */
export const nearestSources = (mesh: Mesh, sources: number[], { gpu, ...options }: GeodesicOptions & Where = {}): Promise<Int32Array> => (gpu ?? crater).nearestSources(inWorld(mesh), sources, options);

/** The triangles of two meshes that touch or cut each other, as pairs: first mesh, second mesh. */
export const collisions = (a: Mesh, b: Mesh, { gpu, ...options }: CollisionOptions & Where = {}): Promise<Uint32Array> => (gpu ?? crater).collisions(placed(a), placed(b), options);

/** Where the triangles of two meshes touch or cut each other: a point, the two ends of a line, or the corners of a shared area. CPU only. */
export async function contacts(a: Mesh, b: Mesh, options?: ContactOptions): Promise<{ faceIndexA: number; faceIndexB: number; points: Vector3[]; flat: boolean }[]> {
  const { triangles, offsets, points, flat } = await crater.contacts(placed(a), placed(b), options);
  const places = vectors(points);
  return Array.from(flat, (flat, i) => ({ faceIndexA: triangles[i * 2], faceIndexB: triangles[i * 2 + 1], points: places.slice(offsets[i], offsets[i + 1]), flat: flat === 1 }));
}

/** The triangles of one mesh that cut each other, as pairs. CPU only. */
export const selfCollisions = (mesh: Mesh, options?: SelfCollisionOptions): Promise<Uint32Array> => crater.selfCollisions(dataOf(mesh), options);

/** The lines where two meshes cut each other. CPU only. */
export const intersectionLines = async (a: Mesh, b: Mesh, options?: MeetLineOptions): Promise<Line[]> => lines(await crater.intersectionLines(placed(a), placed(b), options));

/** The lines where a mesh cuts itself. CPU only. */
export async function selfIntersectionLines(mesh: Mesh, options?: SelfMeetLineOptions): Promise<Line[]> {
  const { mesh: data } = placed(mesh);
  return lines(await crater.selfIntersectionLines(data, options), mesh.matrixWorld);
}

/** The lines where any two of several meshes cut each other, joined into one net, and the `corners` where lines meet. `meshes` are the ones that cross along a line. CPU only. */
export async function intersectionNetwork(meshes: Mesh[], options?: MeetOptions): Promise<{ lines: (Line & { meshes: Mesh[] })[]; corners: Vector3[]; areas: { meshes: Mesh[]; faceIndices: Uint32Array; points: Vector3[] }[]; touches: Vector3[] }> {
  const found = await crater.intersectionNetwork(meshes.map(placed), options);
  const net = lines(found.lines);
  const own = (numbers: Uint32Array) => Array.from(numbers, (m) => meshes[m]);
  return {
    lines: found.lines.map((line, i) => ({ ...net[i], meshes: own(line.meshes) })),
    corners: vectors(found.corners),
    areas: found.areas.map((area) => ({ meshes: own(area.meshes), faceIndices: area.triangles, points: vectors(area.points) })),
    touches: vectors(found.touches),
  };
}

/** The smallest distance between two meshes, and where it is. CPU only. */
export async function distance(a: Mesh, b: Mesh, options?: DistanceOptions): Promise<{ distance: number; touching: boolean; overlapping: boolean; pointA: Vector3; pointB: Vector3; faceIndexA: number; faceIndexB: number }> {
  const { pointA, pointB, triangleA, triangleB, ...rest } = await crater.distance(placed(a), placed(b), options);
  return { ...rest, pointA: new Vector3().fromArray(pointA), pointB: new Vector3().fromArray(pointB), faceIndexA: triangleA, faceIndexB: triangleB };
}

/** How different two surfaces are. `detail` squared points are measured on every triangle. */
export const compare = (a: Mesh, b: Mesh, { detail = 2, gpu, ...options }: { detail?: number } & CompareOptions & Where = {}): Promise<MeshComparison> => (gpu ?? crater).compare(placed(a), placed(b), detail, options);

/** The movement in world space that lays points, or a mesh, onto the surface of `target`. `moveBy` applies it to an object. */
export async function align(source: PointSource, target: Mesh, { gpu, start, ...options }: Omit<AlignOptions, 'start'> & { start?: Matrix4 } & Where = {}): Promise<{ matrix: Matrix4; iterations: number; scale: number; rms: number; converged: boolean }> {
  const found = await (gpu ?? crater).align(worldPoints(source), inWorld(target), { ...options, ...(start && { start: start.toArray() }) });
  return { ...found, matrix: new Matrix4().fromArray(found.matrix) };
}

/** The movement in world space that lays one point cloud onto another, without a surface. CPU only. */
export async function alignPoints(source: PointSource, target: PointSource, { start, ...options }: Omit<AlignPointsOptions, 'start'> & { start?: Matrix4 } = {}): Promise<{ matrix: Matrix4; iterations: number; scale: number; rms: number; converged: boolean }> {
  const found = await crater.alignPoints(worldPoints(source), worldPoints(target), { ...options, ...(start && { start: start.toArray() }) });
  return { ...found, matrix: new Matrix4().fromArray(found.matrix) };
}

/** The movement that brings point 0 of one list to point 0 of the other, 1 to 1, and so on, as well as possible. CPU only. */
export async function fitPoints(source: PointSource, target: PointSource, options?: FitOptions): Promise<{ matrix: Matrix4; scale: number; rms: number; max: number }> {
  const found = await crater.fitPoints(worldPoints(source), worldPoints(target), options);
  return { ...found, matrix: new Matrix4().fromArray(found.matrix) };
}

/** Moves an object by a matrix in world space, wherever its parent stands. */
export function moveBy(object: Object3D, matrix: Matrix4): void {
  object.updateWorldMatrix(true, false);
  const world = new Matrix4().multiplyMatrices(matrix, object.matrixWorld);
  if (object.parent) world.premultiply(new Matrix4().copy(object.parent.matrixWorld).invert());
  object.matrix.copy(world);
  world.decompose(object.position, object.quaternion, object.scale);
  object.updateWorldMatrix(false, true);
}

/** The edges that are sharper than `angle` degrees, in the mesh's own space: `mesh.add(new LineSegments(geometry, material))`. */
export const sharpEdges = async (mesh: Mesh, angle = 30, { gpu, ...options }: CheckOptions & Where = {}): Promise<BufferGeometry> => pointGeometry(await (gpu ?? crater).sharpEdges(dataOf(mesh), angle, options));

/** Every edge once, in the mesh's own space, for `LineSegments`. */
export const edges = async (mesh: Mesh, { gpu, ...options }: CheckOptions & Where = {}): Promise<BufferGeometry> => pointGeometry(await (gpu ?? crater).edges(dataOf(mesh), options));

/** The rims of holes and of open surfaces, in the direction of the triangles along them. */
export async function openEdges(mesh: Mesh, { gpu, ...options }: CheckOptions & Where = {}): Promise<Line[]> {
  const { mesh: data } = placed(mesh);
  return lines(await (gpu ?? crater).openEdges(data, options), mesh.matrixWorld);
}

/** Lines along `sharp` and open edges, or along the borders of `materials`, `uvs` or `normals`, with the corners where they meet and the patches of surface between them. CPU only. */
export async function featureLines(mesh: Mesh, options?: FeatureOptions): Promise<{ lines: Line[]; corners: Vector3[]; patches: TriangleLabels }> {
  const found = await crater.featureLines(inWorld(mesh), options);
  return { lines: lines(found.lines), corners: vectors(found.corners), patches: found.patches };
}

/** The three neighbours of every triangle, across its first, second and third edge. -1 where there is none or more than one. */
export const triangleNeighbors = (mesh: Mesh, { gpu, ...options }: CheckOptions & Where = {}): Promise<Int32Array> => (gpu ?? crater).triangleNeighbors(dataOf(mesh), options);

/** More numbers than `inspect`, in world space: centre of mass, edge lengths, parts, tunnels and faults. CPU only. */
export const measure = (mesh: Mesh, options?: MeasureOptions): Promise<MeshMeasures> => crater.measure(inWorld(mesh), options);

/** The lines where `values`, one per vertex, reach each of the levels. CPU only. */
export async function isolines(mesh: Mesh, values: ArrayLike<number>, levels: number[], options?: LevelOptions): Promise<Line[][]> {
  const { mesh: data } = placed(mesh);
  return (await crater.isolines(data, values, levels, options)).map((level) => lines(level, mesh.matrixWorld));
}

/** Writes smooth normals into the geometry, also across UV seams. */
export async function vertexNormals(mesh: Mesh, { gpu, ...options }: CheckOptions & { weights?: 'area' | 'angle' | 'equal' } & Where = {}): Promise<void> {
  mesh.geometry.setAttribute('normal', new BufferAttribute(await (gpu ?? crater).vertexNormals(dataOf(mesh), options), 3));
}

/** The flat normal of every triangle, x, y, z in the mesh's own space. */
export const faceNormals = (mesh: Mesh, { gpu, ...options }: CheckOptions & Where = {}): Promise<Float32Array> => (gpu ?? crater).faceNormals(dataOf(mesh), options);

/** Points spread evenly over the surface in world space, with normals: a geometry for `Points`, or places for instances. */
export async function sampleSurface(mesh: Mesh, count: number, { seed = 0, gpu, ...options }: { seed?: number } & SampleOptions & Where = {}): Promise<{ geometry: BufferGeometry; faceIndices: Uint32Array }> {
  const { points, normals, triangles } = await (gpu ?? crater).sampleSurface(inWorld(mesh), count, seed, options);
  return { geometry: pointGeometry(points, normals), faceIndices: triangles };
}

/** The vertices near each vertex: within a number of edges (`rings`), or within a `distance` in world space. The GPU knows one or two rings. */
export const vertexNeighbors = (mesh: Mesh, { gpu, ...options }: NeighborOptions & Where = {}): Promise<NeighborLists> => (gpu ?? crater).vertexNeighbors(inWorld(mesh), options);

// Geometries from other things. They are in world space.

/** The smallest convex shape around a mesh or points. */
export const convexHull = async (points: PointSource, { gpu, ...options }: HullOptions & Where = {}): Promise<BufferGeometry> => faceted(await (gpu ?? crater).convexHull(worldPoints(points), options));

/** The space that one convex shape covers while it moves over another. Shapes that are not convex count as their hull. */
export const minkowskiSum = async (a: PointSource, b: PointSource, { gpu, ...options }: LimitOptions & Where = {}): Promise<BufferGeometry> => faceted(await (gpu ?? crater).minkowskiSum(worldPoints(a), worldPoints(b), options));

/** All differences between points of two convex shapes. It contains the origin exactly when the shapes touch. */
export const minkowskiDifference = async (a: PointSource, b: PointSource, { gpu, ...options }: LimitOptions & Where = {}): Promise<BufferGeometry> => faceted(await (gpu ?? crater).minkowskiDifference(worldPoints(a), worldPoints(b), options));

/** Sharp edges look sharp only when their triangles do not share normals. */
function faceted(mesh: MeshData): BufferGeometry {
  const geometry = toGeometry(mesh).toNonIndexed();
  geometry.computeVertexNormals();
  return geometry;
}

/** The convex outline around flat points, counterclockwise. CPU only. */
export async function convexHull2d(points: Vector2[], options?: HullOptions): Promise<Vector2[]> {
  return Array.from(await crater.convexHull2d(points.flatMap(({ x, y }) => [x, y]), options), (i) => points[i].clone());
}

/** The surface where a field has the value `level`. Smaller values are inside. */
export const levelSet = async (field: Field, level = 0, { gpu, ...options }: LimitOptions & Where = {}): Promise<BufferGeometry> => toGeometry(await (gpu ?? crater).levelSet(field, level, options));

/** The box that fits a mesh or points best. `matrix` turns a `BoxGeometry(1, 1, 1)` into it. */
export async function orientedBox(points: PointSource, { gpu, ...options }: OrientedBoxOptions & Where = {}): Promise<{ center: Vector3; size: Vector3; quaternion: Quaternion; matrix: Matrix4 }> {
  const found = await (gpu ?? crater).orientedBox(worldPoints(points), options);
  const [x, y] = found.axes.map((axis) => new Vector3().fromArray(axis));
  const [center, size] = [new Vector3().fromArray(found.center), new Vector3().fromArray(found.size)];
  // The engine's third axis can point the other way, which a rotation cannot do.
  const quaternion = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, y, new Vector3().crossVectors(x, y)));
  return { center, size, quaternion, matrix: new Matrix4().compose(center, quaternion, size) };
}

/** Triangles for a flat three.js `Shape` with holes, more even ones with `minAngle` or `maxArea`. `geometry.userData.edges` says what each edge is. CPU only. */
export async function triangulate(shape: Shape, { curveSegments = 12, ...options }: TriangulateOptions & { curveSegments?: number } = {}): Promise<BufferGeometry> {
  const { shape: outline, holes } = shape.extractPoints(curveSegments);
  const ring = (points: Vector2[]) => {
    // three.js repeats the first point of closed curves.
    const open = points.length > 1 && points[0].distanceTo(points[points.length - 1]) < 1e-9 ? points.slice(0, -1) : points;
    return open.flatMap(({ x, y }) => [x, y]);
  };
  const { points, indices, edges } = await crater.triangulate(ring(outline), holes.map(ring), options);
  const geometry = flatGeometry(points, indices);
  geometry.userData.edges = edges;
  return geometry;
}

function flatGeometry(points: ArrayLike<number>, indices: Uint32Array): BufferGeometry {
  const positions = Float32Array.from({ length: (points.length / 2) * 3 }, (_, i) => (i % 3 === 2 ? 0 : points[Math.floor(i / 3) * 2 + (i % 3)]));
  return toGeometry({ positions, indices, normals: Float32Array.from(positions, (_, i) => (i % 3 === 2 ? 1 : 0)), uvs: Float32Array.from(points) });
}

/** A flat surface through loose points, with as few narrow triangles as possible (Delaunay). CPU only. */
export async function triangulatePoints(points: Vector2[], options?: TriangulatePointsOptions): Promise<BufferGeometry> {
  const places = points.flatMap(({ x, y }) => [x, y]);
  return flatGeometry(places, await crater.triangulatePoints(places, options));
}

/** A geometry from faces with any number of corners, as other programs export them. `faces` has the face of each triangle. With `recenter`, the old position is `origin + position * scale`. CPU only. */
export async function fromPolygons(polygons: Polygons, options?: PolygonOptions): Promise<{ geometry: BufferGeometry; faces: Uint32Array; origin: Vector3; scale: number }> {
  const { faces, origin, scale, ...mesh } = await crater.fromPolygons(polygons, options);
  return { geometry: faceted(mesh), faces, origin: new Vector3().fromArray(origin), scale };
}

/** A box, sphere, cylinder, torus or another shape, closed, with normals and, except for the sphere, UVs. The GPU makes spheres only. */
export async function shape<K extends keyof Shapes>(kind: K, options?: Shapes[K], { gpu }: Where = {}): Promise<BufferGeometry> {
  return toGeometry(await (gpu ? gpu.shape(kind as 'sphere', options as Shapes['sphere']) : crater.shape(kind, options)));
}

// Point clouds

/** A surface through scanned points with normals that point outwards, as `estimateNormals` returns them. `resolution` is the number of grid steps per side. With `details`, `geometry.userData` has the rest of `ReconstructResult`. CPU only. */
export async function reconstruct(points: BufferGeometry, resolution = 64, options?: ReconstructOptions): Promise<BufferGeometry> {
  const { positions, normals } = toMeshData(points, false);
  if (!normals) throw new crater.CraterError('The points need normals; estimateNormals makes them');
  const { sources, rms, max, ...mesh } = (await crater.reconstruct(positions, normals, resolution, options)) as MeshData & Partial<crater.ReconstructResult>;
  const geometry = toGeometry(mesh);
  if (sources) Object.assign(geometry.userData, { sources, rms, max });
  return geometry;
}

/** The nearest points of the cloud for each query: a `count` of them, or all within a `distance`. The GPU takes a `distance` only without `queries`, for the cloud's own points. */
export async function pointNeighbors(points: PointSource, queries: PointSource = points, { count = 1, distance, gpu }: { count?: number; distance?: number } & Where = {}): Promise<{ index: number; distance: number }[][]> {
  const cloud = worldPoints(points);
  const places = queries === points ? cloud : worldPoints(queries);
  const found = await (gpu ?? crater).pointNeighbors(cloud, places, { count, distance });
  return Array.from({ length: found.offsets.length - 1 }, (_, query) =>
    Array.from({ length: found.offsets[query + 1] - found.offsets[query] }, (_, i) => ({ index: found.points[found.offsets[query] + i], distance: found.distances[found.offsets[query] + i] })));
}

/** The points with a normal each, from their neighbours. `awayFrom` or `towards` a place says which way they point. */
export async function estimateNormals(points: PointSource, { awayFrom, towards, gpu, ...options }: Omit<NormalOptions, 'awayFrom' | 'towards'> & { awayFrom?: Vector3Like; towards?: Vector3Like } & Where = {}): Promise<BufferGeometry> {
  const cloud = worldPoints(points);
  return pointGeometry(cloud, await (gpu ?? crater).estimateNormals(cloud, { ...options, ...(awayFrom && { awayFrom: flat([awayFrom]) }), ...(towards && { towards: flat([towards]) }) }));
}

/** One point for every cube of this size. */
export const downsample = async (points: PointSource, size: number, { gpu, ...options }: DownsampleOptions & Where = {}): Promise<BufferGeometry> => pointGeometry((await (gpu ?? crater).downsample(worldPoints(points), size, options)).points);

/** The cloud without repeated points. With `normals`, points at one place only count as repeated when their normals are equal, too. */
export const uniquePoints = async (points: PointSource, { gpu, ...options }: UniquePointOptions & Where = {}): Promise<BufferGeometry> => pointGeometry((await (gpu ?? crater).uniquePoints(worldPoints(points), options)).points);

/** The numbers of the points that are far away from the others. */
export const outliers = (points: PointSource, { gpu, ...options }: OutlierOptions & Where = {}): Promise<Uint32Array> => (gpu ?? crater).outliers(worldPoints(points), options);

/** How far two clouds are from each other. `share` counts only the nearest points, and `maxDistance` only those that are no farther. CPU only. */
export const comparePoints = (a: PointSource, b: PointSource, options?: ComparePointsOptions): Promise<PointComparison> => crater.comparePoints(worldPoints(a), worldPoints(b), options);

/** The centre, box and spread of a cloud, and how many places its points have. CPU only. */
export const measurePoints = (points: PointSource): Promise<PointReport> => crater.measurePoints(worldPoints(points));

// Files

/** Opens an STL, OBJ or PLY file, or Crater's own format. CPU only. */
export const readMesh = async (file: ArrayBuffer | Uint8Array, options?: ReadOptions): Promise<BufferGeometry> => toGeometry(await crater.readMesh(file, options));

/** The bytes of a file with the mesh in world space. `stl` and `ply` are the binary forms. The GPU writes `ply` only, and helps only when the geometry has nothing but positions. */
export const writeMesh = (mesh: Mesh, format: crater.FileFormat, { gpu, ...options }: CheckOptions & Where = {}): Promise<Uint8Array> =>
  gpu ? gpu.writeMesh(inWorld(mesh), format as 'ply', options) : crater.writeMesh(inWorld(mesh), format, options);
