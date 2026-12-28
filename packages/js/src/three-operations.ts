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
  AlignOptions, Contour, Curvature, Field, FieldOptions, MeshComparison, MeshData, MeshReport, NeighborLists, OutlierOptions,
  RemeshOptions, Shapes, SmoothOptions, SubdivideOptions, TriangleLabels, TriangulateOptions,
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
  contours.map(({ points, closed }) => ({ points: vectors(points).map((point) => (toWorld ? point.applyMatrix4(toWorld) : point)), closed }));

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
export async function offset(mesh: Mesh, distance: number, { gpu }: Where = {}): Promise<{ mesh: Mesh; crossings: Uint32Array }> {
  const found = await (gpu ?? crater).offset(dataOf(mesh), distance);
  return { mesh: result(mesh, found), crossings: found.crossings };
}

/** Makes a closed plate out of an open surface. UVs and materials are not kept. `crossings` are pairs of triangles that cut each other. */
export async function thicken(mesh: Mesh, thickness: number, { side = 'both', gpu }: { side?: 'both' | 'front' | 'back' } & Where = {}): Promise<{ mesh: Mesh; crossings: Uint32Array }> {
  const found = await (gpu ?? crater).thicken(dataOf(mesh), thickness, side);
  return { mesh: plain(mesh, found), crossings: found.crossings };
}

/** Joins equal vertices, or on the CPU all that are closer than `distance`, and removes flat and double triangles. */
export async function weld(mesh: Mesh, distance = 0, { gpu }: Where = {}): Promise<Mesh> {
  if (gpu && distance) throw new crater.CraterError('Joining near vertices exists on the CPU only');
  return result(mesh, await (gpu ? gpu.weld(dataOf(mesh)) : crater.weld(dataOf(mesh), distance)));
}

/** Turns all faces outwards. */
export async function orient(mesh: Mesh, { gpu }: Where = {}): Promise<{ mesh: Mesh; flipped: number }> {
  const found = await (gpu ?? crater).orient(dataOf(mesh));
  return { mesh: result(mesh, found), flipped: found.flipped };
}

/** Moves some vertices to `targets` in world space; the surface follows smoothly. Vertices that should not move need a target, too. */
export async function deform(mesh: Mesh, vertices: number[], targets: Vector3Like[], { gpu }: Where = {}): Promise<{ mesh: Mesh; converged: boolean }> {
  const { mesh: data } = placed(mesh);
  const local = localPoints(targets, new Matrix4().copy(mesh.matrixWorld).invert());
  const found = await (gpu ?? crater).deform(data, vertices, local);
  return { mesh: result(mesh, found), converged: found.converged };
}

/** Only these triangles. */
export async function extract(mesh: Mesh, triangles: ArrayLike<number>, { gpu }: Where = {}): Promise<Mesh> {
  return result(mesh, await (gpu ?? crater).extract(dataOf(mesh), triangles));
}

/** One mesh for each connected part. */
export async function separate(mesh: Mesh, { gpu }: Where = {}): Promise<Mesh[]> {
  return (await (gpu ?? crater).separate(dataOf(mesh))).map((part) => result(mesh, part));
}

/** Only what can be seen from outside: joins parts that overlap and removes everything within. The mesh must be closed, and no connected part may cut through itself. CPU only. */
export async function outerShell(mesh: Mesh): Promise<Mesh> {
  return plain(mesh, await crater.outerShell(dataOf(mesh)));
}

/** One closed mesh for each space that the surface encloses. CPU only. */
export async function volumes(mesh: Mesh): Promise<Mesh[]> {
  return (await crater.volumes(dataOf(mesh))).map((part) => plain(mesh, part));
}

/** Puts several meshes into one, without cutting them. It keeps all materials and stands where the first one stands. */
export async function merge(meshes: Mesh[], { gpu }: Where = {}): Promise<Mesh> {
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
  const found = await (gpu ?? crater).merge(parts);
  if (materials.length === 1) delete found.materials;
  return show(found, materials.length === 1 ? materials[0] : materials, first);
}

/** The parts of the surface between neighbouring levels of `values`, one value per vertex. CPU only. */
export async function isobands(mesh: Mesh, values: ArrayLike<number>, levels: number[]): Promise<(Mesh | null)[]> {
  return (await crater.isobands(dataOf(mesh), values, levels)).map((band) => band && plain(mesh, band));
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
export async function raycast(mesh: Mesh, rays: List<Ray>, { maxDistance = Infinity, gpu }: { maxDistance?: number } & Where = {}): Promise<(Hit | null)[]> {
  const { data, toWorld, toLocal, scale } = around(mesh);
  const found = await (gpu ?? crater).raycast(data, localRays(all(rays), toLocal), maxDistance / scale);
  return Array.from(found.triangles, (faceIndex, i) => (faceIndex < 0 ? null : hit(found, i, mesh, toWorld, scale)));
}

/** All hits of each ray, nearest first. A ray through an edge hits the triangles on both sides. CPU only. */
export async function raycastAll(mesh: Mesh, rays: List<Ray>, { maxDistance = Infinity }: { maxDistance?: number } = {}): Promise<Hit[][]> {
  const { data, toWorld, toLocal, scale } = around(mesh);
  const found = await crater.raycastAll(data, localRays(all(rays), toLocal), maxDistance / scale);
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
export async function closestPoints(mesh: Mesh, points: PointSource, { gpu }: Where = {}): Promise<Nearest[]> {
  const { data, toWorld, toLocal, scale } = around(mesh);
  const found = await (gpu ?? crater).closestPoints(data, localPoints(points, toLocal));
  return Array.from(found.triangles, (faceIndex, i) => ({ distance: found.distances[i] * scale, point: new Vector3().fromArray(found.points, i * 3).applyMatrix4(toWorld), faceIndex, object: mesh }));
}

/** Whether each point is inside the closed mesh. */
export async function contains(mesh: Mesh, points: PointSource, { gpu }: Where = {}): Promise<boolean[]> {
  const { data, toLocal } = around(mesh);
  return Array.from(await (gpu ?? crater).contains(data, localPoints(points, toLocal)), Boolean);
}

/** The distance from each point to the closed mesh, negative inside. */
export async function signedDistances(mesh: Mesh, points: PointSource, { gpu }: Where = {}): Promise<Float32Array> {
  const { data, toLocal, scale } = around(mesh);
  return (await (gpu ?? crater).signedDistances(data, localPoints(points, toLocal))).map((distance) => distance * scale);
}

/** The distance to the mesh on a grid around it, in world space. */
export const distanceField = (mesh: Mesh, { gpu, ...options }: FieldOptions & Where = {}): Promise<Field> => (gpu ?? crater).distanceField(inWorld(mesh), options);

/** The outlines where planes cut the mesh: one list of lines for each plane. The planes must be parallel. */
export async function slice(mesh: Mesh, planes: List<Plane>, { gpu }: Where = {}): Promise<Line[][]> {
  const data = inWorld(mesh);
  const list = all(planes);
  if (!list.length) return [];
  const { normal } = list[0];
  if (list.some((plane) => plane.normal.distanceTo(normal) > 1e-6)) throw new crater.CraterError('The planes of one call must be parallel');
  const points = list.map((plane) => plane.coplanarPoint(new Vector3()).toArray());
  return (await (gpu ?? crater).slice(data, { points, normal: normal.toArray() })).map((layer) => lines(layer));
}

/** The connected part that each triangle belongs to. */
export const components = (mesh: Mesh, { gpu }: Where = {}): Promise<TriangleLabels> => (gpu ?? crater).components(dataOf(mesh));

/** Divides the surface along edges that are sharper than `angle` degrees. */
export const segment = (mesh: Mesh, angle = 30, { gpu }: Where = {}): Promise<TriangleLabels> => (gpu ?? crater).segment(inWorld(mesh), angle);

/** How strongly the surface bends at each vertex, in world space. */
export const curvature = (mesh: Mesh, { gpu }: Where = {}): Promise<Curvature> => (gpu ?? crater).curvature(inWorld(mesh));

/** The way along the surface from the nearest of the `sources` (vertices) to every vertex, up to a few percent too long. `exact` is slower, exact, and exists on the CPU only. */
export function geodesicDistances(mesh: Mesh, sources: number[], { exact = false, gpu }: { exact?: boolean } & Where = {}): Promise<Float32Array> {
  if (gpu && exact) return Promise.reject(new crater.CraterError('Exact distances exist on the CPU only'));
  return gpu ? gpu.geodesicDistances(inWorld(mesh), sources) : crater.geodesicDistances(inWorld(mesh), sources, { exact });
}

/** The shortest way along the surface between two vertices, or `null` when they are not connected. CPU only. */
export async function geodesicPath(mesh: Mesh, from: number, to: number): Promise<Line | null> {
  const path = await crater.geodesicPath(inWorld(mesh), from, to);
  return path && { points: vectors(path), closed: false };
}

/** The triangles of two meshes that touch or cut each other, as pairs: first mesh, second mesh. */
export const collisions = (a: Mesh, b: Mesh, { gpu }: Where = {}): Promise<Uint32Array> => (gpu ?? crater).collisions(placed(a), placed(b));

/** The triangles of one mesh that cut each other, as pairs. CPU only. */
export const selfCollisions = (mesh: Mesh): Promise<Uint32Array> => crater.selfCollisions(dataOf(mesh));

/** The lines where two meshes cut each other. CPU only. */
export const intersectionLines = async (a: Mesh, b: Mesh): Promise<Line[]> => lines(await crater.intersectionLines(placed(a), placed(b)));

/** The lines where a mesh cuts itself. CPU only. */
export async function selfIntersectionLines(mesh: Mesh): Promise<Line[]> {
  const { mesh: data } = placed(mesh);
  return lines(await crater.selfIntersectionLines(data), mesh.matrixWorld);
}

/** The smallest distance between two meshes, and where it is. CPU only. */
export async function distance(a: Mesh, b: Mesh): Promise<{ distance: number; touching: boolean; overlapping: boolean; pointA: Vector3; pointB: Vector3; faceIndexA: number; faceIndexB: number }> {
  const { pointA, pointB, triangleA, triangleB, ...rest } = await crater.distance(placed(a), placed(b));
  return { ...rest, pointA: new Vector3().fromArray(pointA), pointB: new Vector3().fromArray(pointB), faceIndexA: triangleA, faceIndexB: triangleB };
}

/** How different two surfaces are. `detail` squared points are measured on every triangle. */
export const compare = (a: Mesh, b: Mesh, { detail = 2, gpu }: { detail?: number } & Where = {}): Promise<MeshComparison> => (gpu ?? crater).compare(placed(a), placed(b), detail);

/** The movement in world space that lays points, or a mesh, onto the surface of `target`. `moveBy` applies it to an object. */
export async function align(source: PointSource, target: Mesh, { gpu, start, ...options }: Omit<AlignOptions, 'start'> & { start?: Matrix4 } & Where = {}): Promise<{ matrix: Matrix4; iterations: number; scale: number }> {
  const found = await (gpu ?? crater).align(worldPoints(source), inWorld(target), { ...options, ...(start && { start: start.toArray() }) });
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
export const sharpEdges = async (mesh: Mesh, angle = 30, { gpu }: Where = {}): Promise<BufferGeometry> => pointGeometry(await (gpu ?? crater).sharpEdges(dataOf(mesh), angle));

/** The rims of holes and of open surfaces. CPU only. */
export async function openEdges(mesh: Mesh): Promise<Line[]> {
  const { mesh: data } = placed(mesh);
  return lines(await crater.openEdges(data), mesh.matrixWorld);
}

/** The lines where `values`, one per vertex, reach each of the levels. CPU only. */
export async function isolines(mesh: Mesh, values: ArrayLike<number>, levels: number[]): Promise<Line[][]> {
  const { mesh: data } = placed(mesh);
  return (await crater.isolines(data, values, levels)).map((level) => lines(level, mesh.matrixWorld));
}

/** Writes smooth normals into the geometry, also across UV seams. */
export async function vertexNormals(mesh: Mesh, { gpu }: Where = {}): Promise<void> {
  mesh.geometry.setAttribute('normal', new BufferAttribute(await (gpu ?? crater).vertexNormals(dataOf(mesh)), 3));
}

/** The flat normal of every triangle, x, y, z in the mesh's own space. */
export const faceNormals = (mesh: Mesh, { gpu }: Where = {}): Promise<Float32Array> => (gpu ?? crater).faceNormals(dataOf(mesh));

/** Points spread evenly over the surface in world space, with normals: a geometry for `Points`, or places for instances. */
export async function sampleSurface(mesh: Mesh, count: number, { seed = 0, gpu }: { seed?: number } & Where = {}): Promise<{ geometry: BufferGeometry; faceIndices: Uint32Array }> {
  const { points, normals, triangles } = await (gpu ?? crater).sampleSurface(inWorld(mesh), count, seed);
  return { geometry: pointGeometry(points, normals), faceIndices: triangles };
}

/** The vertices near each vertex: within a number of edges (`rings`), or within a `distance` in world space. The GPU knows one or two rings. */
export function vertexNeighbors(mesh: Mesh, { rings = 1, distance, gpu }: { rings?: number; distance?: number } & Where = {}): Promise<NeighborLists> {
  if (gpu && rings !== 1 && rings !== 2 && distance === undefined) return Promise.reject(new crater.CraterError('More than two rings exist on the CPU only'));
  return gpu ? gpu.vertexNeighbors(inWorld(mesh), { rings: rings as 1 | 2, distance }) : crater.vertexNeighbors(inWorld(mesh), { rings, distance });
}

// Geometries from other things. They are in world space.

/** The smallest convex shape around a mesh or points. */
export const convexHull = async (points: PointSource, { gpu }: Where = {}): Promise<BufferGeometry> => faceted(await (gpu ?? crater).convexHull(worldPoints(points)));

/** The space that one convex shape covers while it moves over another. Shapes that are not convex count as their hull. */
export const minkowskiSum = async (a: PointSource, b: PointSource, { gpu }: Where = {}): Promise<BufferGeometry> => faceted(await (gpu ?? crater).minkowskiSum(worldPoints(a), worldPoints(b)));

/** All differences between points of two convex shapes. It contains the origin exactly when the shapes touch. */
export const minkowskiDifference = async (a: PointSource, b: PointSource, { gpu }: Where = {}): Promise<BufferGeometry> => faceted(await (gpu ?? crater).minkowskiDifference(worldPoints(a), worldPoints(b)));

/** Sharp edges look sharp only when their triangles do not share normals. */
function faceted(mesh: MeshData): BufferGeometry {
  const geometry = toGeometry(mesh).toNonIndexed();
  geometry.computeVertexNormals();
  return geometry;
}

/** The convex outline around flat points, counterclockwise. CPU only. */
export async function convexHull2d(points: Vector2[]): Promise<Vector2[]> {
  return Array.from(await crater.convexHull2d(points.flatMap(({ x, y }) => [x, y])), (i) => points[i].clone());
}

/** The surface where a field has the value `level`. Smaller values are inside. */
export const levelSet = async (field: Field, level = 0, { gpu }: Where = {}): Promise<BufferGeometry> => toGeometry(await (gpu ?? crater).levelSet(field, level));

/** The box that fits a mesh or points best. `matrix` turns a `BoxGeometry(1, 1, 1)` into it. */
export async function orientedBox(points: PointSource, { tight = false, gpu }: { tight?: boolean } & Where = {}): Promise<{ center: Vector3; size: Vector3; quaternion: Quaternion; matrix: Matrix4 }> {
  const found = await (gpu ?? crater).orientedBox(worldPoints(points), { tight });
  const [x, y] = found.axes.map((axis) => new Vector3().fromArray(axis));
  const [center, size] = [new Vector3().fromArray(found.center), new Vector3().fromArray(found.size)];
  // The engine's third axis can point the other way, which a rotation cannot do.
  const quaternion = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, y, new Vector3().crossVectors(x, y)));
  return { center, size, quaternion, matrix: new Matrix4().compose(center, quaternion, size) };
}

/** Triangles for a flat three.js `Shape` with holes, more even ones with `minAngle` or `maxArea`. CPU only. */
export async function triangulate(shape: Shape, { curveSegments = 12, ...options }: TriangulateOptions & { curveSegments?: number } = {}): Promise<BufferGeometry> {
  const { shape: outline, holes } = shape.extractPoints(curveSegments);
  const ring = (points: Vector2[]) => {
    // three.js repeats the first point of closed curves.
    const open = points.length > 1 && points[0].distanceTo(points[points.length - 1]) < 1e-9 ? points.slice(0, -1) : points;
    return open.flatMap(({ x, y }) => [x, y]);
  };
  const { points, indices } = await crater.triangulate(ring(outline), holes.map(ring), options);
  const count = points.length / 2;
  const positions = Float32Array.from({ length: count * 3 }, (_, i) => (i % 3 === 2 ? 0 : points[Math.floor(i / 3) * 2 + (i % 3)]));
  return toGeometry({ positions, indices, normals: Float32Array.from(positions, (_, i) => (i % 3 === 2 ? 1 : 0)), uvs: Float32Array.from(points) });
}

/** A box, sphere, cylinder, torus or another shape, closed, with normals and, except for the sphere, UVs. The GPU makes spheres only. */
export async function shape<K extends keyof Shapes>(kind: K, options?: Shapes[K], { gpu }: Where = {}): Promise<BufferGeometry> {
  return toGeometry(await (gpu ? gpu.shape(kind as 'sphere', options as Shapes['sphere']) : crater.shape(kind, options)));
}

// Point clouds

/** A surface through scanned points with normals that point outwards, as `estimateNormals` returns them. `resolution` is the number of grid steps per side. CPU only. */
export async function reconstruct(points: BufferGeometry, resolution = 64): Promise<BufferGeometry> {
  const { positions, normals } = toMeshData(points, false);
  if (!normals) throw new crater.CraterError('The points need normals; estimateNormals makes them');
  return toGeometry(await crater.reconstruct(positions, normals, resolution));
}

/** The nearest points of the cloud for each query: a `count` of them, or all within a `distance`. The GPU takes a `distance` only without `queries`, for the cloud's own points. */
export async function pointNeighbors(points: PointSource, queries: PointSource = points, { count = 1, distance, gpu }: { count?: number; distance?: number } & Where = {}): Promise<{ index: number; distance: number }[][]> {
  const cloud = worldPoints(points);
  const places = queries === points ? cloud : worldPoints(queries);
  const found = await (gpu ?? crater).pointNeighbors(cloud, places, { count, distance });
  return Array.from({ length: found.offsets.length - 1 }, (_, query) =>
    Array.from({ length: found.offsets[query + 1] - found.offsets[query] }, (_, i) => ({ index: found.points[found.offsets[query] + i], distance: found.distances[found.offsets[query] + i] })));
}

/** The points with a normal each, from their neighbours. With `awayFrom`, a place inside, all of them point outwards. */
export async function estimateNormals(points: PointSource, { neighbors, awayFrom, gpu }: { neighbors?: number; awayFrom?: Vector3Like } & Where = {}): Promise<BufferGeometry> {
  const cloud = worldPoints(points);
  return pointGeometry(cloud, await (gpu ?? crater).estimateNormals(cloud, { neighbors, ...(awayFrom && { awayFrom: flat([awayFrom]) }) }));
}

/** One averaged point for every cube of this size. */
export const downsample = async (points: PointSource, size: number, { gpu }: Where = {}): Promise<BufferGeometry> => pointGeometry((await (gpu ?? crater).downsample(worldPoints(points), size)).points);

/** The cloud without repeated points. */
export const uniquePoints = async (points: PointSource, { gpu }: Where = {}): Promise<BufferGeometry> => pointGeometry((await (gpu ?? crater).uniquePoints(worldPoints(points))).points);

/** The numbers of the points that are far away from the others. */
export const outliers = (points: PointSource, { gpu, ...options }: OutlierOptions & Where = {}): Promise<Uint32Array> => (gpu ?? crater).outliers(worldPoints(points), options);

// Files

/** Opens an STL, OBJ or PLY file. CPU only. */
export const readMesh = async (file: ArrayBuffer | Uint8Array): Promise<BufferGeometry> => toGeometry(await crater.readMesh(file));

/** The bytes of a file with the mesh in world space. `stl` and `ply` are the binary forms. The GPU writes `ply` only, and helps only when the geometry has nothing but positions. */
export const writeMesh = (mesh: Mesh, format: crater.FileFormat, { gpu }: Where = {}): Promise<Uint8Array> =>
  gpu ? gpu.writeMesh(inWorld(mesh), format as 'ply') : crater.writeMesh(inWorld(mesh), format);
