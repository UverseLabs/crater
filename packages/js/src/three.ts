/** Crater for three.js: meshes in, meshes out. */
import { BufferAttribute, BufferGeometry, Matrix4, Mesh, Plane, Vector3, type InterleavedBufferAttribute, type Material } from 'three';
import * as crater from './index.ts';
import type { Where } from './three-operations.ts';
import type { BooleanOperation, BooleanOptions, BooleanResult, BooleanStep, MeshData, PlacedMesh, RepairOptions, RepairResult, SimplifyOptions } from './index.ts';

export { CraterError, configure, ready } from './index.ts';
export * from './three-operations.ts';

export interface ThreeBooleanOptions extends BooleanOptions, Where {
  /** Put the result into this mesh and dispose its old geometry, instead of making a new mesh. For cuts that change every frame. */
  into?: Mesh;
}

export interface ThreeSplitOptions extends Where {
  /** The material of the cut faces, or `false` to leave them open. Default: the mesh's first material. */
  cap?: Material | false;
  /** Vertices this close to the plane count as on it, in the mesh's own space. Default: 0. */
  tolerance?: number;
}

type Attribute = BufferAttribute | InterleavedBufferAttribute;

const converted = new WeakMap<BufferGeometry, Map<boolean, { state: string; mesh: MeshData }>>();

/** What changes when somebody edits a geometry. */
const stateOf = (geometry: BufferGeometry) => {
  const parts: (string | number)[] = [];
  const list: [string, Attribute | null][] = [['index', geometry.index], ...Object.entries(geometry.attributes)] as [string, Attribute | null][];
  for (const [name, attribute] of list) {
    if (attribute) parts.push(name, attribute instanceof BufferAttribute ? `${attribute.id}.${attribute.version}` : attribute.data.version, attribute.count);
  }
  for (const { start, count, materialIndex } of geometry.groups) parts.push(start, count, materialIndex ?? 0);
  return parts.join();
};

/**
 * The geometry as plain arrays. `groups` become `materials`. The arrays are
 * kept until the geometry changes, so mark edits with `needsUpdate`.
 */
export function toMeshData(geometry: BufferGeometry, groups = true): MeshData {
  const state = stateOf(geometry);
  const known = converted.get(geometry) ?? new Map<boolean, { state: string; mesh: MeshData }>();
  const last = known.get(groups);
  if (last?.state === state) return last.mesh;
  if (last) void crater.release(last.mesh);

  const { index, attributes } = geometry;
  const position = attributes.position as Attribute | undefined;
  if (!position) throw new crater.CraterError('The geometry has no position attribute');
  const count = Math.floor((index?.count ?? position.count) / 3) * 3;
  const mesh: MeshData = {
    positions: floats(position, 3),
    indices: index ? Uint32Array.from(index.array.subarray(0, count) as Uint32Array) : Uint32Array.from({ length: count }, (_, i) => i),
  };
  if (attributes.normal) mesh.normals = floats(attributes.normal, 3);
  if (attributes.tangent) mesh.tangents = floats(attributes.tangent, 4);
  if (attributes.uv) mesh.uvs = floats(attributes.uv, 2);
  if (attributes.color) mesh.colors = floats(attributes.color, 4);
  if (groups && geometry.groups.length) {
    const materials = (mesh.materials = new Uint32Array(count / 3));
    for (const { start, count, materialIndex = 0 } of geometry.groups) materials.fill(materialIndex, start / 3, (start + count) / 3);
  }
  known.set(groups, { state, mesh });
  converted.set(geometry, known);
  return mesh;
}

/** For geometries whose positions changed and nothing else: what was made for the old ones, and the new positions. @internal */
export function moved(geometry: BufferGeometry, groups: boolean): { data: MeshData; positions?: Float32Array } {
  const last = converted.get(geometry)?.get(groups);
  const state = stateOf(geometry);
  const { position } = geometry.attributes;
  // Normals often change along; they do not matter for places.
  const without = (text: string) => text.replace(/(position|normal|tangent),[^,]*/g, '$1');
  if (!last || last.state === state || without(last.state) !== without(state)) return { data: toMeshData(geometry, groups) };
  last.state = state;
  if (geometry.attributes.normal) last.mesh.normals = floats(geometry.attributes.normal, 3);
  if (geometry.attributes.tangent) last.mesh.tangents = floats(geometry.attributes.tangent, 4);
  return { data: last.mesh, positions: floats(position, 3) };
}

/** `size` floats per vertex. Missing ones are 1, as for the alpha of a colour. */
function floats(attribute: Attribute, size: number): Float32Array {
  if (attribute instanceof BufferAttribute && attribute.array instanceof Float32Array && attribute.itemSize === size) return attribute.array.slice();
  const out = new Float32Array(attribute.count * size).fill(1);
  const have = Math.min(size, attribute.itemSize);
  // getComponent also undoes interleaving and 8 or 16 bit storage.
  for (let i = 0; i < attribute.count; i++) for (let k = 0; k < have; k++) out[i * size + k] = attribute.getComponent(i, k);
  return out;
}

/** A geometry with one group per number in `materials`. */
export function toGeometry(mesh: MeshData): BufferGeometry {
  const geometry = new BufferGeometry();
  const set = (name: string, values: Float32Array | undefined, size: number) => values && geometry.setAttribute(name, new BufferAttribute(values, size));
  set('position', mesh.positions, 3);
  set('normal', mesh.normals, 3);
  set('tangent', mesh.tangents, 4);
  set('uv', mesh.uvs, 2);
  set('color', mesh.colors, 4);
  let { indices } = mesh;
  if (mesh.materials) {
    const lists = new Map<number, number[]>();
    mesh.materials.forEach((material, t) => lists.get(material)?.push(t) ?? lists.set(material, [t]));
    indices = new Uint32Array(mesh.indices.length);
    let at = 0;
    for (const [material, triangles] of [...lists].sort(([a], [b]) => a - b)) {
      geometry.addGroup(at, triangles.length * 3, material);
      for (const t of triangles) for (let k = 0; k < 3; k++) indices[at++] = mesh.indices[t * 3 + k];
    }
  }
  geometry.setIndex(new BufferAttribute(mesh.positions.length / 3 > 65535 ? indices : Uint16Array.from(indices), 1));
  if (!mesh.normals && indices.length) geometry.computeVertexNormals();
  return geometry;
}

/** @internal */
export const materialsOf = (mesh: Mesh): Material[] => (Array.isArray(mesh.material) ? mesh.material : [mesh.material]);
/** @internal */
export const dataOf = (mesh: Mesh) => toMeshData(mesh.geometry, Array.isArray(mesh.material));

/** Shows `data` as a mesh that stands where `like` stands. @internal */
export function show(data: MeshData, material: Material | Material[], like: Mesh, into?: Mesh): Mesh {
  return showGeometry(toGeometry(data), material, like, into);
}

/** @internal */
export function showGeometry(geometry: BufferGeometry, material: Material | Material[], like: Mesh, into?: Mesh): Mesh {
  if (into) {
    into.geometry.dispose();
    into.geometry = geometry;
    into.material = material;
    return into;
  }
  const mesh = new Mesh(geometry, material);
  mesh.name = like.name;
  mesh.castShadow = like.castShadow;
  mesh.receiveShadow = like.receiveShadow;
  // The parts too, so that position and rotation work as on the original.
  mesh.position.copy(like.position);
  mesh.quaternion.copy(like.quaternion);
  mesh.scale.copy(like.scale);
  if (!like.matrixAutoUpdate) {
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(like.matrix);
  }
  return mesh;
}

/** One list with every material once, and where each mesh's materials are in it. @internal */
export function shared(lists: Material[][]): { materials: Material[]; slots: number[][] } {
  const materials = [...new Set(lists.flat())];
  return { materials, slots: lists.map((list) => list.map((material) => materials.indexOf(material))) };
}

async function together(target: Mesh, others: Mesh[], work: (first: MeshData, placed: PlacedMesh[]) => Promise<BooleanResult>, into?: Mesh): Promise<Mesh> {
  const meshes = [target, ...others];
  for (const mesh of meshes) mesh.updateWorldMatrix(true, false);
  // Everything is computed in the space of the first mesh, where the result will stand.
  const toTarget = new Matrix4().copy(target.matrixWorld).invert();
  if (target.matrixWorld.determinant() === 0) throw new crater.CraterError('The first mesh has a scale of 0');
  const sources = meshes.map((mesh) => ({ data: dataOf(mesh), materials: materialsOf(mesh) }));
  const placed = meshes.slice(1).map((mesh, i) => ({
    mesh: sources[i + 1].data,
    matrix: new Matrix4().multiplyMatrices(toTarget, mesh.matrixWorld).toArray(),
  }));
  const result = await work(sources[0].data, placed);

  const { materials, slots } = shared(sources.map((source) => source.materials));
  const own = result.materials;
  result.materials = Uint32Array.from(result.operands, (operand, t) => slots[operand][own && sources[operand].data.materials ? own[t] : 0] ?? 0);
  if (materials.length === 1) delete result.materials;
  return show(result, materials.length === 1 ? materials[0] : materials, target, into);
}

const combine = (operation: BooleanOperation, target: Mesh, others: Mesh | Mesh[], { into, gpu, ...options }: ThreeBooleanOptions = {}) =>
  together(target, Array.isArray(others) ? others : [others], (first, placed) => (gpu ?? crater)[operation](first, placed, options), into);

/** One mesh with the volume of all. It keeps every mesh's materials and stands where the first one stands. */
export const union = (mesh: Mesh, others: Mesh | Mesh[], options?: ThreeBooleanOptions) => combine('union', mesh, others, options);

/** `mesh` without the volume of the others. The cut faces have the materials and UVs of the mesh that cut them. */
export const subtract = (mesh: Mesh, others: Mesh | Mesh[], options?: ThreeBooleanOptions) => combine('subtract', mesh, others, options);

/** The volume that all meshes share. */
export const intersect = (mesh: Mesh, others: Mesh | Mesh[], options?: ThreeBooleanOptions) => combine('intersect', mesh, others, options);

/** Several Booleans in a row: the first mesh, and what to do with each of the next ones. */
export const booleanChain = (mesh: Mesh, steps: (Omit<BooleanStep, 'mesh'> & { mesh: Mesh })[], { into, gpu, ...options }: { allowOpen?: boolean; into?: Mesh } & Where = {}): Promise<Mesh> =>
  together(mesh, steps.map((step) => step.mesh), (first, placed) => (gpu ?? crater).booleanChain(first, steps.map((step, i) => ({ ...step, mesh: placed[i] })), options), into);

/** A mesh with fewer triangles. Give the result to `LOD`, for example. */
export async function simplify(mesh: Mesh, { gpu, ...options }: SimplifyOptions & Where): Promise<Mesh> {
  return show(await (gpu ?? crater).simplify(dataOf(mesh), options), mesh.material, mesh);
}

/** A closed mesh without duplicate or loose triangles. UVs and colours are not kept. */
export async function repair(mesh: Mesh, { gpu, ...options }: RepairOptions & Where = {}): Promise<Omit<RepairResult, 'mesh'> & { mesh: Mesh }> {
  const { positions, indices } = toMeshData(mesh.geometry, false);
  const result = await (gpu ?? crater).repair({ positions, indices }, options);
  return { ...result, mesh: show(result.mesh, materialsOf(mesh)[0], mesh) };
}

/** Cuts a mesh in two along a plane in world space. `front` is the side the plane's normal points to. */
export async function split(mesh: Mesh, plane: Plane, { cap, tolerance, gpu }: ThreeSplitOptions = {}): Promise<{ front: Mesh | null; back: Mesh | null }> {
  mesh.updateWorldMatrix(true, false);
  const local = plane.clone().applyMatrix4(new Matrix4().copy(mesh.matrixWorld).invert());
  const materials = materialsOf(mesh);
  let data = dataOf(mesh);
  let material = mesh.material;
  let capMaterial = 0;
  if (cap && !materials.includes(cap)) {
    capMaterial = materials.length;
    material = [...materials, cap];
    data = data.materials ? data : { ...data, materials: new Uint32Array(data.indices.length / 3) };
  } else if (cap) capMaterial = materials.indexOf(cap);
  const { front, back } = await (gpu ?? crater).split(data, { point: local.coplanarPoint(new Vector3()).toArray(), normal: local.normal.toArray() }, { cap: cap !== false, capMaterial, tolerance });
  return { front: front && show(front, material, mesh), back: back && show(back, material, mesh) };
}
