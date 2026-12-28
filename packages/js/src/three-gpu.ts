/** three.js on WebGPU: results are drawn from GPU memory and never visit the CPU. */
import { BufferAttribute, BufferGeometry, Matrix4, Mesh, Sphere } from 'three';
import type { WebGPURenderer } from 'three/webgpu';
import { CraterError, type BooleanOperation, type CraterGpu, type GpuBoolean, type GpuMeshBuffers, type GpuResult } from './gpu.ts';
import { dataOf, materialsOf, shared, showGeometry, toGeometry } from './three.ts';
import type { BooleanOptions } from './types.ts';

export { CraterError, loadGpu, type BooleanOperation, type CraterGpu } from './gpu.ts';

const NAMES = { positions: ['position', 3], normals: ['normal', 3], uvs: ['uv', 2], tangents: ['tangent', 4], colors: ['color', 4] } as const;

interface Backend {
  isWebGPUBackend?: boolean;
  device?: GPUDevice;
  get(attribute: BufferAttribute): { buffer?: GPUBuffer };
}

/** The part of the renderer that knows the GPU buffers. */
async function backendOf(gpu: CraterGpu, renderer: WebGPURenderer): Promise<Backend> {
  // A second init would throw.
  if (!(renderer.backend as unknown as Backend).device) await renderer.init().catch(() => {});
  const backend = renderer.backend as unknown as Backend;
  if (!backend.isWebGPUBackend || backend.device !== gpu.device) {
    throw new CraterError("The renderer must use Crater's device: new WebGPURenderer({ device: gpu.device })");
  }
  return backend;
}

/** three.js draws from this buffer instead of making one from the array. */
function attach(backend: Backend, attribute: BufferAttribute, buffer: GPUBuffer, count: number) {
  backend.get(attribute).buffer = buffer;
  Object.assign(attribute, { count });
}

/** What can be drawn: a mesh, points as from `sampleSurface` or `downsample`, or lines as from `sharpEdges`, `edges` or `slice`. */
export type Drawable = { positions: GPUBuffer; indices: GPUBuffer } | { points: GPUBuffer } | { values: GPUBuffer };

/**
 * A geometry that three.js draws from the GPU memory of a result: for a `Mesh`,
 * for `Points` after `sampleSurface`, for `LineSegments` after `sharpEdges`.
 * `geometry.dispose()` also frees the result. A mesh without normals, as from
 * `levelSet`, needs a material with `flatShading`. All of a mesh gets one
 * material, unless you add groups.
 */
export async function toGpuGeometry(gpu: CraterGpu, renderer: WebGPURenderer, result: GpuResult<unknown, Drawable>): Promise<BufferGeometry> {
  const backend = await backendOf(gpu, renderer);
  const geometry = new BufferGeometry();
  const lengths = result.lengths as unknown as Record<string, number>;
  let vertices = 0;
  for (const [name, buffer] of Object.entries(result.buffers) as [string, GPUBuffer][]) {
    const channel = name === 'points' || name === 'values' ? 'positions' : name;
    if (!(channel in NAMES)) continue;
    const [attribute, size] = NAMES[channel as keyof typeof NAMES];
    geometry.setAttribute(attribute, new BufferAttribute(new Float32Array(0), size));
    attach(backend, geometry.getAttribute(attribute) as BufferAttribute, buffer, lengths[name] / size);
    if (channel === 'positions') vertices = lengths[name] / size;
  }
  // Next to points, `indices` says where each old point went.
  if ('indices' in result.buffers && 'positions' in result.buffers) {
    geometry.setIndex(new BufferAttribute(new Uint32Array(0), 1));
    attach(backend, geometry.index!, result.buffers.indices, lengths.indices);
  }
  geometry.setDrawRange(0, geometry.index ? lengths.indices : vertices);
  // Nobody on the CPU knows the size, so it always counts as on screen.
  geometry.boundingSphere = new Sphere(undefined, Infinity);
  geometry.addEventListener('dispose', () => result.dispose());
  return geometry;
}

/**
 * A Boolean of two meshes that follows them. Add `mesh` to the scene in place
 * of the first one and call `update` whenever one of them moved. The renderer
 * must use Crater's device: `new WebGPURenderer({ device: gpu.device })`.
 */
export class LiveBoolean {
  /** The result. It stands where the first mesh stands and has the materials of both. */
  readonly mesh: Mesh;
  #gpu: CraterGpu;
  #renderer: WebGPURenderer;
  #first: Mesh;
  #second: Mesh;
  #boolean: GpuBoolean;
  #operation: BooleanOperation;
  #slots: number[][];
  #single: boolean;
  #running: Promise<void> | undefined;
  #waiting: Promise<void> | undefined;

  constructor(gpu: CraterGpu, renderer: WebGPURenderer, operation: BooleanOperation, first: Mesh, second: Mesh, options?: BooleanOptions) {
    this.#gpu = gpu;
    this.#renderer = renderer;
    this.#first = first;
    this.#second = second;
    this.#operation = operation;
    this.#boolean = gpu.boolean(operation, dataOf(first), dataOf(second), options);
    const { materials, slots } = shared([materialsOf(first), materialsOf(second)]);
    this.#slots = slots;
    this.#single = materials.length === 1;
    this.mesh = showGeometry(new BufferGeometry(), this.#single ? materials[0] : materials, first);
    // three.js would look for the triangles on the CPU.
    this.mesh.raycast = () => {};
    this.mesh.visible = false;
  }

  /**
   * Cuts again. Call it as often as you like: while a cut runs, the calls
   * after it become one, which uses the newest positions.
   */
  update(): Promise<void> {
    if (!this.#running) {
      this.#running = this.#cut().finally(() => (this.#running = undefined));
      return this.#running;
    }
    this.#waiting ??= this.#running.catch(() => {}).then(() => {
      this.#waiting = undefined;
      return this.update();
    });
    return this.#waiting;
  }

  /** Copies the result back from the GPU as an ordinary mesh, for example to export it. */
  async toMesh(): Promise<Mesh> {
    const result = await this.#boolean.read();
    const own = result.materials;
    if (this.#single) delete result.materials;
    else result.materials = Uint32Array.from(result.operands, (operand, t) => this.#slots[operand][own?.[t] ?? 0] ?? 0);
    return showGeometry(toGeometry(result), this.mesh.material, this.mesh);
  }

  /** Frees the GPU memory. The two meshes and their materials stay. */
  dispose(): void {
    this.mesh.removeFromParent();
    this.mesh.geometry.dispose();
    this.#boolean.dispose();
  }

  async #cut(): Promise<void> {
    const backend = await backendOf(this.#gpu, this.#renderer);
    const [first, second] = [this.#first, this.#second];
    first.updateWorldMatrix(true, false);
    second.updateWorldMatrix(true, false);
    if (first.matrixWorld.determinant() === 0) throw new CraterError('The first mesh has a scale of 0');
    const place = new Matrix4().copy(first.matrixWorld).invert().multiply(second.matrixWorld);
    await this.#boolean.update(place.elements);
    this.#show(backend, place);
  }

  #show(backend: Backend, place: Matrix4) {
    const { buffers, groups, indexCount, vertexCount } = this.#boolean;
    if (!buffers) return;
    const { geometry } = this.mesh;
    for (const [channel, [name, size]] of Object.entries(NAMES)) {
      const buffer = buffers[channel as keyof GpuMeshBuffers];
      if (!buffer) continue;
      if (!geometry.hasAttribute(name)) geometry.setAttribute(name, new BufferAttribute(new Float32Array(0), size));
      attach(backend, geometry.getAttribute(name) as BufferAttribute, buffer, vertexCount);
    }
    if (!geometry.index) geometry.setIndex(new BufferAttribute(new Uint32Array(0), 1));
    attach(backend, geometry.index!, buffers.indices, indexCount);
    geometry.clearGroups();
    if (this.#single) geometry.setDrawRange(0, indexCount);
    else for (const { start, count, operand, material } of groups) geometry.addGroup(start, count, this.#slots[operand][material] ?? 0);
    geometry.boundingSphere = this.#bounds(place);
    this.mesh.visible = indexCount > 0;
    for (const part of ['position', 'quaternion', 'scale'] as const) this.mesh[part].copy(this.#first[part] as never);
    if (!this.#first.matrixAutoUpdate) this.mesh.matrix.copy(this.#first.matrix);
  }

  /** Large enough for the result, so that three.js knows when it is off screen. */
  #bounds(place: Matrix4): Sphere {
    const sphere = (mesh: Mesh) => {
      if (!mesh.geometry.boundingSphere) mesh.geometry.computeBoundingSphere();
      return mesh.geometry.boundingSphere!.clone();
    };
    const bounds = sphere(this.#first);
    return this.#operation === 'union' ? bounds.union(sphere(this.#second).applyMatrix4(place)) : bounds;
  }
}
