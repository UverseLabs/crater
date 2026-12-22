/// <reference types="@webgpu/types" />
import { fieldCamera, FieldView } from './field-view';

// Each vertex searches the sorted (face A, face B) records on the device.
// Both inputs write depth, so the moving tool occludes just the right hatches.
const shader = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> xyz: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read> pose: mat4x4f;

struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) @interpolate(flat) hit: f32,
}

@vertex fn vertex(@builtin(vertex_index) corner: u32) -> Vertex {
  let offset = 3u * indices[corner];
  var pos = vec4f(xyz[offset], xyz[offset + 1u], xyz[offset + 2u], 1.0);
  let face = corner / 3u;
  var hit = 0.0;
  if (face >= u32(camera.params.x)) {
    pos = pose * pos;
  } else {
    var lo = 0u;
    var hi = u32(camera.params.y);
    while (lo < hi) {
      let mid = (lo + hi) / 2u;
      if (pairs[mid].x < face) { lo = mid + 1u; } else { hi = mid; }
    }
    if (lo < u32(camera.params.y) && pairs[lo].x == face) { hit = 1.0; }
  }
  let gl = camera.mvp * pos;
  return Vertex(vec4f(gl.xy, 0.5 * (gl.z + gl.w), gl.w), hit);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let px = camera.params.z;
  let p = (v.clip.x + camera.screen.y - v.clip.y) / px;
  let h = abs(fract(p / 7.0) - 0.5) * 7.0;
  let aa = 0.5 / px;
  let alpha = 0.85 * (1.0 - smoothstep(0.75 - aa, 0.75 + aa, h)) * v.hit;
  return vec4f(vec3f(0.11 * alpha), alpha);
}
`;

interface Input { positions: Float32Array; indices: Uint32Array }
interface Pairs { gpuBuffer: GPUBuffer; pairCount: number; free(): void }

export class CollisionView extends FieldView {
  private readonly xyz: GPUBuffer;
  private readonly indices: GPUBuffer;
  private readonly transform: GPUBuffer;
  private readonly faces: number;
  private readonly total: number;
  private result?: Pairs;

  constructor(private gpu: GPUDevice, canvas: OffscreenCanvas, a: Input, b: Input) {
    super(gpu, canvas);
    const storage = (size: number) => gpu.createBuffer({ size, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
    this.xyz = storage(a.positions.byteLength + b.positions.byteLength);
    const points = new Float32Array(this.xyz.getMappedRange());
    points.set(a.positions);
    points.set(b.positions, a.positions.length);
    this.xyz.unmap();
    this.indices = storage(a.indices.byteLength + b.indices.byteLength);
    const faces = new Uint32Array(this.indices.getMappedRange());
    faces.set(a.indices);
    faces.set(b.indices.map(v => v + a.positions.length / 3), a.indices.length);
    this.indices.unmap();
    this.transform = gpu.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.faces = a.indices.length / 3;
    this.total = this.faces + b.indices.length / 3;
  }

  async show(result: Pairs, pose: Float32Array, ratio: number, ms: number) {
    const value = result.pairCount;
    if (value > 0xffffff || value * 8 > result.gpuBuffer.size) throw new Error('Invalid GPU collision pair count');
    this.gpu.queue.writeBuffer(this.transform, 0, pose as Float32Array<ArrayBuffer>);
    await this.paint(shader, [this.xyz, this.indices, result.gpuBuffer, this.transform], this.total, {
      params: [this.faces, value, ratio],
    });
    this.result?.free();
    this.result = result;
    return { ms, value };
  }

  override close() {
    this.result?.free();
    this.xyz.destroy();
    this.indices.destroy();
    this.transform.destroy();
    super.close();
  }
}
