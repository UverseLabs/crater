/// <reference types="@webgpu/types" />
import { fieldCamera, FieldView } from './field-view';

// Select the same finite |H| rank as the host preview, one byte per pass.
// Absolute IEEE-754 words sort monotonically. The indicator flags and
// curvature values use Crater's 16-word resident curvature layout.
const quantile = /* wgsl */ `
@group(0) @binding(0) var<storage, read> field: array<u32>;
@group(0) @binding(1) var<storage, read_write> scale: array<f32>;
var<workgroup> bins: array<atomic<u32>, 256>;
var<workgroup> count: atomic<u32>;
var<workgroup> prefix: u32;
var<workgroup> rank: u32;

@compute @workgroup_size(256)
fn selectScale(@builtin(local_invocation_index) lane: u32) {
  let n = arrayLength(&field) / 16u;
  for (var digit = 0u; digit < 4u; digit++) {
    let shift = 24u - digit * 8u;
    let mask = 0xffffff00u << shift;
    atomicStore(&bins[lane], 0u);
    workgroupBarrier();
    for (var v = lane; v < n; v += 256u) {
      let magnitude = field[16u * v + 8u] & 0x7fffffffu;
      let valid = (field[16u * v + 13u] & 16u) != 0u;
      if (valid && magnitude < 0x7f800000u && (magnitude & mask) == prefix) {
        atomicAdd(&bins[(magnitude >> shift) & 255u], 1u);
        if (digit == 0u) { atomicAdd(&count, 1u); }
      }
    }
    workgroupBarrier();
    if (lane == 0u) {
      if (digit == 0u) { rank = atomicLoad(&count) * 19u / 20u; }
      for (var b = 0u; b < 256u; b++) {
        let size = atomicLoad(&bins[b]);
        if (rank < size) {
          prefix |= b << shift;
          break;
        }
        rank -= size;
      }
    }
    workgroupBarrier();
  }
  if (lane == 0u) { scale[0] = select(bitcast<f32>(prefix), 1.0, prefix == 0u); }
}
`;

const contours = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> xyz: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> field: array<u32>;
@group(0) @binding(4) var<storage, read> scale: array<f32>;
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) level: f32,
}

@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
  let v = indices[i];
  let k = 3u * v;
  let clip = camera.mvp * vec4f(xyz[k], xyz[k + 1u], xyz[k + 2u], 1.0);
  let raw = field[16u * v + 8u];
  var t = 0.5;
  if ((field[16u * v + 13u] & 16u) != 0u && (raw & 0x7fffffffu) < 0x7f800000u) {
    t += 0.38 * clamp(bitcast<f32>(raw) / scale[0], -1.0, 1.0);
  }
  return Vertex(vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w), 28.0 * t);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let w = max(fwidth(v.level), 1e-4);
  let d = abs(fract(v.level + 0.5) - 0.5);
  let h = 0.65 * clamp(camera.screen.x / 430.0, 1.0, 2.0);
  let alpha = 1.0 - smoothstep((h - 0.5) * w, (h + 0.5) * w, d);
  return vec4f(vec3f(0.02 * alpha), alpha);
}
`;

/** Compute only a display scale after the timed fence. The entire signed
 * field, scale and band evaluation stay on the device. */
export class CurvatureView extends FieldView {
  private readonly xyz: GPUBuffer;
  private readonly faces: GPUBuffer;
  private readonly scale: GPUBuffer;
  private readonly triangles: number;
  private reducer?: GPUComputePipeline;

  constructor(private gpu: GPUDevice, canvas: OffscreenCanvas, source: { positions: Float32Array; indices: Uint32Array }) {
    super(gpu, canvas);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.xyz = gpu.createBuffer({ size: source.positions.byteLength, usage });
    this.faces = gpu.createBuffer({ size: source.indices.byteLength, usage });
    this.scale = gpu.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE });
    this.triangles = source.indices.length / 3;
    gpu.queue.writeBuffer(this.faces, 0, source.indices as Uint32Array<ArrayBuffer>);
  }

  async run(field: GPUBuffer, positions: Float32Array, ms: number) {
    const gpu = this.gpu;
    if (field.size !== positions.length / 3 * 64) throw new Error('Incomplete GPU curvature field');
    this.reducer ??= await gpu.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: gpu.createShaderModule({ code: quantile }), entryPoint: 'selectScale' },
    });
    gpu.queue.writeBuffer(this.xyz, 0, positions as Float32Array<ArrayBuffer>);
    const encoder = gpu.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.reducer);
    pass.setBindGroup(0, gpu.createBindGroup({
      layout: this.reducer.getBindGroupLayout(0),
      entries: [field, this.scale].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
    pass.dispatchWorkgroups(1);
    pass.end();
    gpu.queue.submit([encoder.finish()]);
    await this.paint(contours, [this.xyz, this.faces, field, this.scale], this.triangles);
    return { ms, value: this.triangles };
  }

  override close() {
    this.xyz.destroy();
    this.faces.destroy();
    this.scale.destroy();
    super.close();
  }
}
