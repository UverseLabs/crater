/// <reference types="@webgpu/types" />
import { fieldCamera, FieldView } from './field-view';
import type { ResidentSource } from './protocol';

// Build display transforms once per cut from the actual component labels.
// Two fixed-point words per coordinate keep centroid sums deterministic
// across execution orders. Model-relative coordinates are bounded by 1,
// and the viewer accepts up to 30,000 faces.
const centroids = /* wgsl */ `
@group(0) @binding(0) var<storage, read> labels: array<u32>;
@group(0) @binding(1) var<storage, read> attributes: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sums: array<atomic<i32>>;

@compute @workgroup_size(128)
fn accumulate(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x;
  let n = arrayLength(&attributes);
  if (f >= n) { return; }
  let j = labels[f] * 7u;
  let scaled = attributes[f].xyz * 32768.0;
  let hi = round(scaled);
  let lo = round((scaled - hi) * 32768.0);
  for (var c = 0u; c < 3u; c++) {
    atomicAdd(&sums[j + c], i32(hi[c]));
    atomicAdd(&sums[j + c + 3u], i32(lo[c]));
  }
  // Preserve the first source face's shade even when labels are renumbered.
  atomicMax(&sums[j + 6u], i32(n - f));
}
`;

const plaster = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> xyz: array<vec4f>;
@group(0) @binding(2) var<storage, read> faces: array<vec4u>;
@group(0) @binding(3) var<storage, read> labels: array<u32>;
@group(0) @binding(4) var<storage, read> sizes: array<u32>;
@group(0) @binding(5) var<storage, read> sums: array<i32>;
@group(0) @binding(6) var<storage, read> attributes: array<vec4f>;
@group(0) @binding(7) var<uniform> separation: vec4f;

struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
  @location(1) @interpolate(flat) shade: f32,
}

@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
  let f = i / 3u;
  let label = labels[f];
  let j = label * 7u;
  let high = vec3f(vec3i(sums[j], sums[j+1u], sums[j+2u]));
  let low = vec3f(vec3i(sums[j+3u], sums[j+4u], sums[j+5u]));
  let offset = (high + low / 32768.0) * (camera.params.x / (32768.0 * f32(sizes[label])));
  let first = arrayLength(&attributes) - u32(sums[j+6u]);
  let p = vec4f(xyz[faces[f][i % 3u]].xyz + offset * separation.x, 1.0);
  let clip = camera.mvp * p;
  return Vertex(vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w), (camera.mv * p).xyz, attributes[first].w);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let n = normalize(cross(dpdy(v.eye), dpdx(v.eye)));
  let light = normalize(vec3f(-0.53, 0.72, 0.62));
  let diffuse = smoothstep(-0.82, 1.0, dot(n, light));
  let glint = pow(max(0.0, dot(n, normalize(light - normalize(v.eye)))), 14.0);
  let fill = 0.40 + 0.05 * camera.screen.z + 0.04 * n.y;
  let color = vec3f(1.0, 0.997, 0.985) * (mix(fill, 0.935, diffuse) + 0.055 * glint);
  return vec4f(color * sqrt(0.44 + 0.56 * v.shade), 1.0);
}
`;

interface Asset {
  previewComponents(): Promise<[GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, number]>;
  free(): void;
}

interface ComponentDevice {
  gpuDevice: GPUDevice;
  prepareAsset(positions: Float32Array, indices: Uint32Array): Asset;
}

interface State {
  asset: Asset;
  attributes: GPUBuffer;
  sums: GPUBuffer;
  count: number;
}

export class ComponentView extends FieldView {
  private active?: State;
  private accumulator?: GPUComputePipeline;
  private readonly separation: GPUBuffer;

  constructor(private gpu: ComponentDevice, canvas: OffscreenCanvas) {
    super(gpu.gpuDevice, canvas);
    this.separation = gpu.gpuDevice.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  private clearState() {
    this.active?.asset.free();
    this.active?.sums.destroy();
    this.active?.attributes.destroy();
    this.active = undefined;
  }

  move(amount: number) {
    if (!this.active) throw new Error('GPU components are closed');
    this.gpu.gpuDevice.queue.writeBuffer(this.separation, 0, new Float32Array([amount]));
    return { ms: 0, value: this.active.count };
  }

  async solve(positions: Float32Array, req: Extract<ResidentSource, { op: 'components-resident' }>) {
    const triangles = req.indices.length / 3;
    if (!triangles || triangles > 65535 || req.attributes.length !== triangles * 4) {
      throw new Error('GPU preview unavailable: Select a cut with at least one triangle.');
    }
    const device = this.gpu.gpuDevice;
    const start = performance.now();
    const asset = this.gpu.prepareAsset(positions, req.indices);
    let attributes: GPUBuffer | undefined;
    let sums: GPUBuffer | undefined;
    try {
      const [xyz, faces, labels, sizes, count] = await asset.previewComponents();
      const ms = performance.now() - start;
      if (!(count > 0 && count <= triangles)) throw new Error('Invalid component count');
      this.accumulator ??= await device.createComputePipelineAsync({
        layout: 'auto', compute: { module: device.createShaderModule({ code: centroids }), entryPoint: 'accumulate' },
      });
      attributes = device.createBuffer({
        size: req.attributes.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(attributes, 0, req.attributes as Float32Array<ArrayBuffer>);
      sums = device.createBuffer({ size: count * 28, usage: GPUBufferUsage.STORAGE });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.accumulator);
      pass.setBindGroup(0, device.createBindGroup({
        layout: this.accumulator.getBindGroupLayout(0),
        entries: [labels, attributes, sums].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }));
      pass.dispatchWorkgroups(Math.ceil(triangles / 128));
      pass.end();
      device.queue.submit([encoder.finish()]);
      await this.paint(plaster, [xyz, faces, labels, sizes, sums, attributes, this.separation], triangles, { params: [req.radius] });
      this.clearState();
      this.active = { asset, attributes, sums, count };
      this.move(req.amount);
      return { ms, value: count };
    } catch (error) {
      if (this.active?.asset === asset) this.active = undefined;
      attributes?.destroy();
      sums?.destroy();
      asset.free();
      throw error;
    }
  }

  override close() {
    this.clearState();
    this.separation.destroy();
    super.close();
  }
}
