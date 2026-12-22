/// <reference types="@webgpu/types" />
import { FieldView, fieldCamera } from './field-view';
import { fieldStroke } from './field-shader';
import type { ResidentSource } from './protocol';

// Preserve the download path's overflow checks without transferring the
// area, volume or distance totals. The only mapped word is the status.
const validate = /* wgsl */ `
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read_write> status: array<u32>;
@compute @workgroup_size(1) fn check() {
  let n = arrayLength(&words);
  var valid = true;
  for (var i = 0u; i < min(n, 7u); i++) {
    valid = valid && ((words[i] & 0x7fffffffu) < 0x7f800000u);
  }
  if (n == 8u) {
    let area = bitcast<f32>(words[4]) + bitcast<f32>(words[5]);
    let squared = bitcast<f32>(words[2]) + bitcast<f32>(words[3]);
    valid = valid && area > 0.0 && squared >= 0.0;
  }
  status[0] = select(0u, 1u, valid);
}
`;

// Each segment is two triangles. Bind the live reduction itself, so the
// circles and distance ruler respond to edits without a host round trip.
const display = fieldCamera + fieldStroke + /* wgsl */ `
@group(0) @binding(1) var<storage, read> totals: array<f32>;
fn project(p: vec3f) -> vec4f {
  let clip = camera.mvp * vec4f(p, 1.0);
  return vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w);
}

fn ring(i: u32, radius: f32, vertical: bool) -> vec3f {
  let a = f32(i) * 6.28318530718 / 96.0;
  let lateral = radius * sin(a);
  return camera.params.xyz + vec3f(radius * cos(a), select(0.0, lateral, vertical), select(lateral, 0.0, vertical));
}

@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let id = i / 6u;
  let corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[i % 6u];
  if (arrayLength(&totals) == 4u) {
    let volume = abs(totals[2] + totals[3]);
    let radius = pow(3.0 * volume / 12.56637061436, 1.0 / 3.0);
    let j = id % 96u;
    return stroke(ring(j, radius, id >= 96u), ring(j + 1u, radius, id >= 96u), corner);
  }
  let weight = totals[4] + totals[5];
  let mean = (totals[0] + totals[1]) / weight;
  let rms = sqrt((totals[2] + totals[3]) / weight);
  let upper = totals[6] + camera.params.w;
  let foot = camera.params.xyz;
  if (id == 0u) { return stroke(foot, foot + vec3f(0.0, upper, 0.0), corner); }
  let levels = array<f32, 5>(0.0, mean, rms, totals[6], upper);
  let point = foot + vec3f(0.0, levels[(id - 1u) / 2u], 0.0);
  let tick = select(vec3f(0.0, 0.0, 0.045), vec3f(0.045, 0.0, 0.0), (id & 1u) == 1u);
  return stroke(point - tick, point + tick, corner);
}

@fragment fn fragment() -> @location(0) vec4f {
  let a = camera.extra.x;
  return vec4f(vec3f(select(0.02, 0.22, camera.screen.z > 0.5) * a), a);
}
`;

interface Asset {
  updatePositions(xyz: Float32Array): void;
  previewMeasurement(): GPUBuffer;
  free(): void;
}

interface Plan {
  previewFidelity(): [GPUBuffer, number, number];
  free(): void;
}

interface Device {
  gpuDevice: GPUDevice;
  prepareAsset(positions: Float32Array, indices: Uint32Array): Asset;
  prepareMesh(positions: Float32Array, indices: Uint32Array): {
    prepareFidelity(positions: Float32Array, indices: Uint32Array, n: number): Plan;
    free(): void;
  };
}

export class MeasureView extends FieldView {
  private readonly word: GPUBuffer;
  private readonly fence: GPUBuffer;
  private validator?: GPUComputePipeline;
  private asset?: Asset;
  private target?: ReturnType<Device['prepareMesh']>;
  private plan?: Plan;

  constructor(private gpu: Device, canvas: OffscreenCanvas) {
    super(gpu.gpuDevice, canvas);
    this.word = gpu.gpuDevice.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.fence = gpu.gpuDevice.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  async solve(source: { positions: Float32Array; indices: Uint32Array },
    req: Extract<ResidentSource, { op: 'measure-resident' | 'fidelity-resident' }>) {
    const d = this.gpu.gpuDevice;
    this.validator ??= await d.createComputePipelineAsync({
      layout: 'auto', compute: { module: d.createShaderModule({ code: validate }), entryPoint: 'check' },
    });
    const measuring = req.op === 'measure-resident';
    if (measuring) this.asset ??= this.gpu.prepareAsset(source.positions, source.indices);
    else this.target ??= this.gpu.prepareMesh(source.positions, source.indices);
    const start = performance.now();
    let totals: GPUBuffer;
    let radius = 0, samples = 0;
    let next: Plan | undefined;
    try {
      if (measuring) {
        this.asset!.updatePositions(req.positions);
        totals = this.asset!.previewMeasurement();
      } else {
        next = this.target!.prepareFidelity(req.positions, source.indices, req.subdivisions);
        [totals, radius, samples] = next.previewFidelity();
      }
      if (totals.size !== (measuring ? 16 : 32)) throw new Error('Invalid reduction buffer');
      const encoder = d.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.validator);
      pass.setBindGroup(0, d.createBindGroup({
        layout: this.validator.getBindGroupLayout(0),
        entries: [totals, this.word].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(this.word, 0, this.fence, 0, 4);
      d.queue.submit([encoder.finish()]);
      await this.fence.mapAsync(GPUMapMode.READ);
      const valid = new Uint32Array(this.fence.getMappedRange())[0] === 1;
      this.fence.unmap();
      const ms = performance.now() - start;
      if (!valid) throw new Error(measuring
        ? 'GPU measurement overflowed f32; use the f64 CPU measurement'
        : 'GPU fidelity totals are not finite');
      await this.paint(display, [totals], 2 * (measuring ? 192 : 11), {
        params: [...req.origin, radius, measuring ? 0.55 : 1],
      });
      this.plan?.free();
      this.plan = next;
      return { ms, value: measuring ? source.indices.length / 3 : samples };
    } catch (error) {
      next?.free();
      throw error;
    }
  }

  override close() {
    this.plan?.free();
    this.asset?.free();
    this.target?.free();
    this.word.destroy();
    this.fence.destroy();
    super.close();
  }
}
