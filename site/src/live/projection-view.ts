/// <reference types="@webgpu/types" />
import type { ResidentSource } from './protocol';
import { fieldDepth } from './field-shader';
import { FieldView } from './field-view';

type Projection = Extract<ResidentSource, { op: 'projection-resident' }>;
interface Rows { readonly buffer: GPUBuffer; free(): void }
interface Plan { intoResidentRows(): Promise<Rows> }
interface MeshQuery {
  prepareClosestPoints(points: Float32Array): Plan;
  prepareSignedDistances(points: Float32Array, evenOdd: boolean): Plan;
}

// First squared-distance value whose binary32 square root is outside the band.
// The normal download rounds sqrt to f32 before comparing it to the JS number.
function bandLimit(band: number) {
  const word = new Uint32Array(1);
  const value = new Float32Array(word.buffer);
  let lo = 0, hi = 0x7f800000;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    word[0] = mid;
    if (Math.fround(Math.sqrt(value[0])) < band) lo = mid + 1;
    else hi = mid;
  }
  word[0] = lo;
  return value[0];
}

// Low 16 bits count inside probes, high 16 bits count outside probes in band.
// A negative zero, like a positive zero, lies on the surface.
const classification = /* wgsl */ `
fn classify(d: f32, limit: f32) -> u32 {
  let bits = bitcast<u32>(d);
  let magnitude = bits & 0x7fffffffu;
  if (bits > 0x80000000u) { return 1u; }
  return select(0u, 65536u, magnitude < bitcast<u32>(limit));
}
`;

// Only the four bytes needed for the caption leave the device.
const reduction = classification + /* wgsl */ `
@group(0) @binding(0) var<storage, read> hits: array<vec4f>;
@group(0) @binding(1) var<uniform> config: vec4f;
@group(0) @binding(2) var<storage, read_write> result: u32;
var<workgroup> sums: array<f32, 64>;
var<workgroup> tallies: array<u32, 64>;
var<workgroup> invalid: atomic<u32>;

@compute @workgroup_size(64)
fn reduce(@builtin(local_invocation_index) lane: u32) {
  var sum = 0.0;
  var tally = 0u;
  for (var i = lane; i < u32(config.x); i += 64u) {
    let d = hits[i].w;
    if ((bitcast<u32>(d) & 0x7fffffffu) >= 0x7f800000u) {
      atomicStore(&invalid, 1u);
    } else if (config.y != 0.0) {
      tally += classify(d, config.z);
    } else {
      sum += sqrt(d);
    }
  }
  sums[lane] = sum;
  tallies[lane] = tally;
  workgroupBarrier();
  for (var span = 32u; span > 0u; span = span / 2u) {
    if (lane < span) {
      sums[lane] += sums[lane + span];
      tallies[lane] += tallies[lane + span];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    result = select(bitcast<u32>(sums[0] / config.x), tallies[0], config.y != 0.0);
    if (atomicLoad(&invalid) != 0u) { result = 0xffffffffu; }
  }
}
`;

const overlay = fieldDepth + classification + /* wgsl */ `
@group(0) @binding(3) var<storage, read> probes: array<f32>;
@group(0) @binding(4) var<storage, read> hits: array<vec4f>;
struct Mark {
  @builtin(position) position: vec4f,
  @location(0) alpha: f32,
}

@vertex fn needle(@builtin(vertex_index) corner: u32, @builtin(instance_index) instance: u32) -> Mark {
  let hidden = Mark(vec4f(2.0, 2.0, 0.0, 1.0), 0.0);
  if (arrayLength(&xyz) == 0u || arrayLength(&faces) == 0u) { return hidden; }
  let count = u32(camera.params.x);
  let i = instance % count;
  let j = i * 3u;
  let probe = project(vec3f(probes[j], probes[j + 1u], probes[j + 2u]));
  let hit = hits[i];
  let sx = select(-1.0, 1.0, (corner & 1u) != 0u);
  let sy = select(-1.0, 1.0, corner >= 2u);
  let pixel = vec2f(camera.params.w) / camera.screen.xy;
  var p = probe;
  var alpha = 1.0;
  var size = 1.6;
  if (camera.params.y != 0.0) {
    let region = classify(hit.w, camera.params.z);
    if (region == 0u) { return hidden; }
    if (region == 1u) {
      // Show inside samples through the surface, just like the CPU overlay.
      p.z = 0.0;
      size = 2.6;
    } else {
      alpha = 0.35;
    }
  } else {
    let foot = project(hit.xyz);
    if (instance < count) {
      let axis = (foot.xy / foot.w - probe.xy / probe.w) * camera.screen.xy;
      let normal = vec2f(-axis.y, axis.x) / max(length(axis), 1e-6);
      let end = select(probe, foot, corner >= 2u);
      let xy = end.xy + normal * sx * pixel * end.w;
      return Mark(vec4f(xy, end.z - 0.000015 * end.w, end.w), 0.8);
    }
    if (instance < 2u * count) {
      p = foot;
      p.z -= 0.000015 * p.w;
    } else {
      size = 2.4;
    }
  }
  return Mark(vec4f(p.xy + vec2f(sx, sy) * pixel * size * p.w, p.zw), alpha);
}

@fragment fn ink(mark: Mark) -> @location(0) vec4f {
  let color = select(0.02, 0.94, camera.screen.z > 0.5);
  return vec4f(vec3f(color * mark.alpha), mark.alpha);
}
`;

// FieldView's depth pass consumes padded triples. These two source buffers
// are immutable for the lifetime of the selected model.
function triples(device: GPUDevice, data: Float32Array | Uint32Array) {
  const buffer = device.createBuffer({ size: 16 * (data.length / 3), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  const src = new Uint32Array(data.buffer, data.byteOffset, data.length);
  const dst = new Uint32Array(buffer.getMappedRange());
  for (let i = 0, j = 0; i < src.length; i += 3, j += 4) {
    dst[j] = src[i];
    dst[j + 1] = src[i + 1];
    dst[j + 2] = src[i + 2];
  }
  buffer.unmap();
  return buffer;
}

export class ProjectionView extends FieldView {
  private readonly vertices: GPUBuffer;
  private readonly faces: GPUBuffer;
  private readonly options: GPUBuffer;
  private readonly result: GPUBuffer;
  private readonly readback: GPUBuffer;
  private readonly triangles: number;
  private pipeline?: GPUComputePipeline;
  private probes?: GPUBuffer;
  private current?: Rows;

  constructor(
    private gpu: GPUDevice,
    canvas: OffscreenCanvas,
    private query: MeshQuery,
    source: { positions: Float32Array; indices: Uint32Array },
  ) {
    super(gpu, canvas);
    this.triangles = source.indices.length / 3;
    this.vertices = triples(gpu, source.positions);
    this.faces = triples(gpu, source.indices);
    this.options = gpu.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.result = gpu.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.readback = gpu.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  private async caption(pipeline: GPUComputePipeline, hits: GPUBuffer, params: Float32Array<ArrayBuffer>) {
    const { gpu, readback } = this;
    gpu.queue.writeBuffer(this.options, 0, params);
    const group = gpu.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [hits, this.options, this.result].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const encoder = gpu.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(this.result, 0, readback, 0, 4);
    gpu.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    try {
      const data = readback.getMappedRange();
      const word = new Uint32Array(data)[0];
      if (word === 0xffffffff) throw new Error('Invalid GPU projection');
      return params[1] ? word : new Float32Array(data)[0];
    } finally {
      readback.unmap();
    }
  }

  async run({ call, points, band, ratio }: Projection) {
    const signed = call === 'signedDistances';
    const count = points.length / 3;
    if (!Number.isInteger(count) || count < 1 || count > 65535) throw new Error('Invalid projection count');
    const params = new Float32Array([count, Number(signed), bandLimit(band), ratio]);
    const { gpu } = this;
    this.pipeline ??= await gpu.createComputePipelineAsync({
      layout: 'auto', compute: { module: gpu.createShaderModule({ code: reduction }), entryPoint: 'reduce' },
    });
    const start = performance.now();
    const plan = signed ? this.query.prepareSignedDistances(points, true) : this.query.prepareClosestPoints(points);
    // The plan is consumed. The rows retain the original device allocation.
    const rows = await plan.intoResidentRows();
    try {
      const hits = rows.buffer;
      if (!hits || hits.size < count * 16 || !(hits.usage & GPUBufferUsage.STORAGE)) {
        throw new Error('Missing GPU projection rows');
      }
      const value = await this.caption(this.pipeline, hits, params);
      const ms = performance.now() - start;

      // Only presentation needs the original probes alongside the projection rows.
      if (!this.probes || this.probes.size < points.byteLength) {
        this.probes?.destroy();
        this.probes = gpu.createBuffer({ size: points.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      gpu.queue.writeBuffer(this.probes, 0, points.buffer as ArrayBuffer, points.byteOffset, points.byteLength);
      await this.paint(overlay, [this.vertices, this.faces, this.probes, hits], this.triangles, {
        params: Array.from(params), instances: signed ? count : 3 * count,
      });
      this.current?.free();
      this.current = rows;
      return { ms, value };
    } catch (error) {
      rows.free();
      throw error;
    }
  }

  override close() {
    this.current?.free();
    this.current = undefined;
    this.probes?.destroy();
    this.vertices.destroy();
    this.faces.destroy();
    this.options.destroy();
    this.result.destroy();
    this.readback.destroy();
    super.close();
  }
}
