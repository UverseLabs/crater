/// <reference types="@webgpu/types" />

import type { ResidentSource } from './protocol';

type RayFrame = Extract<ResidentSource, { op: 'rays-resident' }>;
interface Projection {
  buffer: GPUBuffer;
  free(): void;
}
interface Query {
  prepareRaycastFirst(rays: Float32Array): { intoResidentRows(): Promise<Projection> };
}
interface Refittable {
  updatePositions(positions: Float32Array): void;
  query(): Query;
}
interface Source {
  positions: Float32Array;
  indices: Uint32Array;
  gpuQuery?: Query;
  gpuRefit?: Refittable;
  gpuRefitQuery?: Query;
}
interface Device {
  gpuDevice: GPUDevice;
  prepareMesh(p: Float32Array, i: Uint32Array): Query;
  prepareRefittableMesh(p: Float32Array, i: Uint32Array): Refittable;
}
interface Base {
  basePositions: GPUBuffer;
  baseIndices: GPUBuffer;
  baseIndexCount: number;
}
interface Samples extends Base {
  points: GPUBuffer;
  count: number;
  free(): void;
}
interface Plot {
  count: number;
  baseIndexCount: number;
  group: GPUBindGroup;
  free(): void;
}

// Reconstruct the depth of the plate in the transparent overlay. The second
// draw pulls either packed samples or native ray projections, never a CPU copy.
const shader = /* wgsl */ `
struct Frame {
  mvp: mat4x4f,
  style: vec4f,
  settings: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> xyz: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> rows: array<f32>;
@group(0) @binding(4) var<storage, read> rays: array<f32>;

struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) alpha: f32,
}

@vertex fn vertex(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Vertex {
  if (instance == 0u) {
    let base = 3u * indices[i];
    let p = frame.mvp * vec4f(xyz[base], xyz[base + 1u], xyz[base + 2u], 1.0);
    return Vertex(vec4f(p.xy, 0.5 * (p.z + p.w), p.w), 0.0);
  }
  let id = instance - 1u;
  let isRay = frame.settings.z > 0.0;
  let start = select(3u, 4u, isRay) * id;
  if (isRay && rows[start + 3u] < 0.0) {
    // Miss. Collapse the six corners onto the same point.
    return Vertex(vec4f(0.0, 0.0, 0.0, 1.0), 0.0);
  }
  var hit = vec3f(rows[start], rows[start + 1u], rows[start + 2u]);
  if (frame.settings.y > 0.0) {
    let j = 7u * id + 3u;
    hit -= normalize(vec3f(rays[j], rays[j + 1u], rays[j + 2u])) * frame.settings.y;
  }
  let p = frame.mvp * vec4f(hit, 1.0);
  let x = select(-1.0, 1.0, i == 1u || i >= 4u);
  let y = select(-1.0, 1.0, i == 2u || i == 3u || i == 5u);
  let delta = vec2f(x,y) * frame.style.z * frame.settings.x * p.w / frame.style.xy;
  // Small depth bias lets samples sit on their source surface.
  return Vertex(vec4f(p.xy + delta, 0.5 * (p.z + p.w) - 0.00002 * p.w, p.w), 1.0);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let ink = mix(0.02, 0.94, frame.style.w);
  return vec4f(vec3f(v.alpha * ink), v.alpha);
}
`;

const tally = /* wgsl */ `
@group(0) @binding(0) var<storage, read> hits: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> total: atomic<u32>;
@compute @workgroup_size(64)
fn countHits(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < arrayLength(&hits) && hits[gid.x].w >= 0.0) { atomicAdd(&total, 1u); }
}
`;

export class SurfacePoints {
  private readonly context: GPUCanvasContext;
  private readonly format = navigator.gpu.getPreferredCanvasFormat();
  private readonly device: GPUDevice;
  private readonly frame = new Float32Array(24);
  private readonly camera: GPUBuffer;
  private pipeline?: GPURenderPipeline;
  private countPipeline?: GPUComputePipeline;
  private depth?: GPUTexture;
  private base?: Base;
  private trail: Plot[] = [];

  constructor(private gpu: Device, private canvas: OffscreenCanvas) {
    this.device = gpu.gpuDevice;
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas unavailable');
    this.context = context;
    context.configure({ device: this.device, format: this.format, alphaMode: 'premultiplied' });
    this.camera = this.device.createBuffer({ size: this.frame.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  // Only the HTML hit count crosses to the CPU, after the timed query.
  private async countHits(rows: GPUBuffer, count: number) {
    const device = this.device;
    this.countPipeline ??= await device.createComputePipelineAsync({
      layout: 'auto', compute: { module: device.createShaderModule({ code: tally }), entryPoint: 'countHits' },
    });
    const total = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const status = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const group = device.createBindGroup({
        layout: this.countPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: rows } }, { binding: 1, resource: { buffer: total } }],
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.countPipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(count / 64));
      pass.end();
      encoder.copyBufferToBuffer(total, 0, status, 0, 4);
      device.queue.submit([encoder.finish()]);
      await status.mapAsync(GPUMapMode.READ);
      return new Uint32Array(status.getMappedRange())[0];
    } finally {
      status.destroy();
      total.destroy();
    }
  }

  private upload(data: Uint32Array | Float32Array) {
    const b = this.device.createBuffer({
      size: data.byteLength, mappedAtCreation: true, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    b.unmap();
    return b;
  }

  async showRays(req: RayFrame, m: Source) {
    const { rays, moved, ratio, lift } = req;
    let query: Query;
    if (moved) {
      m.gpuRefit ??= this.gpu.prepareRefittableMesh(m.positions, m.indices);
      query = m.gpuRefitQuery ??= m.gpuRefit.query();
    } else {
      query = m.gpuQuery ??= this.gpu.prepareMesh(m.positions, m.indices);
    }
    const start = performance.now();
    if (moved) m.gpuRefit!.updatePositions(moved);
    const result = await query.prepareRaycastFirst(rays).intoResidentRows();
    const ms = performance.now() - start;
    let directions: GPUBuffer | undefined;
    try {
      const count = rays.length / 7;
      const value = await this.countHits(result.buffer, count);
      this.base ??= {
        basePositions: this.upload(m.positions), baseIndices: this.upload(m.indices), baseIndexCount: m.indices.length,
      };
      if (moved) this.device.queue.writeBuffer(this.base.basePositions, 0, new Float32Array(moved));
      if (lift > 0) directions = this.upload(rays);
      const group = await this.group(this.base, result.buffer, directions ?? result.buffer);
      this.frame.set([ratio, 0, moved ? 2.8 : 2.2, lift, 1], 18);
      if (req.reset || this.trail[0]?.count !== count) this.clear();
      this.trail.push({ group, count, baseIndexCount: m.indices.length, free() {
        result.free();
        directions?.destroy();
      } });
      while (this.trail.length > req.trail) this.trail.shift()!.free();
      return { ms, value };
    } catch (error) {
      directions?.destroy();
      result.free();
      throw error;
    }
  }

  async showSamples(held: Samples, ratio: number) {
    try {
      const group = await this.group(held, held.points, held.points);
      this.frame.set([ratio, 0, 1.8, 0, 0], 18);
      this.clear();
      this.trail.push({ group, count: held.count, baseIndexCount: held.baseIndexCount, free: () => held.free() });
    } catch (error) {
      held.free();
      throw error;
    }
  }

  private async group(base: Base, points: GPUBuffer, directions: GPUBuffer) {
    const device = this.device;
    if (!this.pipeline) {
      const module = device.createShaderModule({ code: shader });
      this.pipeline = await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: 'vertex' },
        fragment: { module, entryPoint: 'fragment', targets: [{ format: this.format }] },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal' },
      });
    }
    return device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [this.camera, base.basePositions, base.baseIndices, points, directions].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  draw(matrix: Float32Array, _modelView: Float32Array, width: number, height: number, dark: boolean) {
    if (!this.pipeline || !this.trail.length || !width || !height) return;
    if (this.canvas.width !== width || this.canvas.height !== height || !this.depth) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.depth?.destroy();
      this.depth = this.device.createTexture({ size: { width, height }, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    this.frame.set(matrix);
    this.frame.set([width, height], 16);
    this.frame[19] = +dark;
    this.device.queue.writeBuffer(this.camera, 0, this.frame);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }],
      depthStencilAttachment: { view: this.depth.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard' },
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.trail[0].group);
    pass.draw(this.trail[0].baseIndexCount);
    for (const frame of this.trail) {
      pass.setBindGroup(0, frame.group);
      pass.draw(6, frame.count, 0, 1);
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private clear() {
    this.trail.forEach(frame => frame.free());
    this.trail = [];
  }

  close() {
    this.clear();
    this.base?.basePositions.destroy();
    this.base?.baseIndices.destroy();
    this.depth?.destroy();
    this.camera.destroy();
    this.context.unconfigure();
  }
}
