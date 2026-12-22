/// <reference types="@webgpu/types" />

import type { ResidentSource } from './protocol';

type Query = Extract<ResidentSource, { op: 'cloud-resident' }>;
type Held = { free(): void };
type Rows = Held & { buffer: GPUBuffer };
type Classification = Held & {
  inlierCount: number;
  outlierCount: number;
  usedHostFallback: boolean;
  inliersBuffer: GPUBuffer;
  outliersBuffer: GPUBuffer;
};
interface Cloud extends Held {
  knnResident(points: Float32Array, k: number): Promise<Rows>;
  radiusCountsResident(radius: number): Promise<Rows>;
}
interface Device {
  gpuDevice: GPUDevice;
  preparePointCloud(points: Float32Array): Cloud;
  prepareStatisticalOutliers(points: Float32Array, k: number): Held & {
    classifyResident(multiplier: number): Promise<Classification>;
  };
}

const shader = /* wgsl */ `
struct Frame {
  mvp: mat4x4f,
  style: vec4f, // width, height, DPR, dark
  layoutInfo: vec4u, // operation, inliers or hits, k
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> xyz: array<f32>;
@group(0) @binding(2) var<storage, read> rows: array<u32>;
@group(0) @binding(3) var<storage, read> more: array<u32>;

struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) alpha: f32,
}

fn at(i: u32) -> vec4f {
  let j = 3u * i;
  return frame.mvp * vec4f(xyz[j], xyz[j + 1u], xyz[j + 2u], 1.0);
}
fn probe(i: u32) -> vec4f {
  let j = 3u * i;
  return frame.mvp * vec4f(bitcast<vec3f>(vec3u(more[j], more[j + 1u], more[j + 2u])), 1.0);
}

@vertex fn vertex(@builtin(vertex_index) corner: u32, @builtin(instance_index) index: u32) -> Vertex {
  let x = select(-1.0, 1.0, corner == 1u || corner >= 4u);
  let y = select(-1.0, 1.0, corner == 2u || corner == 3u || corner == 5u);
  let pixel = vec2f(frame.style.z) / frame.style.xy;
  var p: vec4f;
  var opacity = 1.0;
  var size = 1.9;
  let count = frame.layoutInfo.y;
  if (frame.layoutInfo.x == 0u) {
    // kNN. Each packed Crater row starts with an index, followed by d².
    if (index < 2u * count) {
      let row = index % count;
      let sampleId = rows[row * 2u];
      if (sampleId == 0xffffffffu) { return Vertex(vec4f(0.0, 0.0, 0.0, 1.0), 0.0); }
      p = at(sampleId);
      if (index < count) {
        let q = probe(row / frame.layoutInfo.z);
        let axis = (p.xy / p.w - q.xy / q.w) * frame.style.xy;
        let normal = vec2f(-axis.y, axis.x) / max(length(axis), 0.001);
        let end = select(q, p, x > 0.0);
        return Vertex(vec4f(end.xy + normal * y * 0.9 * pixel * end.w, 0.5 * (end.z + end.w), end.w), 0.7);
      }
      size = 2.4;
    } else {
      p = probe(index - 2u * count);
      size = 3.0;
    }
  } else if (frame.layoutInfo.x == 3u) {
    // The compact points are voxel centroids.
    p = at(index);
    size = 4.2;
  } else if (frame.layoutInfo.x == 4u) {
    // A duplicate group spans two or more source IDs.
    let repeated = rows[index + 1u] - rows[index] > 1u;
    p = at(index);
    size = select(1.6, 3.8, repeated);
    opacity = select(0.55, 1.0, repeated);
  } else {
    var flagged: bool;
    if (frame.layoutInfo.x == 1u) {
      // Statistical classification emits two compact, ordered ID buffers.
      flagged = index >= count;
      if (flagged) { p = at(more[index - count]); } else { p = at(rows[index]); }
    } else {
      // Radius classification retains one flag per input point.
      flagged = rows[index] != 0u;
      p = at(index);
    }
    opacity = select(1.0, 0.45, flagged);
    size = select(1.9, 5.0, flagged);
  }
  let xy = p.xy + vec2f(x, y) * size * pixel * p.w;
  return Vertex(vec4f(xy, 0.5 * (p.z + p.w), p.w), opacity);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let ink = mix(0.02, 0.94, frame.style.w);
  return vec4f(vec3f(ink * v.alpha), v.alpha);
}
`;

// Classify the radius counts on device. Only the four-byte count needed by
// the HTML caption is copied out. Per-sample flags remain on the GPU.
const threshold = /* wgsl */ `
@group(0) @binding(0) var<storage, read> counts: array<u32>;
@group(0) @binding(1) var<storage, read_write> flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> total: atomic<u32>;
@group(0) @binding(3) var<uniform> minimum: u32;

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < arrayLength(&flags)) {
    let bit = select(0u, 1u, counts[gid.x] < minimum);
    flags[gid.x] = bit;
    if (bit != 0u) { atomicAdd(&total, 1u); }
  }
}
`;

interface Frame {
  resources: Held[];
  group: GPUBindGroup;
  instances: number;
  mode: number;
  split: number;
  k: number;
  ratio: number;
}

export class CloudView {
  private readonly context: GPUCanvasContext;
  private readonly format = navigator.gpu.getPreferredCanvasFormat();
  private readonly device: GPUDevice;
  private readonly uniforms = new Float32Array(24);
  private readonly camera: GPUBuffer;
  private pipeline?: GPURenderPipeline;
  private classifier?: GPUComputePipeline;
  private current?: Frame;

  constructor(private gpu: Device, private canvas: OffscreenCanvas) {
    this.device = gpu.gpuDevice;
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas unavailable');
    this.context = context;
    context.configure({ device: this.device, format: this.format, alphaMode: 'premultiplied' });
    this.camera = this.device.createBuffer({ size: this.uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  private async sparse(counts: GPUBuffer, flags: GPUBuffer, n: number, minimum: number) {
    const device = this.device;
    this.classifier ??= await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: threshold }), entryPoint: 'classify' },
    });
    const total = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const floor = device.createBuffer({ size: 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const status = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      device.queue.writeBuffer(floor, 0, new Uint32Array([minimum]));
      const group = device.createBindGroup({
        layout: this.classifier.getBindGroupLayout(0),
        entries: [counts, flags, total, floor].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.classifier);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.end();
      encoder.copyBufferToBuffer(total, 0, status, 0, 4);
      device.queue.submit([encoder.finish()]);
      await status.mapAsync(GPUMapMode.READ);
      return new Uint32Array(status.getMappedRange())[0];
    } finally {
      status.destroy();
      floor.destroy();
      total.destroy();
    }
  }

  async show(req: Query, entry: { cloud?: Float32Array; gpuCloud?: Cloud }) {
    const device = this.device;
    const resources: Held[] = [];
    const make = (size: number, data?: Float32Array) => {
      const b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE, mappedAtCreation: !!data });
      resources.push({ free: () => b.destroy() });
      if (data) {
        new Float32Array(b.getMappedRange()).set(data);
        b.unmap();
      }
      return b;
    };

    try {
      const { points, a, b, call, ratio } = req;
      const source = call === 'knn' ? entry.cloud : points;
      if (!source) throw new Error('Missing source cloud');
      if (call === 'knn') entry.gpuCloud ??= this.gpu.preparePointCloud(source);
      let rows: GPUBuffer, more: GPUBuffer;
      let mode: number;
      let split = 0;
      let instances = source.length / 3;
      let value = 0;
      const start = performance.now();
      if (call === 'knn') {
        const hits = await entry.gpuCloud!.knnResident(points, a);
        resources.push(hits);
        mode = 0;
        split = points.length / 3 * a;
        instances = 2 * split + points.length / 3;
        rows = hits.buffer;
        more = rows; // replaced by the query positions below, outside the clock
        value = split;
      } else if (call === 'statisticalOutliers') {
        const classifier = this.gpu.prepareStatisticalOutliers(points, a);
        let result: Classification;
        try {
          result = await classifier.classifyResident(b);
        } finally {
          classifier.free();
        }
        resources.push(result);
        if (result.usedHostFallback !== false) throw new Error('GPU preview unavailable: This sample needs the CPU. Try another threshold.');
        mode = 1;
        value = result.outlierCount;
        split = result.inlierCount;
        if (split + value !== instances) throw new Error('Incomplete statistical classification');
        rows = result.inliersBuffer;
        more = result.outliersBuffer;
      } else {
        const cloud = this.gpu.preparePointCloud(points);
        try {
          const counts = await cloud.radiusCountsResident(a);
          try {
            mode = 2;
            rows = make(instances * 4);
            value = await this.sparse(counts.buffer, rows, instances, b);
            more = rows;
          } finally {
            counts.free();
          }
        } finally {
          cloud.free();
        }
      }
      const ms = performance.now() - start;
      // Camera and point sprites are for presentation, after compute completion.
      const positions = make(source.byteLength, source);
      if (call === 'knn') more = make(points.byteLength, points);
      await this.bind(positions, rows, more, { resources, instances, mode, split, k: call === 'knn' ? a : 0, ratio });
      return { ms, value };
    } catch (error) {
      resources.forEach(r => r.free());
      throw error;
    }
  }

  async showPoints(
    kind: 'voxelCentroids' | 'exactDuplicates',
    held: Held & { points: GPUBuffer; offsets: GPUBuffer; count: number },
    ratio: number,
  ) {
    try {
      await this.bind(held.points, held.offsets, held.offsets, {
        resources: [held], instances: held.count, mode: kind === 'voxelCentroids' ? 3 : 4, split: 0, k: 0, ratio,
      });
    } catch (error) {
      held.free();
      throw error;
    }
  }

  private async bind(positions: GPUBuffer, rows: GPUBuffer, more: GPUBuffer, frame: Omit<Frame, 'group'>) {
    const device = this.device;
    if (!this.pipeline) {
      const module = device.createShaderModule({ code: shader });
      const blend = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } as const;
      this.pipeline = await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: 'vertex' },
        fragment: { module, entryPoint: 'fragment', targets: [{ format: this.format, blend: { color: blend, alpha: blend } }] },
      });
    }
    const group = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [this.camera, positions, rows, more].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.current?.resources.forEach(r => r.free());
    this.current = { ...frame, group };
  }

  draw(matrix: Float32Array, _modelView: Float32Array, width: number, height: number, dark: boolean) {
    if (!this.pipeline || !this.current || !width || !height) return;
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    const { group, instances, mode, split, k, ratio } = this.current;
    this.uniforms.set(matrix);
    this.uniforms.set([width, height, ratio, +dark], 16);
    new Uint32Array(this.uniforms.buffer).set([mode, split, k, 0], 20);
    this.device.queue.writeBuffer(this.camera, 0, this.uniforms);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store',
      }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, group);
    pass.draw(6, instances);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  close() {
    this.current?.resources.forEach(r => r.free());
    this.current = undefined;
    this.camera.destroy();
    this.context.unconfigure();
  }
}
