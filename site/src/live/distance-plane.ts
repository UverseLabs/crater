/// <reference types="@webgpu/types" />

import type { ResidentSource } from './protocol';

type Grid = Extract<ResidentSource, { op: 'distance-resident' }>;
interface Query {
  prepareClosestPoints(points: Float32Array): {
    intoResidentRows(): Promise<{ buffer: GPUBuffer; free(): void }>;
  };
}
interface Source {
  positions: Float32Array;
  indices: Uint32Array;
  gpuQuery?: Query;
}
interface Device {
  gpuDevice: GPUDevice;
  prepareMesh(p: Float32Array, i: Uint32Array): Query;
}

// The host reads w.abs().sqrt() as a correctly rounded f32. WGSL sqrt may
// round differently. Extract the 24 root bits two input bits at a time,
// with the exact remainder deciding the final rounding.
const unpack = /* wgsl */ `
@group(0) @binding(0) var<storage, read> projections: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> distances: array<u32>;

fn distanceBits(word: u32) -> u32 {
  let magnitude = word & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x7f800000u) { return word; }
  var exponent = i32(magnitude >> 23u) - 127;
  var mantissa = magnitude & 0x7fffffu;
  if (exponent == -127) {
    let shift = countLeadingZeros(mantissa) - 8u;
    exponent = -126 - i32(shift);
    mantissa <<= shift;
  } else {
    mantissa |= 0x800000u;
  }
  var digits = mantissa << (7u + u32(exponent & 1));
  var root = 0u;
  var remainder = 0u;
  for (var i = 0u; i < 24u; i++) {
    remainder = (remainder << 2u) | (digits >> 30u);
    digits <<= 2u;
    let trial = (root << 2u) + 1u;
    root <<= 1u;
    if (remainder >= trial) {
      remainder -= trial;
      root++;
    }
  }
  if (remainder > root) { root++; }
  let scale = u32(127 + (exponent >> 1u)) << 23u;
  return (word & 0x80000000u) | (scale + root - 0x800000u);
}

@compute @workgroup_size(64) fn decode(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < arrayLength(&distances)) {
    distances[gid.x] = distanceBits(projections[gid.x].w);
  }
}
`;

// The first draw establishes mesh depth. The second draws the cut using
// the plate's distanceMaterial isolines and clamped bilinear sampling.
const shader = /* wgsl */ `
struct Frame {
  mvp: mat4x4f,
  plane: vec4f, // fixed axis, plane height, extent, grid size
  style: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> xyz: array<f32>;
@group(0) @binding(2) var<storage, read> faces: array<u32>;
@group(0) @binding(3) var<storage, read> field: array<f32>;

struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) visible: f32,
}

@vertex fn vertex(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Vertex {
  if (instance == 0u) {
    let base = 3u * faces[i];
    let p = frame.mvp * vec4f(xyz[base], xyz[base + 1u], xyz[base + 2u], 1.0);
    return Vertex(vec4f(p.xy, 0.5 * (p.z + p.w), p.w), vec2f(0.0), 0.0);
  }
  let x = select(0.0, 1.0, i == 1u || i >= 4u);
  let y = select(0.0, 1.0, i == 2u || i == 3u || i == 5u);
  let uv = vec2f(x,y);
  let loc = (uv * 2.0 - 1.0) * frame.plane.z;
  let h = frame.plane.y;
  var pos = vec3f(loc.x, loc.y, h);
  if (frame.plane.x == 0.0) { pos = vec3f(h, loc.x, loc.y); }
  if (frame.plane.x == 1.0) { pos = vec3f(loc.x, h, loc.y); }
  let p = frame.mvp * vec4f(pos, 1.0);
  return Vertex(vec4f(p.xy, 0.5 * (p.z + p.w), p.w), uv, 1.0);
}

fn bilinear(uv: vec2f) -> f32 {
  let n = frame.plane.w;
  let xy = clamp(uv * n - 0.5, vec2f(0.0), vec2f(n - 1.0));
  let lo = vec2u(xy);
  let hi = min(lo + 1u, vec2u(u32(n) - 1u));
  let a = lo.y * u32(n);
  let b = hi.y * u32(n);
  let t = fract(xy);
  return mix(mix(field[a + lo.x],field[a + hi.x],t.x), mix(field[b + lo.x],field[b + hi.x],t.x), t.y);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let d = bilinear(v.uv);
  let f = d * 26.0;
  let w = max(fwidth(f), 1e-4);
  let g = abs(fract(f + 0.5) - 0.5);
  let hl = 0.8 * frame.style.x;
  let line = 1.0 - smoothstep((hl - 0.5) * w, (hl + 0.5) * w, g);
  let hz = 1.4 * frame.style.x;
  let wd = max(fwidth(d), 1e-6);
  let zero = 1.0 - smoothstep((hz - 0.5) * wd, (hz + 0.5) * wd, abs(d));
  let fade = v.visible * (1.0 - smoothstep(0.36, 0.5, length(v.uv - 0.5)));
  let linear = mix(0.955, 0.02, max(line * 0.55, zero));
  let value = 1.055 * pow(linear, 1.0 / 2.4) - 0.055;
  return vec4f(vec3f(value * fade), fade);
}
`;

export class DistancePlane {
  private readonly context: GPUCanvasContext;
  private readonly format = navigator.gpu.getPreferredCanvasFormat();
  private readonly device: GPUDevice;
  private readonly frame = new Float32Array(24);
  private readonly camera: GPUBuffer;
  private pipeline?: GPURenderPipeline;
  private decoder?: GPUComputePipeline;
  private depth?: GPUTexture;
  private positions?: GPUBuffer;
  private indices?: GPUBuffer;
  private grid?: GPUBuffer;
  private group?: GPUBindGroup;

  constructor(private gpu: Device, private canvas: OffscreenCanvas) {
    this.device = gpu.gpuDevice;
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas unavailable');
    this.context = context;
    context.configure({ device: this.device, format: this.format, alphaMode: 'premultiplied' });
    this.camera = this.device.createBuffer({ size: this.frame.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  private upload(data: Uint32Array | Float32Array) {
    const b = this.device.createBuffer({ size: data.byteLength, mappedAtCreation: true, usage: GPUBufferUsage.STORAGE });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    b.unmap();
    return b;
  }

  async show(req: Grid, m: Source) {
    const { min, max, dimensions, extent, ratio } = req;
    const device = this.device;
    const fixed = dimensions.indexOf(1);
    const n = Math.max(...dimensions);
    const [nx, ny, nz] = dimensions;
    if (fixed < 0 || nx * ny * nz !== n * n) throw new Error('Invalid distance plane');
    const query = m.gpuQuery ??= this.gpu.prepareMesh(m.positions, m.indices);
    this.decoder ??= await device.createComputePipelineAsync({
      layout: 'auto', compute: { module: device.createShaderModule({ code: unpack }), entryPoint: 'decode' },
    });
    const step = dimensions.map((size, axis) => size === 1 ? 0 : (max[axis] - min[axis]) / (size - 1));
    const start = performance.now();
    // Same origin + step * index in f64, rounded once to f32, X fastest,
    // as GpuPreparedMeshQuery::prepare_distance_map_batch (unsigned).
    const points = new Float32Array(n * n * 3);
    let offset = 0;
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      points[offset++] = min[0] + step[0] * x;
      points[offset++] = min[1] + step[1] * y;
      points[offset++] = min[2] + step[2] * z;
    }
    const result = await query.prepareClosestPoints(points).intoResidentRows();
    try {
      if (this.grid?.size !== n * n * 4) {
        this.grid?.destroy();
        this.grid = device.createBuffer({ size: n * n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        this.group = undefined;
      }
      const group = device.createBindGroup({
        layout: this.decoder.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: result.buffer } }, { binding: 1, resource: { buffer: this.grid } }],
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.decoder);
      pass.setBindGroup(0,group);
      pass.dispatchWorkgroups(Math.ceil(n * n / 64));
      pass.end();
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    } finally {
      result.free();
    }
    const ms = performance.now() - start;
    if (!this.pipeline) {
      const module = device.createShaderModule({ code: shader });
      this.pipeline = await device.createRenderPipelineAsync({
        layout:'auto', vertex: { module, entryPoint: 'vertex' },
        fragment: { module, entryPoint: 'fragment', targets: [{ format: this.format }] },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal' },
      });
    }
    this.positions ??= this.upload(m.positions);
    this.indices ??= this.upload(m.indices);
    this.group ??= device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [this.camera, this.positions, this.indices, this.grid].map((buffer,binding) => ({ binding, resource:{buffer} })),
    });
    this.frame.set([fixed, min[fixed], extent, n, ratio], 16);
    return { ms, value: n * n };
  }

  draw(matrix: Float32Array, _modelView: Float32Array, width: number, height: number) {
    if (!this.pipeline || !this.group || !this.indices || !width || !height) return;
    if (this.canvas.width !== width || this.canvas.height !== height || !this.depth) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.depth?.destroy();
      this.depth = this.device.createTexture({ size: { width, height }, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    this.frame.set(matrix);
    this.device.queue.writeBuffer(this.camera, 0, this.frame);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }],
      depthStencilAttachment: { view: this.depth.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard' },
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group);
    pass.draw(this.indices.size / 4);
    pass.draw(6, 1, 0, 1);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  close() {
    this.positions?.destroy();
    this.indices?.destroy();
    this.grid?.destroy();
    this.camera.destroy();
    this.depth?.destroy();
    this.context.unconfigure();
  }
}
