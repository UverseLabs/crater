/// <reference types="@webgpu/types" />

import { fieldCamera, FieldView } from './field-view';
import { fieldStroke } from './field-shader';
import { creasePlan, type Device, type Source, type TopologyBuffers } from './topology-gpu';
import type { ResidentSource } from './protocol';

type Input = Extract<ResidentSource, { op: 'topology-resident' }>;

// Same single-use test as the CPU decoder of the downloaded edge/face CSR.
// Crater guarantees a u32 total use count even though offsets are u64.
const boundaryShader = /* wgsl */ `
@group(0) @binding(0) var<storage, read> edges: array<vec2u>;
@group(0) @binding(1) var<storage, read> offsets: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> lines: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> total: atomic<u32>;

@compute @workgroup_size(128)
fn boundary(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&lines)) { return; }
  if (offsets[i + 1u].x - offsets[i].x == 1u) {
    let dst = atomicAdd(&total, 1u);
    lines[dst] = edges[i];
  }
}
`;

const sourceLayout = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;

fn point(index: u32) -> vec3f {
  let k = 3u * index;
  return vec3f(positions[k], positions[k + 1u], positions[k + 2u]);
}
fn project(p: vec3f) -> vec4f {
  let clip = camera.mvp * vec4f(p, 1.0);
  return vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w);
}
`;

// The WebGL model draws the input. Depth-test the GPU strokes against that
// same indexed input, using only device-resident results for the edge pairs.
const lineShader = sourceLayout + fieldStroke + /* wgsl */ `
@group(0) @binding(3) var<storage, read> pairs: array<vec2u>;
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return project(point(triangles[i]));
}
@fragment fn fragment() -> @location(0) vec4f { return vec4f(0.0); }
@vertex fn needle(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  let e = pairs[i];
  if (arrayLength(&triangles) < 3u || max(e.x, e.y) >= arrayLength(&positions) / 3u) {
    return vec4f(2.0, 2.0, 0.0, 1.0);
  }
  return stroke(point(e.x), point(e.y), v);
}
`;

const surfaceShader = sourceLayout + /* wgsl */ `
@group(0) @binding(3) var<storage, read> provenance: array<u32>;
@group(0) @binding(4) var<uniform> phase: vec4f;
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
  @location(1) flipped: f32,
  @location(2) tone: f32,
}
fn surface(p: vec3f, flip: f32, tone: f32) -> Vertex {
  return Vertex(project(p), (camera.mv * vec4f(p, 1.0)).xyz, flip, tone);
}
@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let n = normalize(cross(dpdy(v.eye), dpdx(v.eye))) * (1.0 - 2.0 * v.flipped);
  let light = normalize(vec3f(-0.53, 0.72, 0.62));
  let diffuse = smoothstep(-0.82, 1.0, dot(n, light));
  let fill = 0.40 + 0.05 * camera.screen.z + 0.04 * n.y;
  let glint = pow(max(0.0, dot(n, normalize(light - normalize(v.eye)))), 14.0);
  let color = vec3f(1.0, 0.997, 0.985) * (mix(fill, 0.935, diffuse) + 0.055 * glint);
  let pixel = clamp(camera.screen.x / 400.0, 1.0, 2.0);
  let h = abs(fract((v.clip.x - v.clip.y) / (7.0 * pixel)) - 0.5) * 7.0;
  let hatch = (1.0 - smoothstep(0.75 - 0.5 / pixel, 0.75 + 0.5 / pixel, h)) * v.flipped;
  return vec4f(mix(color * sqrt(0.44 + 0.56 * v.tone), vec3f(0.105), hatch * 0.85), 1.0);
}
`;

const orientationShader = surfaceShader + /* wgsl */ `
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
  let flip = f32(provenance[i / 3u] & 1u);
  return surface(point(triangles[i]), flip * (1.0 - phase.x), 1.0);
}
`;

// Map the retained faces by their sorted source IDs. Draw discarded copies
// from the original soup only during the exploded part of the animation.
const cleanupShader = surfaceShader + /* wgsl */ `
@group(0) @binding(5) var<storage, read> soup: array<f32>;
@group(0) @binding(6) var<storage, read> tones: array<f32>;
fn original(i: u32) -> vec3f {
  let k = 3u * i;
  return vec3f(soup[k], soup[k + 1u], soup[k + 2u]);
}
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
  let f = i / 3u;
  let count = u32(camera.params.x);
  var lo = 0u;
  var hi = count;
  while (lo < hi) {
    let mid = (lo + hi) / 2u;
    if (provenance[mid] < f) { lo = mid + 1u; } else { hi = mid; }
  }
  var p = original(i);
  if (lo < count && provenance[lo] == f) {
    p = point(triangles[lo * 3u + i % 3u]);
  } else if (phase.x >= 1.0) {
    return Vertex(vec4f(2.0, 2.0, 0.0, 1.0), vec3f(0.0), 0.0, 0.0);
  }
  let first = 3u * f;
  let centre = (original(first) + original(first + 1u) + original(first + 2u)) / 3.0;
  let explode = 0.24 * (1.0 - phase.x) * select(1.0, 1.5, tones[f] < 1.0);
  return surface(p + centre * explode, 0.0, tones[f]);
}
`;

export class TopologyView extends FieldView {
  private previous?: () => void;
  private positions?: GPUBuffer;
  private sourceFaces?: GPUBuffer;
  private motion: GPUBuffer;
  private boundaryPipeline?: GPUComputePipeline;

  constructor(private gpu: Device, canvas: OffscreenCanvas) {
    super(gpu.gpuDevice, canvas);
    this.motion = gpu.gpuDevice.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  move(progress: number) {
    this.gpu.gpuDevice.queue.writeBuffer(this.motion, 0, new Float32Array([progress]));
    return { ms: 0, value: null };
  }

  private upload(data: Float32Array | Uint32Array): GPUBuffer {
    const d = this.gpu.gpuDevice;
    const buffer = d.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
    return buffer;
  }

  // Compact the one-use edges on the device. Only the number of segments
  // is needed by the readout and the draw call.
  private async boundary(csr: TopologyBuffers, lines: GPUBuffer): Promise<number> {
    const d = this.gpu.gpuDevice;
    const total = d.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const count = d.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const pipeline = this.boundaryPipeline!;
      const encoder = d.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, d.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [csr.buffer(0), csr.buffer(1), lines, total].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }));
      pass.dispatchWorkgroups(Math.ceil(csr.count / 128));
      pass.end();
      encoder.copyBufferToBuffer(total, 0, count, 0, 4);
      d.queue.submit([encoder.finish()]);
      await count.mapAsync(GPUMapMode.READ);
      const n = new Uint32Array(count.getMappedRange())[0];
      if (n > csr.count) throw new Error('Invalid GPU boundary count');
      return n;
    } finally {
      count.destroy();
      total.destroy();
    }
  }

  async solve(req: Input, lookup: (name: string) => Source) {
    const d = this.gpu.gpuDevice;
    const owned: GPUBuffer[] = [];
    let lease: TopologyBuffers | undefined;
    const release = () => {
      for (const b of owned) b.destroy();
      lease?.free();
    };
    const keep = (b: GPUBuffer) => { owned.push(b); return b; };
    let value: number | { faces: number; vertices: number };
    let ms: number;
    try {
      if (req.call === 'cleanupSoup') {
        const faces = req.positions.length / 9;
        if (faces !== req.tones.length || !faces) throw new Error('Invalid cleanup source');
        const start = performance.now();
        lease = await this.gpu.siteCleanupResident(req.positions);
        ms = performance.now() - start;
        if (!lease.count || lease.count > faces || !lease.extra || lease.extra > faces * 3) {
          throw new Error('Incomplete cleaned mesh');
        }
        value = { faces: lease.count, vertices: lease.extra };
        await this.paint(cleanupShader, [
          lease.buffer(0), lease.buffer(1), lease.buffer(2), this.motion,
          keep(this.upload(req.positions)), keep(this.upload(req.tones)),
        ], faces, { params: [lease.count] });
        this.move(req.progress);
      } else {
        const source = lookup(req.name);
        this.positions ??= this.upload(source.positions);
        if (req.call === 'orient') {
          const start = performance.now();
          lease = await this.gpu.siteOrientationResident(source.positions, req.indices);
          ms = performance.now() - start;
          if (lease.count * 3 !== req.indices.length || lease.extra > lease.count) {
            throw new Error('Incomplete oriented mesh');
          }
          value = lease.extra;
          await this.paint(orientationShader, [this.positions, lease.buffer(0), lease.buffer(1), this.motion], lease.count);
          this.move(req.progress);
        } else {
          let faces: GPUBuffer, lines: GPUBuffer, triangles: number;
          if (req.call === 'boundaryEdges') {
            if (!req.indices.length) throw new Error('GPU preview unavailable: Leave some faces to build GPU adjacency.');
            faces = keep(this.upload(req.indices));
            triangles = req.indices.length / 3;
            this.boundaryPipeline ??= await d.createComputePipelineAsync({
              layout: 'auto', compute: { module: d.createShaderModule({ code: boundaryShader }), entryPoint: 'boundary' },
            });
            const start = performance.now();
            lease = await this.gpu.siteAdjacencyResident(source.positions.length / 3, req.indices);
            if (!lease.count || lease.extra !== req.indices.length) throw new Error('Incomplete GPU adjacency');
            lines = keep(d.createBuffer({ size: lease.count * 8, usage: GPUBufferUsage.STORAGE }));
            value = await this.boundary(lease, lines);
            ms = performance.now() - start;
          } else {
            this.sourceFaces ??= this.upload(source.indices);
            faces = this.sourceFaces;
            triangles = source.indices.length / 3;
            const plan = creasePlan(this.gpu, source);
            const start = performance.now();
            lease = await plan.extractResident(req.angle);
            ms = performance.now() - start;
            value = lease.count;
            if (value > source.indices.length) throw new Error('Invalid GPU crease count');
            // The plan reuses its output on the next angle change. Snapshot
            // this frame on the GPU before allowing that extraction.
            lines = keep(d.createBuffer({ size: Math.max(1, value) * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
            if (value) {
              const encoder = d.createCommandEncoder();
              encoder.copyBufferToBuffer(lease.buffer(0), 0, lines, 0, value * 8);
              d.queue.submit([encoder.finish()]);
            }
          }
          await this.paint(lineShader, [this.positions, faces, lines], triangles, { instances: value });
        }
      }
      this.previous?.();
      this.previous = release;
      return { ms, value };
    } catch (error) {
      release();
      throw error;
    }
  }

  close() {
    this.previous?.();
    this.previous = undefined;
    this.positions?.destroy();
    this.sourceFaces?.destroy();
    this.motion.destroy();
    super.close();
  }
}
