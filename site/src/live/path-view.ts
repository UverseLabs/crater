/// <reference types="@webgpu/types" />
import { FieldView, fieldCamera } from './field-view';
import type { Request } from './protocol';

type Source = { positions: Float32Array; indices: Uint32Array };
type RequestPath = Extract<Request, { op: 'segment-resident' | 'geodesic-resident' }>;
type Regions = [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, number];
type Distances = [GPUBuffer, GPUBuffer, GPUBuffer, number];
interface Segmentation {
  segment(angle: number, resident: true): Promise<Regions>;
  free(): void;
}
interface Geodesic {
  distances(sources: Uint32Array, resident: true): Promise<Distances | null>;
  free(): void;
}
interface PathDevice {
  prepareSegmentation(positions: Float32Array, indices: Uint32Array): Segmentation;
  prepareEdgeGeodesic(positions: Float32Array, indices: Uint32Array): Geodesic;
}

export function requireGpuDistances<T>(field: T | null): T {
  if (field === null) throw new Error('GPU preview unavailable: These sources need the CPU. Try another vertex.');
  return field;
}

// Resolve display attributes on the device. These passes consume the fenced
// Crater fields after timing and never alter or read them back to JavaScript.
const regionAttributes = `
@group(0) @binding(0) var<storage, read> points: array<vec4f>;
@group(0) @binding(1) var<storage, read> faces: array<vec4u>;
@group(0) @binding(2) var<storage, read> labels: array<u32>;
@group(0) @binding(3) var<storage, read> edges: array<vec4u>;
@group(0) @binding(4) var<storage, read> incidents: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> attrs: array<atomic<i32>>;
@group(0) @binding(6) var<uniform> fit: vec4f;

fn border(incident: vec4u) {
  // Edge k is opposite barycentric coordinate k + 2.
  let masks = (arrayLength(&faces) + 1u) * 4u;
  atomicOr(&attrs[masks + incident.x], 1i << ((incident.y + 2u) % 3u));
}

@compute @workgroup_size(64) fn attributes(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let n = arrayLength(&faces);
  if i < n {
    let tri = faces[i];
    let centre = (points[tri.x].xyz + points[tri.y].xyz + points[tri.z].xyz) / 3.0;
    let shift = vec3i(round((centre - fit.xyz) * fit.w));
    // One extra slot groups unassigned faces (u32::MAX).
    let base = min(labels[i], n) * 4u;
    atomicAdd(&attrs[base], shift.x);
    atomicAdd(&attrs[base + 1u], shift.y);
    atomicAdd(&attrs[base + 2u], shift.z);
    atomicAdd(&attrs[base + 3u], 1);
  }
  if i < arrayLength(&edges) {
    let edge = edges[i];
    // Pair incidents in triangle order just as the CPU preview does.
    for (var k = 0u; k < edge.w; k += 2u) {
      let a = incidents[edge.z + k];
      if k + 1u == edge.w {
        border(a);
      } else {
        let b = incidents[edge.z + k + 1u];
        if labels[a.x] != labels[b.x] { border(a); border(b); }
      }
    }
  }
}
`;

// Distances are nonnegative f64 values in (lo, hi) bit order. Round to
// binary32 as the host view does, retaining +infinity for unreachable vertices.
const distanceAttributes = `
@group(0) @binding(0) var<storage, read> raw: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> attrs: array<atomic<u32>>;
fn binary32(d: vec2u) -> u32 {
  let e = d.y >> 20u;
  if e < 873u { return 0u; }
  if e > 1150u { return 0x7f800000u; }
  let mantissa = ((d.y & 0xfffffu) << 3u) | (d.x >> 29u);
  let tail = d.x & 0x1fffffffu;
  var bits = ((max(e, 896u) - 896u) << 23u) | mantissa;
  var roundBit = 0x10000000u;
  var remainder = tail;
  if e <= 896u {
    let shift = 897u - e;
    let significand = mantissa | 0x800000u;
    bits = significand >> shift;
    roundBit = 1u << (shift - 1u);
    remainder = significand & ((1u << shift) - 1u);
    if remainder == roundBit && tail != 0u { return bits + 1u; }
  }
  return bits + select(0u, 1u, remainder > roundBit || (remainder == roundBit && (bits & 1u) != 0u));
}
@compute @workgroup_size(64) fn attributes(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if i + 1u >= arrayLength(&attrs) { return; }
  let bits = binary32(raw[i]);
  atomicStore(&attrs[i + 1u], bits);
  if bits < 0x7f800000u { atomicMax(&attrs[0], bits); }
}
`;

const surface = fieldCamera + `
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read> faces: array<vec4u>;

fn plaster(eye: vec3f, tone: f32, ink: f32) -> vec4f {
  let n = normalize(cross(dpdy(eye), dpdx(eye)));
  let key = normalize(vec3f(-0.53, 0.72, 0.62));
  let diffuse = smoothstep(-0.82, 1.0, dot(n, key));
  let fill = 0.40 + 0.05 * camera.screen.z + 0.04 * n.y;
  let shine = pow(max(0.0, dot(n, normalize(key - normalize(eye)))), 14.0);
  let base = vec3f(1.0, 0.997, 0.985) * (mix(fill, 0.935, diffuse) + 0.055 * shine);
  return vec4f(mix(base * tone, vec3f(0.04), ink), 1.0);
}
`;

const regionShader = surface + `
@group(0) @binding(3) var<storage, read> labels: array<u32>;
@group(0) @binding(4) var<storage, read> attrs: array<i32>;
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
  @location(1) @interpolate(linear, centroid) bary: vec3f,
  @location(2) @interpolate(flat) mask: u32,
  @location(3) @interpolate(flat) tone: f32,
}
@vertex fn vertex(@builtin(vertex_index) corner: u32) -> Vertex {
  let f = corner / 3u;
  let k = corner % 3u;
  let n = arrayLength(&faces);
  let label = labels[f];
  let offset = min(label, n) * 4u;
  let sum = vec3f(f32(attrs[offset]), f32(attrs[offset + 1u]), f32(attrs[offset + 2u]));
  let shift = sum * camera.params.x / max(1.0, f32(attrs[offset + 3u]));
  let p = vec4f(points[faces[f][k]].xyz + shift, 1.0);
  let gl = camera.mvp * p;
  let tone = select(0.15 + 0.85 * fract(f32(label) * 0.6180339), 1.0, label == 0xffffffffu);
  var bary = vec3f(0.0);
  bary[k] = 1.0;
  let mask = u32(attrs[4u * (n + 1u) + f]);
  return Vertex(vec4f(gl.xy, 0.5 * (gl.z + gl.w), gl.w), (camera.mv * p).xyz, bary, mask, sqrt(0.44 + 0.56 * tone));
}
@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let dx = dpdx(v.bary);
  let dy = dpdy(v.bary);
  let d = v.bary * inverseSqrt(max(dx * dx + dy * dy, vec3f(1e-12)));
  let borders = (vec3u(v.mask) & vec3u(1u, 2u, 4u)) != vec3u(0u);
  let edge = select(vec3f(10.0), d, borders);
  let ink = 1.0 - smoothstep(0.35, 1.55, min(edge.x, min(edge.y, edge.z)));
  return plaster(v.eye, v.tone, ink);
}
`;

const distanceShader = surface + `
@group(0) @binding(3) var<storage, read> attrs: array<u32>;
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
  @location(1) field: f32,
}
@vertex fn vertex(@builtin(vertex_index) corner: u32) -> Vertex {
  let v = faces[corner / 3u][corner % 3u];
  let p = vec4f(points[v].xyz, 1.0);
  let gl = camera.mvp * p;
  var field = 1.0;
  if attrs[0] > 0u && attrs[v + 1u] < 0x7f800000u {
    field = bitcast<f32>(attrs[v + 1u]) / bitcast<f32>(attrs[0]);
  }
  return Vertex(vec4f(gl.xy, 0.5 * (gl.z + gl.w), gl.w), (camera.mv * p).xyz, field);
}
@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let f = v.field * 26.0;
  let w = max(fwidth(f), 1e-4);
  let line = abs(fract(f + 0.5) - 0.5);
  let h = camera.params.x * 0.65;
  let ink = 1.0 - smoothstep((h - 0.5) * w, (h + 0.5) * w, line);
  let source = 1.0 - smoothstep(0.004, 0.004 + max(fwidth(v.field), 1e-6), v.field);
  return plaster(v.eye, 1.0, max(ink, source));
}
`;

export class PathView extends FieldView {
  private key = '';
  private regions?: Segmentation;
  private paths?: Geodesic;
  private attributes?: GPUBuffer;
  private fit?: GPUBuffer;
  private prepass?: GPUComputePipeline;

  constructor(private readonly gpu: GPUDevice, canvas: OffscreenCanvas) {
    super(gpu, canvas);
  }

  async solve(device: PathDevice, m: Source, req: RequestPath) {
    const key = req.op + '/' + req.name;
    const faces = m.indices.length / 3;
    if (this.key !== key) {
      this.release();
      if (req.op === 'segment-resident') {
        this.regions = device.prepareSegmentation(m.positions, m.indices);
      } else {
        this.paths = device.prepareEdgeGeodesic(m.positions, m.indices);
      }
      this.key = key;
    }

    if (req.op === 'segment-resident') {
      const t0 = performance.now();
      const [points, triangles, labels, edges, incidents, count] = await this.regions!.segment(req.angle, true);
      const ms = performance.now() - t0;
      // Fixed-point shifts stay in signed 32 bits even for a single region.
      const scale = Math.floor(2e9 / faces) / req.radius;
      this.fit ??= this.gpu.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.gpu.queue.writeBuffer(this.fit, 0, new Float32Array([...req.centre, scale]));
      const attrs = await this.prepare(regionAttributes, 5 * faces + 4, Math.max(faces, edges.size / 16),
        [points, triangles, labels, edges, incidents], this.fit);
      await this.paint(regionShader, [points, triangles, labels, attrs], faces, { params: [0.32 * req.explode / scale] });
      return { ms, value: count };
    }

    const t0 = performance.now();
    const result = await this.paths!.distances(req.sources, true);
    const ms = performance.now() - t0;
    const [points, triangles, distances, count] = requireGpuDistances(result);
    const attrs = await this.prepare(distanceAttributes, count + 1, count, [distances]);
    await this.paint(distanceShader, [points, triangles, attrs], faces, { params: [req.pixelRatio] });
    return { ms, value: count };
  }

  private async prepare(shader: string, words: number, items: number, buffers: GPUBuffer[], fit?: GPUBuffer) {
    const gpu = this.gpu;
    this.prepass ??= await gpu.createComputePipelineAsync({
      layout: 'auto', compute: { module: gpu.createShaderModule({ code: shader }), entryPoint: 'attributes' },
    });
    this.attributes ??= gpu.createBuffer({ size: 4 * words, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    buffers.push(this.attributes);
    if (fit) buffers.push(fit);
    const group = gpu.createBindGroup({
      layout: this.prepass.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const encoder = gpu.createCommandEncoder();
    encoder.clearBuffer(this.attributes);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.prepass);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(items / 64));
    pass.end();
    gpu.queue.submit([encoder.finish()]);
    return this.attributes;
  }

  private release() {
    this.key = '';
    this.regions?.free();
    this.paths?.free();
    this.attributes?.destroy();
    this.fit?.destroy();
    this.regions = undefined;
    this.paths = undefined;
    this.attributes = undefined;
    this.fit = undefined;
    this.prepass = undefined;
  }

  override close() {
    this.release();
    super.close();
  }
}
