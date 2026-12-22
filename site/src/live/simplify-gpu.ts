/// <reference types="@webgpu/types" />

import type { SphereArgs } from './protocol';

export interface PackedMesh {
  gpuDevice: GPUDevice;
  positionBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  vertexCount: number;
  triangleCount: number;
  /** Offsets and strides are in 32-bit words, e.g. Crater's four-word hull records. */
  positionOffset?: number;
  positionStride?: 3 | 4;
  faceOffset?: number;
  faceStride?: 3 | 4;
  wireOnly?: boolean;
  wireOpacity?: number;
  free(): void;
}

// Crater consumes the preparation in run(). Only the finished mesh needs
// releasing. Each call starts from the original source, including at 100%.
async function solveMesh(gpu: any, positions: Float32Array, indices: Uint32Array, target: number) {
  const plan = await gpu.prepareLargeResidentSimplifier(positions, indices, target);
  return plan.run();
}

export async function gpuSimplify(gpu: any, positions: Float32Array, indices: Uint32Array, target: number) {
  const start = performance.now();
  const mesh = await solveMesh(gpu, positions, indices, target);
  return download(mesh, start);
}

// uvSphere fences both packed buffers. Only the destination differs by mode.
export async function gpuSphere(generator: any, args: SphereArgs, view?: ResidentView) {
  const start = performance.now();
  const sphere = await generator.uvSphere(...args);
  const ms = performance.now() - start;
  let mesh: PackedMesh;
  try {
    const { device, positionBuffer, indexBuffer } = sphere;
    const [, segments, rings] = args;
    const surface = segments * (rings - 1);
    if (positionBuffer.size !== 12 * (surface + 2) || indexBuffer.size !== 24 * surface) {
      throw new Error('Incomplete UV sphere buffers');
    }
    mesh = {
      gpuDevice: device, positionBuffer, indexBuffer,
      vertexCount: surface + 2, triangleCount: 2 * surface,
      free: () => sphere.free(),
    };
  } catch (error) {
    sphere.free();
    throw error;
  }
  return view ? view.show(mesh, ms) : download(mesh, start);
}

// Strip a fourth metadata lane without converting f32 bit patterns.
function triples(data: ArrayBuffer, offset: number, count: number, stride: number): ArrayBuffer {
  if (stride === 3) return data.slice(offset, offset + 12 * count);
  const src = new Uint32Array(data, offset, stride * count);
  const out = new Uint32Array(3 * count);
  for (let i = 0, j = 0; i < src.length; i += stride) {
    out[j++] = src[i];
    out[j++] = src[i + 1];
    out[j++] = src[i + 2];
  }
  return out.buffer;
}

export async function download(mesh: PackedMesh, start: number) {
  let readback: GPUBuffer | undefined;
  try {
    const device: GPUDevice = mesh.gpuDevice;
    const xyz = mesh.positionStride ?? 3, face = mesh.faceStride ?? 3;
    const vertices = 4 * xyz * mesh.vertexCount;
    const triangles = 4 * face * mesh.triangleCount;
    readback = device.createBuffer({ size: vertices + triangles, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    if (vertices) encoder.copyBufferToBuffer(mesh.positionBuffer, 4 * (mesh.positionOffset ?? 0), readback, 0, vertices);
    if (triangles) encoder.copyBufferToBuffer(mesh.indexBuffer, 4 * (mesh.faceOffset ?? 0), readback, vertices, triangles);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = readback.getMappedRange();
    const value = {
      positions: new Float32Array(triples(data, 0, mesh.vertexCount, xyz)),
      indices: new Uint32Array(triples(data, vertices, mesh.triangleCount, face)),
    };
    const transfer: Transferable[] = [value.positions.buffer, value.indices.buffer];
    return { ms: performance.now() - start, value, transfer };
  } finally {
    readback?.destroy();
    mesh.free();
  }
}

// Pull the packed Crater indices directly in the vertex stage. This also
// gives each corner its own barycentrics without duplicating the vertices.
const shader = /* wgsl */ `
struct Camera {
  mvp: mat4x4f,
  modelView: mat4x4f,
  style: vec4f,
  records: vec4u,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> xyz: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;

struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
  @location(1) @interpolate(linear, centroid) bary: vec3f,
}

@vertex fn vertex(@builtin(vertex_index) corner: u32) -> Vertex {
  let face = camera.records.z + (corner / 3u) * camera.records.w;
  let offset = camera.records.x + camera.records.y * indices[face + corner % 3u];
  let p = vec4f(xyz[offset], xyz[offset + 1u], xyz[offset + 2u], 1.0);
  let gl = camera.mvp * p;
  var bary = vec3f(0.0);
  bary[corner % 3u] = 1.0;
  return Vertex(vec4f(gl.xy, 0.5 * (gl.z + gl.w), gl.w), (camera.modelView * p).xyz, bary);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let normal = normalize(cross(dpdy(v.eye), dpdx(v.eye)));
  let light = normalize(vec3f(-0.53, 0.72, 0.62));
  let view = normalize(-v.eye);
  let diffuse = smoothstep(-0.82, 1.0, dot(normal, light));
  let glint = pow(max(0.0, dot(normal, normalize(light + view))), 14.0);
  let fill = 0.40 + 0.05 * camera.style.x + 0.04 * normal.y;
  let plaster = vec3f(1.0, 0.997, 0.985) * (mix(fill, 0.935, diffuse) + 0.055 * glint);

  // Distance to the nearest edge in physical pixels.
  let dx = dpdx(v.bary);
  let dy = dpdy(v.bary);
  let dist = v.bary * inverseSqrt(max(dx * dx + dy * dy, vec3f(1e-12)));
  let wire = 1.0 - smoothstep(0.0, 0.94, min(dist.x, min(dist.y, dist.z)));
  if (camera.style.z > 0.5) {
    if (wire <= 0.0) { discard; }
    let alpha = wire * camera.style.y;
    let ink = mix(0.08, 0.95, camera.style.x);
    return vec4f(vec3f(ink * alpha), alpha);
  }
  return vec4f(mix(plaster, vec3f(0.17), wire * camera.style.y), 1.0);
}
`;

interface RenderState {
  device: GPUDevice;
  pipeline: GPURenderPipeline;
  camera: GPUBuffer;
  color?: GPUTexture;
  depth?: GPUTexture;
}

export class ResidentView {
  private readonly context: GPUCanvasContext;
  private readonly format = navigator.gpu.getPreferredCanvasFormat();
  private readonly frame = new Float32Array(40);
  private readonly records = new Uint32Array(this.frame.buffer, 36 * 4, 4);
  private state?: RenderState;
  private current?: { mesh: PackedMesh; group: GPUBindGroup; triangles: number };
  private closed = false;

  constructor(private readonly canvas: OffscreenCanvas) {
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas unavailable');
    this.context = context;
  }

  private async prepare(device: GPUDevice): Promise<RenderState> {
    if (this.state) {
      if (this.state.device !== device) throw new Error('WebGPU device changed');
      return this.state;
    }
    const module = device.createShaderModule({ code: shader });
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module, entryPoint: 'vertex' },
      fragment: { module, entryPoint: 'fragment', targets: [{ format: this.format }] },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: 4 },
    });
    if (this.closed) throw new Error('Simplification view closed');
    this.context.configure({ device, format: this.format, alphaMode: 'premultiplied' });
    const camera = device.createBuffer({ size: this.frame.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    return (this.state = { device, pipeline, camera });
  }

  async solve(gpu: any, positions: Float32Array, indices: Uint32Array, target: number): Promise<{ ms: number; value: number }> {
    if (this.closed) throw new Error('Simplification view closed');
    const start = performance.now();
    const mesh = await solveMesh(gpu, positions, indices, target);
    // run() fences the complete result. Presentation is outside the measurement.
    return this.show(mesh, performance.now() - start);
  }

  async show(mesh: PackedMesh, ms: number): Promise<{ ms: number; value: number }> {
    try {
      if (this.closed) throw new Error('Simplification view closed');
      const { device, pipeline, camera } = await this.prepare(mesh.gpuDevice);
      if (this.closed) throw new Error('Simplification view closed');
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: camera } },
          { binding: 1, resource: { buffer: mesh.positionBuffer } },
          { binding: 2, resource: { buffer: mesh.indexBuffer } },
        ],
      });
      const triangles: number = mesh.triangleCount;
      this.current?.mesh.free();
      this.current = { mesh, group, triangles };
      return { ms, value: triangles };
    } catch (error) {
      mesh.free();
      throw error;
    }
  }

  draw(matrix: Float32Array, modelView: Float32Array, width: number, height: number, dark: boolean): void {
    const state = this.state;
    if (!state || !this.current || width < 1 || height < 1) return;
    const { device, camera, pipeline } = state;
    const { group, triangles, mesh } = this.current;
    if (!state.color || !state.depth || this.canvas.width !== width || this.canvas.height !== height) {
      state.color?.destroy();
      state.depth?.destroy();
      this.canvas.width = width;
      this.canvas.height = height;
      const target = { size: { width, height }, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT };
      state.color = device.createTexture({ ...target, format: this.format });
      state.depth = device.createTexture({ ...target, format: 'depth24plus' });
    }
    this.frame.set(matrix);
    this.frame.set(modelView, 16);
    this.frame[32] = Number(dark);
    this.frame[33] = mesh.wireOpacity ?? Math.min(0.5, Math.max(0.12, 0.5 * Math.sqrt(1500 / triangles)));
    this.frame[34] = Number(!!mesh.wireOnly);
    this.records.set([mesh.positionOffset ?? 0, mesh.positionStride ?? 3, mesh.faceOffset ?? 0, mesh.faceStride ?? 3]);
    device.queue.writeBuffer(camera, 0, this.frame);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: state.color.createView(),
        resolveTarget: this.context.getCurrentTexture().createView(),
        loadOp: 'clear',
        clearValue: [0, 0, 0, 0],
        storeOp: 'discard',
      }],
      depthStencilAttachment: {
        view: state.depth.createView(),
        depthLoadOp: 'clear',
        depthClearValue: 1,
        depthStoreOp: 'discard',
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(triangles * 3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.current?.mesh.free();
    this.current = undefined;
    this.state?.color?.destroy();
    this.state?.depth?.destroy();
    this.state?.camera.destroy();
    this.state = undefined;
    this.context.unconfigure();
  }
}
