/// <reference types="@webgpu/types" />
import { fieldCamera, FieldView } from './field-view';
import type { OffsetPlan } from './offset-minkowski-gpu';

const shader = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> packet: array<u32>;
@group(0) @binding(2) var<storage, read> source: array<f32>;
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
}

@vertex fn vertex(@builtin(vertex_index) corner: u32) -> Vertex {
  // Crater stores source-ordered XYZ and triangle records with a fourth ID word.
  let face = 26u + 4u * (packet[10u] + corner / 3u);
  let i = packet[face + corner % 3u];
  let p = 26u + 4u * i;
  let q = 3u * i;
  let before = vec3f(source[q], source[q + 1u], source[q + 2u]);
  let after = bitcast<vec3f>(vec3u(packet[p], packet[p + 1u], packet[p + 2u]));
  let pos = vec4f(mix(before, after, camera.params.x), 1.0);
  let gl = camera.mvp * pos;
  return Vertex(vec4f(gl.xy, 0.5 * (gl.z + gl.w), gl.w), (camera.mv * pos).xyz);
}
@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let n = normalize(cross(dpdy(v.eye), dpdx(v.eye)));
  let light = normalize(vec3f(-0.53, 0.72, 0.62));
  let view = normalize(-v.eye);
  let diffuse = smoothstep(-0.82, 1.0, dot(n, light));
  let glint = pow(max(0.0, dot(n, normalize(light + view))), 14.0);
  let fill = 0.4 + 0.04 * n.y;
  let plaster = vec3f(1.0, 0.997, 0.985) * (mix(fill, 0.935, diffuse) + 0.055 * glint);
  return vec4f(plaster, 1.0);
}
`;

interface ContactResult {
  readonly buffer: GPUBuffer;
  free(): void;
}

export class OffsetView extends FieldView {
  private readonly source: GPUBuffer;
  private readonly triangles: number;
  private held?: ContactResult;

  constructor(private gpu: GPUDevice, canvas: OffscreenCanvas, input: { positions: Float32Array; indices: Uint32Array }) {
    super(gpu, canvas);
    this.triangles = input.indices.length / 3;
    this.source = gpu.createBuffer({
      size: input.positions.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
    });
    new Float32Array(this.source.getMappedRange()).set(input.positions);
    this.source.unmap();
  }

  async run(plan: OffsetPlan, distance: number, progress: number) {
    const start = performance.now();
    const result = await plan.trySurface(distance);
    if (!result) throw new Error('GPU preview unavailable: The GPU could not verify this offset.');
    // trySurface fences the entire mesh and ordered contact report. Only the
    // display counters in the fixed-size header are needed on the host.
    const ms = performance.now() - start;
    let staging: GPUBuffer | undefined;
    try {
      const buffer = result.buffer;
      const size = 12 * 4;
      staging = this.gpu.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = this.gpu.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
      this.gpu.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(staging.getMappedRange());
      const tests = words[1], pairs = words[4], nv = words[10], nf = words[11];
      if (words[3] !== 0 || nv * 12 !== this.source.size || nf !== this.triangles ||
          buffer.size !== 4 * (26 + 4 * (nv + nf) + 3 * pairs)) throw new Error('Invalid offset report');
      await this.paint(shader, [buffer, this.source], nf, { params: [progress] });
      this.held?.free();
      this.held = result;
      return { ms, value: { tests, pairs } };
    } catch (error) {
      result.free();
      throw error;
    } finally {
      staging?.destroy();
    }
  }

  async glide(progress: number) {
    if (!this.held) throw new Error('No current offset result');
    await this.paint(shader, [this.held.buffer, this.source], this.triangles, { params: [progress] });
    return { ms: 0, value: null };
  }

  override close() {
    this.held?.free();
    this.source.destroy();
    super.close();
  }
}
