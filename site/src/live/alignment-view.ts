/// <reference types="@webgpu/types" />
import type { ResidentSource } from './protocol';
import { FieldView } from './field-view';
import { fieldDepth, fieldStroke } from './field-shader';

type Request = Extract<ResidentSource, { op: 'alignment-resident' }>;
interface Held { readonly buffer: GPUBuffer; free(): void }

// GpuPreparedRigidIcp::state_buffer, shared with the point-to-plane and
// similarity solvers. The scan is an input, only the solver supplies the pose.
const registered = fieldDepth + /* wgsl */ `
@group(0) @binding(3) var<storage, read> state: array<f32>;
@group(0) @binding(4) var<storage, read> scan: array<vec4f>;

@vertex fn needle(@builtin(vertex_index) corner: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  if (arrayLength(&xyz) == 0u || arrayLength(&faces) == 0u) { return vec4f(2.0, 2.0, 0.0, 1.0); }
  let q = normalize(vec4f(state[0], state[1], state[2], state[3]));
  let translation = vec3f(state[4], state[5], state[6]);
  let scale = select(1.0, state[24], camera.params.y > 0.0);
  let v = scale * scan[i].xyz;
  let moved = translation + v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
  let p = project(moved);
  let dx = select(-1.0, 1.0, (corner & 1u) != 0u);
  let dy = select(-1.0, 1.0, corner >= 2u);
  let offset = vec2f(dx, dy) * 2.2 * camera.params.x * p.w / camera.screen.xy;
  return vec4f(p.xy + offset, p.z - 0.00002 * p.w, p.w);
}
@fragment fn ink() -> @location(0) vec4f {
  let color = select(0.02, 0.94, camera.screen.z > 0.5);
  return vec4f(vec3f(color), 1.0);
}
`;

// GpuResidentSolidBounds::buffer contains little-endian binary64 fields.
// Narrow the normalized scene geometry for drawing only. Keep the original
// 80-word report, including its support witnesses, intact on the GPU.
const cage = fieldDepth + fieldStroke + /* wgsl */ `
@group(0) @binding(3) var<storage, read> boxWords: array<u32>;
fn narrow(i: u32) -> f32 {
  let lo = boxWords[i];
  let hi = boxWords[i + 1u];
  let exponent = (hi >> 20u) & 2047u;
  if (exponent < 897u) { return 0.0; }
  let fraction = ((hi & 0xfffffu) << 3u) | (lo >> 29u);
  let tail = lo & 0x1fffffffu;
  let roundUp = tail > 0x10000000u || (tail == 0x10000000u && (fraction & 1u) != 0u);
  let magnitude = ((exponent - 896u) << 23u) + fraction + select(0u, 1u, roundUp);
  return bitcast<f32>((hi & 0x80000000u) | magnitude);
}
fn triple(i: u32) -> vec3f { return vec3f(narrow(i), narrow(i + 2u), narrow(i + 4u)); }
fn halfAxis(i: u32) -> vec3f { return triple(6u + 6u*i) * narrow(24u + 2u*i); }

@vertex fn needle(@builtin(vertex_index) corner: u32, @builtin(instance_index) edge: u32) -> @builtin(position) vec4f {
  if (arrayLength(&xyz) == 0u || arrayLength(&faces) == 0u) { return vec4f(2.0, 2.0, 0.0, 1.0); }
  let axis = edge / 4u;
  let a = select(-1.0, 1.0, (edge & 1u) != 0u);
  let b = select(-1.0, 1.0, (edge & 2u) != 0u);
  let mid = triple(0u) + a * halfAxis((axis + 1u) % 3u) + b * halfAxis((axis + 2u) % 3u);
  return stroke(mid - halfAxis(axis), mid + halfAxis(axis), corner);
}
`;

function triples(device: GPUDevice, data: Uint32Array | Float32Array) {
  const out = device.createBuffer({
    size: 16 * (data.length / 3), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  const src = new Uint32Array(data.buffer, data.byteOffset, data.length);
  const dst = new Uint32Array(out.getMappedRange());
  for (let i = 0, j = 0; i < src.length; i += 3, j += 4) {
    dst[j] = src[i];
    dst[j + 1] = src[i + 1];
    dst[j + 2] = src[i + 2];
  }
  out.unmap();
  return out;
}

const failures: Record<number, string> = {
  1: 'No usable target correspondences.',
  2: 'Too few usable correspondences.',
  3: 'The source constraints are coincident or collinear.',
  4: 'The target constraints are coincident or collinear.',
  5: 'The point-pair covariance is rank deficient.',
  6: 'The best fit is reflected.',
  7: 'The reflection is below the requested rank tolerance.',
  8: 'The symmetric eigensolve did not converge.',
  9: 'The fitted scale is not positive.',
  10: 'The fitted scale is outside the permitted range.',
  11: 'The target does not provide usable normals.',
  12: 'The point-to-plane normal equations are rank deficient.',
  13: 'The point-to-plane update exceeds the configured trust region.',
  14: 'The solved transform is not representable.',
};

export class AlignmentView extends FieldView {
  private readonly base: GPUBuffer;
  private readonly indices: GPUBuffer;
  private readonly status: GPUBuffer;
  private readonly triangles: number;
  private current?: Held;
  private input?: GPUBuffer;

  constructor(private gpu: GPUDevice, canvas: OffscreenCanvas, source: { positions: Float32Array; indices: Uint32Array }) {
    super(gpu, canvas);
    this.triangles = source.indices.length / 3;
    this.base = triples(gpu, source.positions);
    this.indices = triples(gpu, source.indices);
    this.status = gpu.createBuffer({ size: 12, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  // Fences report device completion. The solver can still have rejected a
  // fit. Check status only, with no readback of the pose, box or scale.
  private async check(req: Request, output: GPUBuffer) {
    const { status, gpu } = this;
    const bounds = req.call === 'orientedBounds';
    if (!output || output.size < (bounds ? 320 : 336) || !(output.usage & GPUBufferUsage.STORAGE)
      || !(output.usage & GPUBufferUsage.COPY_SRC)) throw new Error('Missing resident alignment result');
    const encoder = gpu.createCommandEncoder();
    if (bounds) {
      encoder.copyBufferToBuffer(output, 120, status, 0, 8); // dimension and frame
      encoder.copyBufferToBuffer(output, 316, status, 8, 4); // solver status
    } else {
      encoder.copyBufferToBuffer(output, 132, status, 0, 12); // error, detail, iteration count
    }
    gpu.queue.submit([encoder.finish()]);
    await status.mapAsync(GPUMapMode.READ);
    try {
      const [code, detail, count] = new Uint32Array(status.getMappedRange());
      if (req.call === 'orientedBounds') {
        // Hull-frame search includes the world and principal frames as candidates.
        if (code !== 4 || detail > 2 || (req.method === 0 && detail !== 0) || count !== 0) {
          throw new Error('Invalid resident box');
        }
        return 0;
      }
      if (code) throw new Error('GPU preview unavailable: ' + (failures[code] ?? 'Registration failed.'));
      if (count > req.cap) throw new Error('Invalid resident iteration count');
      return count;
    } finally {
      status.unmap();
    }
  }

  async run(req: Request, solve: () => Promise<Held | undefined>) {
    const start = performance.now();
    const result = await solve();
    if (!result) throw new Error('GPU preview unavailable: These points do not span a solid.');
    let input: GPUBuffer | undefined;
    try {
      const output = result.buffer;
      const value = await this.check(req, output);
      const ms = performance.now() - start;
      // Presentation uploads only the current input. The vertex shaders
      // consume the actual solution without a CPU geometry conversion.
      if (req.call === 'orientedBounds') {
        input = triples(this.gpu, req.positions);
        await this.paint(cage, [input, this.indices, output], this.triangles, { instances: 12 });
      } else {
        input = triples(this.gpu, req.scan);
        await this.paint(registered, [this.base, this.indices, output, input], this.triangles, {
          params: [req.ratio, Number(req.call === 'similarityIcp')], instances: req.scan.length / 3,
        });
      }
      this.current?.free();
      this.input?.destroy();
      this.current = result;
      this.input = input;
      return { ms, value };
    } catch (error) {
      input?.destroy();
      result.free();
      throw error;
    }
  }

  override close() {
    this.current?.free();
    this.current = undefined;
    this.input?.destroy();
    this.base.destroy();
    this.indices.destroy();
    this.status.destroy();
    super.close();
  }
}
