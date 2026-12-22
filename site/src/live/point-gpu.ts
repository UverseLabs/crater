/// <reference types="@webgpu/types" />
import { fieldDepth, fieldStroke } from './field-shader';
import { FieldView } from './field-view';
import type { ResidentSource } from './protocol';

interface NormalField {
  readonly buffer: GPUBuffer;
  free(): void;
}

interface PointDevice {
  gpuDevice: GPUDevice;
  pointNormalsResident(samples: Float32Array, neighbours: number): Promise<NormalField>;
}

const pointShader = fieldDepth + fieldStroke + /* wgsl */ `
@group(0) @binding(3) var<storage, read> samples: array<vec4f>;
@group(0) @binding(4) var<storage, read> normals: array<vec4f>;

@vertex fn needle(
  @builtin(vertex_index) corner: u32,
  @builtin(instance_index) i: u32,
) -> @builtin(position) vec4f {
  // Share the depth prepass's first two storage bindings in this pipeline.
  if (arrayLength(&xyz) == 0u || arrayLength(&faces) == 0u) { return vec4f(0., 0., 0., 1.); }
  let p = samples[i].xyz;
  let h = normals[i].xyz * camera.params.x;
  return stroke(p - h, p + h, corner);
}
`;

// Only the original mesh and the input samples need uploading for drawing.
// The normal field stays in Crater's storage buffer.
function triples(device: GPUDevice, values: Float32Array | Uint32Array) {
  const buffer = device.createBuffer({
    size: values.length / 3 * 16, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  const input = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const dest = new Uint32Array(buffer.getMappedRange());
  for (let i = 0, j = 0; i < input.length; i += 3, j += 4) {
    dest[j] = input[i];
    dest[j + 1] = input[i + 1];
    dest[j + 2] = input[i + 2];
  }
  buffer.unmap();
  return buffer;
}

export class PointNormalView extends FieldView {
  private readonly positions: GPUBuffer;
  private readonly indices: GPUBuffer;
  private readonly triangles: number;
  private current?: { samples: GPUBuffer; field: NormalField };

  constructor(private gpu: PointDevice, canvas: OffscreenCanvas, mesh: { positions: Float32Array; indices: Uint32Array }) {
    super(gpu.gpuDevice, canvas);
    this.positions = triples(gpu.gpuDevice, mesh.positions);
    this.indices = triples(gpu.gpuDevice, mesh.indices);
    this.triangles = mesh.indices.length / 3;
  }

  async run(req: Extract<ResidentSource, { op: 'point-normals-resident' }>) {
    const start = performance.now();
    const field = await this.gpu.pointNormalsResident(req.points, req.k);
    const ms = performance.now() - start;
    const count = req.points.length / 3;
    let samples: GPUBuffer | undefined;
    try {
      const normals = field.buffer;
      if (normals.size !== count * 16) throw new Error('Incomplete GPU point normals');
      samples = triples(this.gpu.gpuDevice, req.points);
      await this.paint(pointShader, [this.positions, this.indices, samples, normals], this.triangles, {
        params: [req.length], instances: count,
      });
    } catch (error) {
      samples?.destroy();
      field.free();
      throw error;
    }
    this.current?.samples.destroy();
    this.current?.field.free();
    this.current = { samples, field };
    return { ms, value: count };
  }

  override close() {
    this.current?.samples.destroy();
    this.current?.field.free();
    this.current = undefined;
    this.positions.destroy();
    this.indices.destroy();
    super.close();
  }
}
