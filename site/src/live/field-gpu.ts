/// <reference types="@webgpu/types" />
import type { ResidentSource } from './protocol';
import { FieldView } from './field-view';
import { needleShader } from './field-shader';

interface FieldAsset {
  updatePositions(positions: Float32Array): void;
  previewField(kind: string): Promise<GPUBuffer[]>;
  free(): void;
}

interface FieldDevice {
  gpuDevice: GPUDevice;
  prepareAsset(positions: Float32Array, indices: Uint32Array): FieldAsset;
}

/** The asset belongs to this single overlay. An angle animation cannot
 * disturb a static normal field elsewhere on the page. */
export class NeedleView extends FieldView {
  private readonly asset: FieldAsset;
  private readonly vertices: number;
  private readonly triangles: number;

  constructor(gpu: FieldDevice, canvas: OffscreenCanvas, source: { positions: Float32Array; indices: Uint32Array }) {
    super(gpu.gpuDevice, canvas);
    this.asset = gpu.prepareAsset(source.positions, source.indices);
    this.vertices = source.positions.length / 3;
    this.triangles = source.indices.length / 3;
  }

  async run(req: Extract<ResidentSource, { op: 'field-resident' }>) {
    const kind = req.kind === 'vertex' ? req.weighting : req.kind;
    const start = performance.now();
    if (req.kind === 'defects') this.asset.updatePositions(req.positions);
    const buffers = await this.asset.previewField(kind);
    const ms = performance.now() - start;
    const count = kind === 'face' ? this.triangles : this.vertices;
    const stride = kind === 'defects' ? 1 : Math.max(1, Math.ceil(count / 850));
    const scale = req.kind === 'defects' ? 1 : req.length;
    if (buffers.length !== 5 || buffers[2].size < count * (kind === 'defects' ? 4 : 16)) {
      throw new Error('Incomplete GPU field');
    }
    await this.paint(needleShader, buffers, this.triangles, {
      params: [scale, stride, kind === 'face' ? 0 : kind === 'defects' ? 2 : 1],
      instances: Math.ceil(count / stride),
    });
    return { ms, value: this.triangles };
  }

  override close() {
    this.asset.free();
    super.close();
  }
}
