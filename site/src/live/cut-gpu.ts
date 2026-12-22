/// <reference types="@webgpu/types" />
import { FieldView } from './field-view';
import { sliceShader, splitShader } from './cut-shader';
import { GPU_CUT_DECLINED, type Vec3 } from './protocol';

interface Source { positions: Float32Array; indices: Uint32Array }
interface Cut { buffer: GPUBuffer; device: GPUDevice; free(): void }
interface Contour extends Cut { pointCount: number; polylineCount: number }
interface Slicer { trySliceClosedResident(...args: [...Vec3, ...Vec3]): Promise<Contour | null> }
interface Splitter { trySplitResident(...args: [...Vec3, ...Vec3, boolean]): Promise<Cut | null> }

// The depth pass needs only the *original* model, once, as padded triples.
function depthBuffer(device: GPUDevice, data: Float32Array | Uint32Array) {
  const src = new Uint32Array(data.buffer, data.byteOffset, data.length);
  const buffer = device.createBuffer({
    size: 16 * (src.length / 3), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  const out = new Uint32Array(buffer.getMappedRange());
  for (let i = 0, j = 0; i < src.length; i += 3, j += 4) {
    out[j] = src[i];
    out[j + 1] = src[i + 1];
    out[j + 2] = src[i + 2];
  }
  buffer.unmap();
  return buffer;
}

// Only the 12 count and status words are needed for draw sizes and labels.
// All positions, source IDs, triangles, segments and trails stay resident.
async function counts(cut: Cut): Promise<[number, number, number]> {
  const { device, buffer } = cut;
  if (buffer.size < 48) throw new Error('Missing split header');
  const read = device.createBuffer({ size: 48, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, read, 0, 48);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const h = new Uint32Array(read.getMappedRange());
    const words = 12 + 4 * (h[0] + h[1] + h[2] + h[3]) + 8 * h[8] + 4 * h[9] + 2 * (h[10] + h[11]);
    if (h[4] || h[8] !== h[9] || h[9] + h[10] !== h[11] || buffer.size !== words * 4) {
      throw new Error('Invalid GPU split records');
    }
    return [h[1], h[3], h[9]];
  } finally {
    read.destroy();
  }
}

export class CutView extends FieldView {
  private xyz?: GPUBuffer;
  private faces?: GPUBuffer;
  private held?: Cut;
  private done = false;

  constructor(device: GPUDevice, canvas: OffscreenCanvas, private source: Source) {
    super(device, canvas);
  }

  private replace(cut: Cut) {
    if (this.done) throw new Error('GPU cut view is closed');
    this.held?.free();
    this.held = cut;
  }

  async slice(slicer: Slicer, point: Vec3, normal: Vec3) {
    const start = performance.now();
    const cut = await slicer.trySliceClosedResident(...point, ...normal);
    if (!cut) throw new Error(GPU_CUT_DECLINED);
    const ms = performance.now() - start;
    try {
      if (this.done) throw new Error('GPU cut view is closed');
      const { buffer, device, pointCount } = cut;
      if (buffer.size !== (8 + 16 * pointCount) * 4) throw new Error('Invalid GPU contour records');
      this.xyz ??= depthBuffer(device, this.source.positions);
      this.faces ??= depthBuffer(device, this.source.indices);
      await this.paint(sliceShader, [this.xyz, this.faces, buffer], this.source.indices.length / 3, { instances: pointCount });
      this.replace(cut);
      return { ms, value: pointCount };
    } catch (error) {
      cut.free();
      throw error;
    }
  }

  async split(splitter: Splitter, point: Vec3, normal: Vec3, gap: number) {
    const start = performance.now();
    const cut = await splitter.trySplitResident(...point, ...normal, false);
    if (!cut) throw new Error(GPU_CUT_DECLINED);
    const ms = performance.now() - start;
    try {
      const value = await counts(cut);
      if (this.done) throw new Error('GPU cut view is closed');
      const [negative, positive, segments] = value;
      const copies = Number(negative > 0) + Number(positive > 0);
      await this.paint(splitShader, [cut.buffer], negative + positive + copies * 2 * segments, {
        params: normal.map(n => n * (gap / 2)),
      });
      this.replace(cut);
      return { ms, value };
    } catch (error) {
      cut.free();
      throw error;
    }
  }

  override close() {
    this.done = true;
    this.held?.free();
    this.xyz?.destroy();
    this.faces?.destroy();
    super.close();
  }
}
