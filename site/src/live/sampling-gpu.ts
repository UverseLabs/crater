/// <reference types="@webgpu/types" />
import type { SurfacePoints } from './surface-points';

type Input = { positions: Float32Array; indices: Uint32Array };

// The depth pass uses the same source mesh as the CPU preview.
function upload(device: GPUDevice, data: Float32Array | Uint32Array) {
  const buffer = device.createBuffer({
    size: data.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  try {
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    buffer.unmap();
    return buffer;
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}

function prepare(gpu: any, input: Input) {
  const sampler = gpu.prepareSurfaceSampler(input.positions, input.indices);
  let basePositions: GPUBuffer | undefined;
  try {
    basePositions = upload(gpu.gpuDevice, input.positions);
    const baseIndices = upload(gpu.gpuDevice, input.indices);
    return { sampler, basePositions, baseIndices, refs: 0 };
  } catch (error) {
    sampler.free();
    basePositions?.destroy();
    throw error;
  }
}

// Each view owns its sampler: another plate cannot overwrite its borrowed
// points. The worker serializes drawing with the next solve in this view.
const sources = new WeakMap<SurfacePoints, ReturnType<typeof prepare>>();

export async function showSamples(gpu: any, view: SurfacePoints, input: Input, count: number, seed: number, ratio: number) {
  const state = sources.get(view) ?? prepare(gpu, input);
  sources.set(view, state);
  state.refs++;
  let live = true;
  const free = () => {
    if (!live) return;
    live = false;
    if (--state.refs) return;
    state.sampler.free();
    state.basePositions.destroy();
    state.baseIndices.destroy();
    sources.delete(view);
  };
  try {
    const start = performance.now();
    const points: GPUBuffer = await state.sampler.sampleResident(count, seed);
    const ms = performance.now() - start;
    if (points.size < 12 * count) throw new Error('Incomplete GPU samples.');
    const { basePositions, baseIndices } = state;
    await view.showSamples({ points, count, basePositions, baseIndices, baseIndexCount: input.indices.length, free }, ratio);
    return { ms, value: count };
  } catch (error) {
    free();
    throw error;
  }
}
