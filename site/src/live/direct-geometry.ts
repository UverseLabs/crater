/// <reference types="@webgpu/types" />

import type { PackedMesh, ResidentView } from './simplify-gpu';

// A prepared mesh's topology stays fixed throughout smoothing. Only its
// original index list is uploaded, once. All solved positions remain on GPU.
interface SmoothingSource {
  indices: Uint32Array;
  positions: Float32Array;
  smoothingIndices?: GPUBuffer;
}

export async function showSmoothing(
  device: GPUDevice, source: SmoothingSource, plan: { runResident(passes: number): Promise<GPUBuffer> },
  passes: number, view: ResidentView, start: number,
) {
  if (!source.smoothingIndices) {
    const index = device.createBuffer({ size: source.indices.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(index, 0, source.indices as Uint32Array<ArrayBuffer>);
    source.smoothingIndices = index;
  }
  const from = await plan.runResident(passes);
  const vertexCount = source.positions.length / 3;
  const bytes = vertexCount * 16;
  if (!from || from.size < bytes) throw new Error('Incomplete smoothing result');
  // The next run can overwrite the plan's workspace while this frame is
  // still visible. Keep its exact positions in independently owned storage.
  const positionBuffer = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(from, 0, positionBuffer, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  } catch (error) {
    positionBuffer.destroy();
    throw error;
  }
  return view.show({
    gpuDevice: device, positionBuffer, indexBuffer: source.smoothingIndices, positionStride: 4,
    vertexCount, triangleCount: source.indices.length / 3, wireOpacity: 0,
    free: () => positionBuffer.destroy(),
  }, performance.now() - start);
}

// GpuResidentConvexHull packs eight header words, n padded positions, n
// dispositions and 2n padded triangles into a single read-only binding.
function solid(
  device: GPUDevice, buffer: GPUBuffer, inputs: number, vertices: number, triangles: number,
  wireOnly: boolean, free: () => void,
): PackedMesh {
  const faceOffset = 8 + 5 * inputs;
  if (!Number.isInteger(inputs) || !Number.isInteger(vertices) || vertices < 4 || vertices > inputs ||
      triangles !== 2 * vertices - 4 || !device || !buffer || buffer.size < 4 * (faceOffset + 4 * triangles)) {
    throw new Error('Invalid resident hull');
  }
  return {
    gpuDevice: device, positionBuffer: buffer, indexBuffer: buffer,
    positionStride: 4, positionOffset: 8, faceStride: 4, faceOffset,
    vertexCount: vertices, triangleCount: triangles, wireOnly, wireOpacity: wireOnly ? 0.36 : 0.26,
    free,
  };
}

interface HullSource {
  isResident: boolean;
  gpuDevice: GPUDevice;
  gpuBuffer: GPUBuffer;
  inputCount: number;
  free(): void;
}

export async function showHull(
  builder: { hull3d(points: Float32Array): Promise<HullSource> }, points: Float32Array, view: ResidentView,
) {
  const start = performance.now();
  const hull = await builder.hull3d(points);
  // The complete Crater result is already fenced. Only the three header
  // words for presentation are copied, never the position or index arrays.
  const ms = performance.now() - start;
  let mesh: PackedMesh;
  let staging: GPUBuffer | undefined;
  try {
    if (!hull.isResident) throw new Error('GPU preview unavailable: This hull needs the CPU. Try another shape.');
    const { gpuDevice, gpuBuffer, inputCount } = hull;
    if (inputCount !== points.length / 3) throw new Error('Hull input size mismatch');
    staging = gpuDevice.createBuffer({ size: 12, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = gpuDevice.createCommandEncoder();
    encoder.copyBufferToBuffer(gpuBuffer, 0, staging, 0, 12);
    gpuDevice.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const [ready, vertices, triangles] = new Uint32Array(staging.getMappedRange());
    if (ready !== 1) throw new Error('Uncertified GPU hull');
    mesh = solid(gpuDevice, gpuBuffer, inputCount, vertices, triangles, true, () => hull.free());
  } catch (error) {
    hull.free();
    throw error;
  } finally {
    staging?.destroy();
  }
  return view.show(mesh, ms);
}

interface SumResult {
  device: GPUDevice;
  hullBuffer: GPUBuffer;
  vertexCount: number;
  candidatePairCount: number;
  sourcePairCount: number;
  free(): void;
}

interface SumDevice {
  prepareMinkowskiReport(left: Float32Array, right: Float32Array): Promise<{
    tryResident(difference: boolean): Promise<SumResult | undefined>;
    free(): void;
  }>;
}

export async function showSum(gpu: SumDevice, left: Float32Array, right: Float32Array, view: ResidentView) {
  const start = performance.now();
  const plan = await gpu.prepareMinkowskiReport(left, right);
  try {
    const held = await plan.tryResident(false);
    if (!held) throw new Error('GPU preview unavailable: The GPU could not verify this sum.');
    const ms = performance.now() - start;
    let mesh: PackedMesh;
    try {
      const { device, hullBuffer, sourcePairCount, candidatePairCount, vertexCount } = held;
      if (sourcePairCount !== (left.length / 3) * (right.length / 3)) throw new Error('Invalid Minkowski input count');
      // A certified solid with triangular faces has F = 2V - 4.
      mesh = solid(device, hullBuffer, candidatePairCount, vertexCount, 2 * vertexCount - 4, false, () => held.free());
    } catch (error) {
      held.free();
      throw error;
    }
    return view.show(mesh, ms);
  } finally {
    plan.free();
  }
}
