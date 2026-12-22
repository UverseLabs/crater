/// <reference types="@webgpu/types" />
import binary64 from '../../../crates/crater/src/shaders/gpu_softf64.wgsl?raw';
import { GPU_NO_DEFORMATION } from './protocol';
import type { ResidentView } from './simplify-gpu';

interface Displacements {
  displacementBuffer: GPUBuffer;
  solvedFreeVertices: Uint32Array;
  completedIterations: number;
  converged: boolean;
  free(): void;
}

// Same rounding as GpuResidentDeformation::download and the small
// harmonic solver. The input is the original mesh and handle constraints.
// Only the solve on the device knows the remaining displacements.
const assemble = binary64 + /* wgsl */ `
@group(0) @binding(0) var<storage, read> vertices: array<vec4u>;
@group(0) @binding(1) var<storage, read> shifts: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
@group(0) @binding(3) var<storage, read_write> invalid: atomic<u32>;

@compute @workgroup_size(64) fn finishDeformation(@builtin(global_invocation_id) gid: vec3u) {
  let vertex = gid.x;
  if (vertex >= arrayLength(&vertices)) { return; }
  let v = vertices[vertex];
  // Encoded row 0 is a fixed point. Large solves use two vec4f lanes
  // per solved vertex, small solves store three binary64 word pairs.
  let row = (v.w & 0x7fffffffu) - 1u;
  for (var axis = 0u; axis < 3u; axis++) {
    var value = v[axis];
    if (v.w != 0u) {
      var delta: vec2u;
      if ((v.w & 0x80000000u) != 0u) {
        let p = 8u * row + axis;
        delta = f64_add(f64_from_f32_bits(shifts[p]), f64_from_f32_bits(shifts[p + 4u]));
      } else {
        let p = 6u * row + 2u * axis;
        delta = vec2u(shifts[p], shifts[p + 1u]);
      }
      value = f32_bits_from_f64(f64_add(f64_from_f32_bits(value), delta));
    }
    if ((value & 0x7f800000u) == 0x7f800000u) { atomicStore(&invalid, 1u); }
    result[3u * vertex + axis] = value;
  }
}
`;

const pipelines = new WeakMap<GPUDevice, Promise<GPUComputePipeline>>();
function getPipeline(device: GPUDevice) {
  let pending = pipelines.get(device);
  if (!pending) {
    const module = device.createShaderModule({ code: assemble });
    pending = device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'finishDeformation' } });
    pipelines.set(device, pending);
  }
  return pending;
}

function upload(device: GPUDevice, data: Uint32Array) {
  const buffer = device.createBuffer({
    size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true,
  });
  new Uint32Array(buffer.getMappedRange()).set(data);
  buffer.unmap();
  return buffer;
}

export async function showDeformation(
  device: GPUDevice, view: ResidentView, large: boolean, positions: Float32Array, indices: Uint32Array,
  handles: Uint32Array, targets: Float32Array, held: Displacements | undefined, start: number,
) {
  if (!held) throw new Error(GPU_NO_DEFORMATION);
  let input: GPUBuffer | undefined;
  let check: GPUBuffer | undefined;
  let staging: GPUBuffer | undefined;
  let xyz: GPUBuffer | undefined;
  let faces: GPUBuffer | undefined;
  try {
    const { solvedFreeVertices: rows, completedIterations: iterations, converged, displacementBuffer } = held;
    if (!rows.length || !iterations) throw new Error(GPU_NO_DEFORMATION);
    const vertexCount = positions.length / 3;
    if (rows.length * (large ? 32 : 24) > displacementBuffer.size) throw new Error('Incomplete displacement field');
    const words = new Uint32Array(4 * vertexCount);
    const values = new Float32Array(words.buffer);
    for (let i = 0; i < vertexCount; i++) {
      values[4 * i] = positions[3 * i];
      values[4 * i + 1] = positions[3 * i + 1];
      values[4 * i + 2] = positions[3 * i + 2];
    }
    handles.forEach((v, i) => values.set(targets.subarray(3 * i, 3 * i + 3), 4 * v));
    rows.forEach((v, i) => { words[4 * v + 3] = (i + 1) | (large ? 0x80000000 : 0); });

    const pipeline = await getPipeline(device);
    input = upload(device, words);
    faces = upload(device, indices);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    xyz = device.createBuffer({ size: positions.byteLength, usage });
    check = device.createBuffer({ size: 4, usage });
    staging = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [input, displacementBuffer, xyz, check].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(vertexCount / 64));
    pass.end();
    encoder.copyBufferToBuffer(check, 0, staging, 0, 4);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    if (new Uint32Array(staging.getMappedRange())[0]) throw new Error('Non-finite deformation output');
    const ms = performance.now() - start;
    const positionBuffer = xyz, indexBuffer = faces;
    xyz = faces = undefined;
    await view.show({
      gpuDevice: device, positionBuffer, indexBuffer, vertexCount, triangleCount: indices.length / 3, wireOpacity: 0,
      free: () => { positionBuffer.destroy(); indexBuffer.destroy(); },
    }, ms);
    return { ms, value: { iterations, converged } };
  } finally {
    input?.destroy();
    check?.destroy();
    staging?.destroy();
    xyz?.destroy();
    faces?.destroy();
    held.free();
  }
}
