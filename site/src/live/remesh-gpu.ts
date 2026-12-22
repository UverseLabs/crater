/// <reference types="@webgpu/types" />

import { download, type PackedMesh, type ResidentView } from './simplify-gpu';

// GPU counterpart of remesh.rs's final simultaneous relaxation loop. Each
// vertex can only revert once. For each face, the host has evaluated the
// exact f64 winding test for all 8 triples of old and proposed positions.
// Observe the entire current set before reverting any of its vertices.
const code = /* wgsl */ `
@group(0) @binding(0) var<storage, read> plan: array<u32>;
// Completion word, n active proposals, n sticky rejection flags.
@group(0) @binding(1) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> xyz: array<u32>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;

@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if i < plan[0] {
    atomicStore(&state[1u + i], plan[2u + 8u * i + 3u]);
  }
  if i < plan[1] {
    let face = 2u + 8u * plan[0] + 4u * i;
    for (var k = 0u; k < 3u; k++) {
      indices[3u * i + k] = plan[face + k];
    }
  }
}

@compute @workgroup_size(64)
fn checkFaces(@builtin(global_invocation_id) g: vec3u) {
  if g.x >= plan[1] { return; }
  let face = 2u + 8u * plan[0] + 4u * g.x;
  let invalid = plan[face + 3u];
  if invalid == 0u { return; }
  var mask = 0u;
  for (var k = 0u; k < 3u; k++) {
    mask |= atomicLoad(&state[1u + plan[face + k]]) << k;
  }
  if (invalid & (1u << mask)) != 0u {
    for (var k = 0u; k < 3u; k++) {
      atomicStore(&state[1u + plan[0] + plan[face + k]], 1u);
    }
  }
}

@compute @workgroup_size(64)
fn relax(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if i >= plan[0] { return; }
  if i == 0u { atomicOr(&state[0], 2u); }
  let vertex = 1u + i;
  var choice = atomicLoad(&state[vertex]);
  if choice != 0u && atomicLoad(&state[vertex + plan[0]]) != 0u {
    atomicStore(&state[vertex], 0u);
    atomicOr(&state[0], 1u);
    choice = 0u;
  }
  let at = 2u + 8u * i + 4u * choice;
  for (var k = 0u; k < 3u; k++) {
    xyz[3u * i + k] = plan[at + k];
  }
}`;

async function prepare(device: GPUDevice) {
  const module = device.createShaderModule({ code });
  const layout = device.createBindGroupLayout({
    entries: Array.from({ length: 4 }, (_, binding): GPUBindGroupLayoutEntry => ({
      binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: binding ? 'storage' : 'read-only-storage' },
    })),
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const [seed, check, relax] = await Promise.all(['seed', 'checkFaces', 'relax'].map(entryPoint =>
    device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } })));
  return { layout, seed, check, relax };
}

const cache = new WeakMap<GPUDevice, ReturnType<typeof prepare>>();

interface Remesher {
  remeshPlan(target: number, iterations: number): Uint32Array;
}

export async function gpuRemesh(device: GPUDevice, source: Remesher, target: number, iterations: number, view?: ResidentView) {
  let prepared = cache.get(device);
  if (!prepared) cache.set(device, prepared = prepare(device));
  const { layout, seed, check, relax } = await prepared;
  const start = performance.now();
  const plan = source.remeshPlan(target, iterations);
  const [vertexCount, triangleCount] = plan;
  if (!vertexCount || !triangleCount || plan.length !== 2 + vertexCount * 8 + triangleCount * 4) {
    throw new Error('GPU preview unavailable: This input has no final remeshing step.');
  }
  const groups = Math.ceil(Math.max(vertexCount, triangleCount) / 64);
  if (groups > device.limits.maxComputeWorkgroupsPerDimension || plan.byteLength > device.limits.maxStorageBufferBindingSize) {
    throw new Error('GPU preview unavailable: This remesh exceeds the device limits.');
  }
  const inputs: GPUBuffer[] = [];
  const outputs: GPUBuffer[] = [];
  const free = () => outputs.forEach(buffer => buffer.destroy());
  const make = (size: number, usage: number, output = false, mappedAtCreation = false) => {
    const buffer = device.createBuffer({ size, usage, mappedAtCreation });
    (output ? outputs : inputs).push(buffer);
    return buffer;
  };
  let mesh: PackedMesh;
  try {
    const sourceBuffer = make(plan.byteLength, GPUBufferUsage.STORAGE, false, true);
    new Uint32Array(sourceBuffer.getMappedRange()).set(plan);
    sourceBuffer.unmap();
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    const state = make(4 * (1 + 2 * vertexCount), storage | GPUBufferUsage.COPY_DST);
    const flag = make(4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const positionBuffer = make(12 * vertexCount, storage, true);
    const indexBuffer = make(12 * triangleCount, storage, true);
    const group = device.createBindGroup({
      layout, entries: [sourceBuffer, state, positionBuffer, indexBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    for (let round = 0; ; round++) {
      if (round > vertexCount) throw new Error('Remeshing failed to converge');
      const cmd = device.createCommandEncoder();
      cmd.clearBuffer(state, 0, 4);
      const pass = cmd.beginComputePass();
      pass.setBindGroup(0, group);
      if (round === 0) {
        pass.setPipeline(seed);
        pass.dispatchWorkgroups(groups);
      }
      pass.setPipeline(check);
      pass.dispatchWorkgroups(Math.ceil(triangleCount / 64));
      pass.setPipeline(relax);
      pass.dispatchWorkgroups(Math.ceil(vertexCount / 64));
      pass.end();
      cmd.copyBufferToBuffer(state, 0, flag, 0, 4);
      device.queue.submit([cmd.finish()]);
      // Read the convergence flag only. The mesh remains on the device.
      await flag.mapAsync(GPUMapMode.READ);
      const status = new Uint32Array(flag.getMappedRange())[0];
      flag.unmap();
      if (status === 2) break;
      if (status !== 3) throw new Error('Incomplete remeshing pass');
    }
    mesh = { gpuDevice: device, positionBuffer, indexBuffer, vertexCount, triangleCount, free, wireOnly: true, wireOpacity: 0.45 };
  } catch (error) {
    free();
    throw error;
  } finally {
    inputs.forEach(buffer => buffer.destroy());
  }
  return view ? view.show(mesh, performance.now() - start) : download(mesh, start);
}
