/// <reference types="@webgpu/types" />

import { download, type PackedMesh, type ResidentView } from './simplify-gpu';
import type { DomainInput } from './protocol';

// A chamber fits in one workgroup. Preserve materialize_domain_shell's
// (source face, reversed before forward, corner) first-use order. Signed
// zeroes in xyz are passed as bits, never converted via shader arithmetic.
const code = /* wgsl */ `
@group(0) @binding(0) var<storage,read> plan: array<u32>;
@group(0) @binding(1) var<storage,read> xyz: array<u32>;
@group(0) @binding(2) var<storage,read> triangles: array<u32>;
@group(0) @binding(3) var<storage,read_write> packedXYZ: array<u32>;
@group(0) @binding(4) var<storage,read_write> shell: array<u32>;
// Each lane owns one oriented face and scans only its own prefix. The
// private one-based remap follows the CPU's corner order. The first face
// using a vertex writes its xyz, so all output writes are disjoint.
@compute @workgroup_size(64)
fn compact(@builtin(local_invocation_index) lane: u32) {
    if lane + 4u >= arrayLength(&plan) || plan[lane + 4u] != plan[0] { return; }
    var remap: array<u32,64>;
    var vertexCount = 0u;
    var faceCount = 0u;
    for (var face = 0u; face <= lane; face++) {
        if plan[face + 4u] != plan[0] { continue; }
        let reversed = (face & 1u) == 0u;
        for (var i = 0u; i < 3u; i++) {
            let corner = select(i, 2u - i, reversed);
            let index = triangles[(face >> 1u) * 3u + corner];
            let key = 2u * index + u32(reversed);
            if remap[key] == 0u {
                if face == lane {
                    for (var k = 0u; k < 3u; k++) {
                        packedXYZ[3u * vertexCount + k] = xyz[3u * index + k];
                    }
                }
                vertexCount++;
                remap[key] = vertexCount;
            }
            if face == lane {
                shell[3u * faceCount + i] = remap[key] - 1u;
            }
        }
        faceCount++;
    }
}`;

const pipelines = new WeakMap<GPUDevice, Promise<GPUComputePipeline>>();

type Plan = (xyz: Float32Array, faces: Uint32Array, face: number, side: string) => Uint32Array;

export async function gpuDomainShell(device: GPUDevice, plan: Plan, data: DomainInput, view?: ResidentView) {
  let pipeline = pipelines.get(device);
  if (!pipeline) {
    pipeline = device.createComputePipelineAsync({
      layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'compact' },
    });
    pipelines.set(device, pipeline);
  }
  const compact = await pipeline;
  const { positions, indices, side } = data;
  const start = performance.now();
  const labels = plan(positions, indices, 0, side);
  const [domain, count, triangleCount, vertexCount] = labels;
  if (!vertexCount || !triangleCount || labels.length !== 4 + indices.length / 3 * 2 || labels.length > 68 || positions.length > 96) {
    throw new Error('GPU preview unavailable: This shell exceeds the chamber preview limits.');
  }
  const inputs: GPUBuffer[] = [];
  const outputs: GPUBuffer[] = [];
  const free = () => outputs.forEach(buffer => buffer.destroy());
  const upload = (data: Uint32Array) => {
    const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
    inputs.push(buffer);
    new Uint32Array(buffer.getMappedRange()).set(data);
    buffer.unmap();
  };
  const allocate = (size: number) => {
    const buffer = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    outputs.push(buffer);
    return buffer;
  };
  let mesh: PackedMesh;
  try {
    upload(labels);
    upload(new Uint32Array(positions.buffer, positions.byteOffset, positions.length));
    upload(indices);
    const positionBuffer = allocate(12 * vertexCount);
    const indexBuffer = allocate(12 * triangleCount);
    const group = device.createBindGroup({
      layout: compact.getBindGroupLayout(0),
      entries: [...inputs, ...outputs].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const command = device.createCommandEncoder();
    const pass = command.beginComputePass();
    pass.setPipeline(compact);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    device.queue.submit([command.finish()]);
    await device.queue.onSubmittedWorkDone();
    mesh = { gpuDevice: device, positionBuffer, indexBuffer, vertexCount, triangleCount, free, wireOpacity: 0 };
  } catch (error) {
    free();
    throw error;
  } finally {
    inputs.forEach(buffer => buffer.destroy());
  }
  // Both helpers take ownership of the finished mesh.
  if (view) {
    const { value: triangles, ms } = await view.show(mesh, performance.now() - start);
    return { ms, value: { domain, count, triangles } };
  }
  const reply = await download(mesh, start);
  return { ...reply, value: { ...reply.value, domain, count } };
}
