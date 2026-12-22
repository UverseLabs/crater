/// <reference types="@webgpu/types" />
import type { PrimitiveCall } from './protocol';
import { download, type PackedMesh, type ResidentView } from './simplify-gpu';
import code from './primitive.wgsl?raw';

type Factors = (call: string, dims: Float32Array, input: Float32Array, caps: boolean) => Uint32Array;
const pipelines = new WeakMap<GPUDevice, Promise<GPUComputePipeline>>();

function pipelineFor(device: GPUDevice) {
  let pipeline = pipelines.get(device);
  if (!pipeline) {
    const module = device.createShaderModule({ code, label: 'Construction' });
    pipeline = device.createComputePipelineAsync({
      layout: 'auto', compute: { module, entryPoint: 'construct' },
    });
    pipelines.set(device, pipeline);
  }
  return pipeline;
}

// Both modes use the same dispatch. WebGPU expands columns and profile rows
// into positions and complete triangle lists, including poles and caps.
async function construct(device: GPUDevice, pipeline: GPUComputePipeline, words: Uint32Array): Promise<PackedMesh> {
  const vertexCount = words[4];
  const triangleCount = words[5];
  const owned: GPUBuffer[] = [];
  const free = () => { for (const b of owned) b.destroy(); };
  const output = (size: number) => {
    const b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    owned.push(b);
    return b;
  };
  let input: GPUBuffer | undefined;
  try {
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    try {
      input = device.createBuffer({ size: words.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
      new Uint32Array(input.getMappedRange()).set(words);
      input.unmap();
      const positionBuffer = output(vertexCount * 12);
      const indexBuffer = output(triangleCount * 12);
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [input, positionBuffer, indexBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(Math.max(vertexCount, triangleCount) / 64));
      pass.end();
      device.queue.submit([encoder.finish()]);
      return { gpuDevice: device, positionBuffer, indexBuffer, vertexCount, triangleCount, free };
    } finally {
      const [memory, validation] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
      if (memory || validation) throw new Error((memory ?? validation)!.message);
    }
  } catch (error) {
    free();
    throw error;
  } finally {
    input?.destroy();
  }
}

export async function gpuPrimitive(
  device: GPUDevice, factors: Factors, { call, args }: PrimitiveCall, view?: ResidentView,
) {
  const pipeline = await pipelineFor(device);
  const start = performance.now();
  const dims = new Float32Array(args.filter((v): v is number => typeof v === 'number'));
  const input = args.find((v): v is Float32Array => v instanceof Float32Array) ?? new Float32Array();
  const words = factors(call, dims, input, args.at(-1) === true);
  const mesh = await construct(device, pipeline, words);
  if (!view) return download(mesh, start);
  try {
    await device.queue.onSubmittedWorkDone();
  } catch (error) {
    mesh.free();
    throw error;
  }
  const result = await view.show(mesh, performance.now() - start);
  return {
    ms: result.ms,
    value: { vertices: words[4], triangles: result.value, boundary: words[6] },
  };
}
