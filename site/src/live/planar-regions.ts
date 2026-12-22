/// <reference types="@webgpu/types" />

// Inputs are the constrained Delaunay dual graph and directed boundary
// seeds from Crater. A blocked edge loops back to its own face. Unreached
// cells stay zero, interior carries bit 1 and refined exterior carries bit 2.
const code = /* wgsl */ `
@group(0) @binding(0) var<storage, read> graph: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> labels: array<atomic<u32>>;
var<workgroup> changed: atomic<u32>;
var<workgroup> more: u32;

// One strided workgroup lets every wave see all writes from the last.
// Labels grow monotonically. No component has diameter above face count.
@compute @workgroup_size(64)
fn classify(@builtin(local_invocation_index) lane: u32) {
  let n = arrayLength(&graph);
  for (var i = lane; i < n; i += 64u) {
    atomicStore(&labels[i], graph[i].x);
  }
  storageBarrier();
  for (var wave = 0u; wave < 65536u; wave++) {
    if lane == 0u { atomicStore(&changed, 0u); }
    workgroupBarrier();
    for (var i = lane; i < n; i += 64u) {
      let row = graph[i];
      let bits = atomicLoad(&labels[row.y]) | atomicLoad(&labels[row.z]) | atomicLoad(&labels[row.w]);
      let old = atomicOr(&labels[i], bits);
      if (bits & ~old) != 0u { atomicStore(&changed, 1u); }
    }
    storageBarrier();
    workgroupBarrier();
    if lane == 0u { more = atomicLoad(&changed); }
    if workgroupUniformLoad(&more) == 0u { break; }
  }
}
`;

const pipelines = new WeakMap<GPUDevice, Promise<GPUComputePipeline>>();
function pipelineFor(device: GPUDevice) {
  let pipeline = pipelines.get(device);
  if (!pipeline) {
    const module = device.createShaderModule({ code, label: 'Crater CDT region classification' });
    pipeline = device.createComputePipelineAsync({
      layout: 'auto', compute: { module, entryPoint: 'classify' },
    });
    pipelines.set(device, pipeline);
  }
  return pipeline;
}

async function classify(device: GPUDevice, graph: Uint32Array) {
  const pipeline = await pipelineFor(device);
  const buffers: GPUBuffer[] = [];
  function buffer(size: number, usage: number, mappedAtCreation = false) {
    const b = device.createBuffer({ size, usage, mappedAtCreation });
    buffers.push(b);
    return b;
  }
  try {
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    let staging: GPUBuffer;
    try {
      const size = graph.byteLength / 4;
      const input = buffer(graph.byteLength, GPUBufferUsage.STORAGE, true);
      new Uint32Array(input.getMappedRange()).set(graph);
      input.unmap();
      const output = buffer(size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      staging = buffer(size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
      const bindings = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [input, output].map((b, binding) => ({ binding, resource: { buffer: b } })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, staging, 0, size);
      device.queue.submit([encoder.finish()]);
    } finally {
      const [memory, validation] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
      if (memory || validation) throw new Error((memory ?? validation)!.message);
    }
    await staging.mapAsync(GPUMapMode.READ);
    const labels = new Uint32Array(staging.getMappedRange()).slice();
    let mask = 0;
    for (let i = 0; i < graph.length; i += 4) mask |= graph[i];
    if (labels.some(label => (label & ~mask) !== 0)) throw new Error('Invalid region labels');
    return labels;
  } finally {
    for (const b of buffers) b.destroy();
  }
}

interface ContourRequest {
  xy: Float64Array;
  sizes: Uint32Array;
  refine: boolean;
  angle: number;
  area: number;
}

interface PlanarWasm {
  siteTriangulateRegions(
    xy: Float64Array, sizes: Uint32Array, refine: boolean, angle: number, area: number,
    classify: (graph: Uint32Array) => Promise<Uint32Array>,
  ): Promise<{ vertices: Float64Array; triangles: Uint32Array; added: number; minAngle: number }>;
}

export function planar(device: GPUDevice, wasm: PlanarWasm, req: ContourRequest) {
  return wasm.siteTriangulateRegions(req.xy, req.sizes, req.refine, req.angle, req.area, graph => classify(device, graph));
}
