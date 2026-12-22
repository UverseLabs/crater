/// <reference types="@webgpu/types" />
import { FieldView } from './field-view';
import { decodePly, showPly } from './ply-shader';
import type { ResidentSource } from './protocol';

interface Source { positions: Float32Array; indices: Uint32Array }
interface Release { free(): void }
interface ResidentFile extends Release { device: GPUDevice; buffer: GPUBuffer; byteLength: number }
interface Exporter { tryExportPositionOnly(mesh: Release): Promise<ResidentFile | undefined> }
interface Bindings {
  MeshResource: new (
    xyz: Float32Array, indices: Uint32Array, normals: Float32Array, tangents: Float32Array,
    uv: Float32Array, colors: Float32Array, materials: Uint32Array,
  ) => Release;
  exportMesh(xyz: Float32Array, indices: Uint32Array, format: string): Uint8Array;
  importMesh(bytes: Uint8Array): Source & {
    format: string; sourcePositions: number; sourceFaces: number; boundaryEdges: number; warnings: number;
  };
}

function upload(device: GPUDevice, data: Uint32Array | Float32Array) {
  const buffer = device.createBuffer({
    size: data.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  buffer.unmap();
  return buffer;
}

// Static reference only. Crater's position-only triangle importer preserves
// input order, including unreferenced vertices. Check that contract and the
// import limits once on the undeformed model. The changing file is never
// downloaded, and the GPU verifies every header byte and index each time.
function certify(wasm: Bindings, source: Source) {
  const { positions, indices } = source;
  const bytes = wasm.exportMesh(positions, indices, 'ply-binary');
  const original = wasm.importMesh(bytes);
  const n = positions.length / 3, f = indices.length / 3;
  const h = bytes.length - positions.byteLength - 13 * f;
  const header = bytes.subarray(0, h);
  if (!n || !f || h < 1 || original.format !== 'ply-binary' || original.sourcePositions !== n ||
      original.sourceFaces !== f || original.positions.length !== positions.length ||
      original.indices.length !== indices.length || !positions.every((x, i) => Object.is(x, original.positions[i])) ||
      !indices.every((v, i) => v === original.indices[i]) || !new TextDecoder().decode(header).endsWith('end_header\n')) {
    throw new Error('GPU preview unavailable: This mesh needs the general PLY importer.');
  }
  const schema = new Uint32Array(4 + h + indices.length);
  schema.set([h, n, f, bytes.length]);
  schema.set(header, 4);
  schema.set(indices, 4 + h);

  // CSR incidence for smooth shading of shared vertices, in face order.
  const incident = new Uint32Array(n + 1 + indices.length);
  incident[0] = n + 1;
  for (const v of indices) incident[v + 1]++;
  for (let i = 1; i <= n; i++) incident[i] += incident[i - 1];
  const cursor = incident.slice(0, n);
  for (let i = 0; i < indices.length; i++) incident[cursor[indices[i]]++] = Math.floor(i / 3);
  return {
    schema, incident, bytes: bytes.length, groups: Math.ceil(Math.max(h, positions.length, indices.length) / 128),
    boundaryEdges: original.boundaryEdges, warnings: original.warnings,
  };
}

async function prepare(device: GPUDevice, wasm: Bindings, source: Source) {
  const { schema, incident, ...info } = certify(wasm, source);
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto', compute: { module: device.createShaderModule({ code: decodePly }), entryPoint: 'decode' },
  });
  return { pipeline, ...info, schema: upload(device, schema), incident: upload(device, incident) };
}

type Plan = Awaited<ReturnType<typeof prepare>>;

// The check reads 16 bytes of status and file counts, never the decoded
// positions, triangles, or the header bytes used to draw the tick ring.
async function decode(plan: Plan, file: ResidentFile, sent: Float32Array, decoded: GPUBuffer) {
  const { device, buffer, byteLength } = file;
  if (byteLength !== plan.bytes || buffer.size !== 4 * Math.ceil(byteLength / 4) + 12) {
    throw new Error('Incomplete GPU PLY file');
  }
  const input = upload(device, sent);
  const check = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const group = device.createBindGroup({
      layout: plan.pipeline.getBindGroupLayout(0),
      entries: [buffer, plan.schema, input, decoded, check].map((b, binding) => ({ binding, resource: { buffer: b } })),
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(plan.pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(plan.groups);
    pass.end();
    encoder.copyBufferToBuffer(check, 0, read, 0, 16);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const [invalid, bytes, sourcePositions, sourceFaces] = new Uint32Array(read.getMappedRange());
    const lossless = (invalid & 12) === 0;
    if (invalid || bytes !== byteLength || !sourcePositions || !sourceFaces) {
      throw new Error('The GPU binary PLY round trip failed verification.');
    }
    return { bytes, lossless, sourcePositions, sourceFaces, format: 'ply-binary', boundaryEdges: plan.boundaryEdges, warnings: plan.warnings };
  } finally {
    input.destroy();
    check.destroy();
    read.destroy();
  }
}

export class PlyView extends FieldView {
  private plan?: Plan;
  private held?: Release;
  private done = false;

  constructor(private gpu: GPUDevice, canvas: OffscreenCanvas, private source: Source) {
    super(gpu, canvas);
  }

  async run(wasm: Bindings, exporter: Exporter, req: Extract<ResidentSource, { op: 'ply-resident' }>) {
    const { indices } = this.source;
    if (req.positions.length !== this.source.positions.length) throw new Error('The PLY mesh changed size');
    const plan = this.plan ??= await prepare(this.gpu, wasm, this.source);
    if (this.done) {
      plan.schema.destroy();
      plan.incident.destroy();
      throw new Error('GPU PLY view is closed');
    }
    const start = performance.now();
    const empty = new Float32Array(0);
    const mesh = new wasm.MeshResource(req.positions, indices, empty, empty, empty, empty, new Uint32Array(0));
    let encoded: ResidentFile | undefined;
    try {
      encoded = await exporter.tryExportPositionOnly(mesh);
    } finally {
      mesh.free();
    }
    const file = encoded;
    if (!file) throw new Error('GPU preview unavailable: This PLY export needs the CPU.');
    const decoded = this.gpu.createBuffer({
      size: 8 + req.positions.byteLength + indices.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const release = () => { decoded.destroy(); file.free(); };
    try {
      const value = await decode(plan, file, req.positions, decoded);
      const ms = performance.now() - start;
      if (this.done) throw new Error('GPU PLY view is closed');
      const ticks = Math.min(192, value.bytes);
      await this.paint(showPly, [file.buffer, decoded, plan.incident], value.sourceFaces + 2 * ticks, {
        params: [req.floor, req.reach],
      });
      if (this.done) throw new Error('GPU PLY view is closed');
      this.held?.free();
      this.held = { free: release };
      return { ms, value };
    } catch (error) {
      release();
      throw error;
    }
  }

  override close() {
    this.done = true;
    this.held?.free();
    this.plan?.schema.destroy();
    this.plan?.incident.destroy();
    super.close();
  }
}
