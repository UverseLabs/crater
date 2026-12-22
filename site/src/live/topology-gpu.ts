// Worker-only. Keep the immutable crease source separate from the asset
// whose positions change during measurement. Use one plan per active model.
import { download, type PackedMesh, type ResidentView } from './simplify-gpu';
import type { ResidentSource, TopologyRequest } from './protocol';

export type Source = { positions: Float32Array; indices: Uint32Array };
type Direct = Extract<ResidentSource, { op: 'instances-resident' }>;
type Result = { ms: number; value: unknown };
type Plan = { free(): void };
type Instances = Plan & { run(transforms: Float32Array): Promise<PackedMesh> };
export type TopologyBuffers = Plan & {
  count: number;
  extra: number;
  buffer(index: number): GPUBuffer;
};
type Creases = Plan & {
  extract(degrees: number): Promise<Uint32Array>;
  extractResident(degrees: number): Promise<TopologyBuffers>;
};
type Diagnosis = {
  boundaryLoops: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  duplicates: Uint32Array;
  contacts: Uint32Array;
};
type RepairResult = Source & { holesFilled: number; stitches: number; duplicatesRemoved: number };
interface Repair {
  diagnose(positions: Float32Array, indices: Uint32Array): Promise<Diagnosis>;
  repair(positions: Float32Array, indices: Uint32Array): Promise<RepairResult>;
}
export interface Device {
  siteAdjacencyResident(vertexCount: number, indices: Uint32Array): Promise<TopologyBuffers>;
  siteOrientationResident(positions: Float32Array, indices: Uint32Array): Promise<TopologyBuffers>;
  siteCleanupResident(positions: Float32Array): Promise<TopologyBuffers>;
  gpuDevice: GPUDevice;
  prepareSiteCreases(positions: Float32Array, indices: Uint32Array): Creases;
  prepareSiteInstances(positions: Float32Array, indices: Uint32Array): Promise<Instances>;
  prepareSiteRepair(): Repair;
  siteBoundaryEdges(vertexCount: number, indices: Uint32Array): Promise<Uint32Array>;
  siteOrientation(positions: Float32Array, indices: Uint32Array): Promise<Uint32Array>;
  siteCleanup(positions: Float32Array): Promise<Source>;
}

let creases: { source: Source; plan: Creases } | undefined;
let instances: { source: Source; plan: Instances } | undefined;
let repair: Repair | undefined;

export function creasePlan(gpu: Device, source: Source): Creases {
  if (creases?.source !== source) {
    const plan = gpu.prepareSiteCreases(source.positions, source.indices);
    creases?.plan.free();
    creases = { source, plan };
  }
  return creases.plan;
}

function count(n: number) {
  if (!Number.isSafeInteger(n) || n < 0) throw new Error('Invalid GPU topology count');
}

function ids(values: Uint32Array, width: number, bound: number) {
  if (!(values instanceof Uint32Array) || values.length % width || values.some(v => v >= bound)) {
    throw new Error('Invalid GPU topology indices');
  }
}

function checkMesh(mesh: Source) {
  const { positions, indices } = mesh;
  if (!(positions instanceof Float32Array) || !positions.length || positions.length % 3 || !positions.every(Number.isFinite)) {
    throw new Error('Invalid GPU topology positions');
  }
  ids(indices, 3, positions.length / 3);
}

async function concatenate(gpu: Device, source: Source, transforms: Float32Array, view?: ResidentView): Promise<Result> {
  if (instances?.source !== source) {
    const plan = await gpu.prepareSiteInstances(source.positions, source.indices);
    instances?.plan.free();
    instances = { source, plan };
  }
  const start = performance.now();
  const out = await instances.plan.run(transforms);
  const ms = performance.now() - start;
  let mesh: PackedMesh;
  try {
    const { vertexCount, triangleCount, positionBuffer, indexBuffer } = out;
    const copies = transforms.length / 16;
    if (vertexCount * 3 !== copies * source.positions.length || triangleCount * 3 !== copies * source.indices.length ||
        positionBuffer.size < vertexCount * 16 || indexBuffer.size < triangleCount * 12) {
      throw new Error('Incomplete GPU concatenation');
    }
    mesh = {
      gpuDevice: gpu.gpuDevice, vertexCount, triangleCount, positionBuffer, indexBuffer,
      positionStride: 4, free: () => out.free(),
    };
  } catch (err) {
    out.free();
    throw err;
  }
  if (view) return view.show(mesh, ms);
  const result = await download(mesh, start);
  checkMesh(result.value);
  return result;
}

export async function gpuTopology(
  gpu: Device,
  req: TopologyRequest | Direct,
  lookup: (name: string) => Source,
  view?: ResidentView,
): Promise<Result> {
  if (req.op === 'instances-resident') {
    if (!view) throw new Error('Missing instance renderer');
    return concatenate(gpu, lookup(req.name), req.transforms, view);
  }
  switch (req.call) {
    case 'instances':
      return concatenate(gpu, lookup(req.name), req.transforms);
    case 'boundaryEdges':
    case 'orient':
    case 'creaseEdges': {
      const src = lookup(req.name);
      const plan = req.call === 'creaseEdges' ? creasePlan(gpu, src) : undefined;
      const start = performance.now();
      const value = req.call === 'boundaryEdges' ? await gpu.siteBoundaryEdges(src.positions.length / 3, req.indices)
        : req.call === 'orient' ? await gpu.siteOrientation(src.positions, req.indices)
        : await plan!.extract(req.angle);
      const ms = performance.now() - start;
      if (req.call === 'orient') ids(value, 1, req.indices.length / 3);
      else ids(value, 2, src.positions.length / 3);
      return { value, ms };
    }
    case 'cleanupSoup': {
      const start = performance.now();
      const value = await gpu.siteCleanup(req.positions);
      const ms = performance.now() - start;
      checkMesh(value);
      return { value, ms };
    }
    case 'repairDiagnose': {
      repair ??= gpu.prepareSiteRepair();
      const start = performance.now();
      const value = await repair.diagnose(req.positions, req.indices);
      const ms = performance.now() - start;
      ids(value.duplicates, 1, req.indices.length / 3);
      ids(value.contacts, 2, req.indices.length / 3);
      count(value.boundaryLoops);
      count(value.boundaryEdges);
      count(value.nonManifoldEdges);
      return { value, ms };
    }
    case 'repairMesh': {
      repair ??= gpu.prepareSiteRepair();
      const start = performance.now();
      const value = await repair.repair(req.positions, req.indices);
      const ms = performance.now() - start;
      checkMesh(value);
      count(value.holesFilled);
      count(value.stitches);
      count(value.duplicatesRemoved);
      return { value, ms };
    }
  }
}
