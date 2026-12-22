// Messages between the page and the Crater worker (src/live/crater.worker.ts).

/** Where a live result is computed and where it ends up. */
export type Lane = 'cpu' | 'emit' | 'resident';

// These refusals apply to the current input. The device remains available.
export const GPU_NO_DEFORMATION = 'No GPU deformation for these handles.';
export const GPU_CUT_DECLINED = 'This cut needs the CPU. Move the plane to try the GPU again.';

export const LANE_NAMES: Record<Lane, string> = {
  cpu: 'CPU',
  emit: 'GPU → CPU',
  resident: 'GPU',
};

/** Previews whose GPU → CPU mode goes through the `gpu` request. */
export type GpuCall = 'closest' | 'signedDistances' | 'knn' | 'angleDefects' | 'components' | 'refitRays'
  | 'segment' | 'geodesic'
  | 'exactDuplicates' | 'voxelCentroids' | 'pointNormals'
  | 'faceNormals' | 'vertexNormals' | 'fidelity' | 'split' | 'neighbours' | 'deform'
  | 'simplifySurface' | 'radiusOutliers' | 'statisticalOutliers' | 'hull' | 'icp' | 'smooth' | 'offset'
  | 'icpPlane' | 'similarityIcp' | 'orientedBounds'
  | 'sample' | 'curvature';

export type BooleanOp = 'union' | 'difference' | 'intersection';

export type Vec3 = [number, number, number];

export type PrimitiveCall = { call: string; args: Array<number | boolean | Float32Array> };
export type SphereArgs = [radius: number, segments: number, rings: number];
export type SubdivisionArgs = { positions: Float32Array; indices: Uint32Array; levels: number; loop: boolean };
export interface DomainInput { positions: Float32Array; indices: Uint32Array; side: string }
export interface ReconstructionInput { positions: Float32Array; normals: Float32Array; grid: number }
export type TopologyRequest =
  | { op: 'topology'; call: 'boundaryEdges'; name: string; indices: Uint32Array }
  | { op: 'topology'; call: 'orient'; name: string; indices: Uint32Array }
  | { op: 'topology'; call: 'creaseEdges'; name: string; angle: number }
  | { op: 'topology'; call: 'instances'; name: string; transforms: Float32Array }
  | { op: 'topology'; call: 'cleanupSoup'; positions: Float32Array }
  | { op: 'topology'; call: 'repairDiagnose' | 'repairMesh'; positions: Float32Array; indices: Uint32Array };

export type ResidentSource =
  | { op: 'measure-resident'; name: string; positions: Float32Array; origin: Vec3 }
  | { op: 'fidelity-resident'; name: string; positions: Float32Array; subdivisions: number; origin: Vec3 }
  | { op: 'ply-resident'; name: string; positions: Float32Array; format: string; floor: number; reach: number }
  | { op: 'topology-resident'; call: 'boundaryEdges'; name: string; indices: Uint32Array }
  | { op: 'topology-resident'; call: 'creaseEdges'; name: string; angle: number }
  | { op: 'topology-resident'; call: 'orient'; name: string; indices: Uint32Array; progress: number }
  | { op: 'topology-resident'; call: 'cleanupSoup'; positions: Float32Array; tones: Float32Array; progress: number }
  | { op: 'topology-frame'; progress: number }
  | { op: 'neighbours-resident'; name: string; radius: number; probes: Uint32Array; ratio: number }
  | { op: 'alignment-resident'; name: string; call: 'icp' | 'icpPlane' | 'similarityIcp'; scan: Float32Array; initial: Float32Array; cap: number; ratio: number }
  | { op: 'alignment-resident'; name: string; call: 'orientedBounds'; positions: Float32Array; method: number }
  | { op: 'remesh-resident'; name: string; target: number; iterations: number }
  | { op: 'collide-resident'; a: string; b: string; pose: Float32Array; ratio: number }
  | { op: 'offset-resident'; name: string; distance: number; progress: number }
  | { op: 'offset-frame'; progress: number }
  | { op: 'cut-resident'; name: string; kind: 'slice'; point: Vec3; normal: Vec3 }
  | { op: 'cut-resident'; name: string; kind: 'split'; point: Vec3; normal: Vec3; cap: boolean; gap: number }
  | { op: 'components-resident'; name: string; indices: Uint32Array; attributes: Float32Array; radius: number; amount: number }
  | { op: 'components-explode'; amount: number }
  | { op: 'distance-resident'; name: string; min: Vec3; max: Vec3; dimensions: Vec3; extent: number; ratio: number }
  | ({ op: 'reconstruction-resident' } & ReconstructionInput)
  | ({ op: 'domain-resident' } & DomainInput)
  | { op: 'primitive-resident'; primitive: PrimitiveCall }
  | { op: 'curvature-resident'; name: string; positions: Float32Array }
  | { op: 'field-resident'; name: string; kind: 'face'; length: number }
  | { op: 'field-resident'; name: string; kind: 'vertex'; weighting: string; length: number }
  | { op: 'field-resident'; name: string; kind: 'defects'; positions: Float32Array }
  | { op: 'point-groups-resident'; call: 'exactDuplicates'; points: Float32Array; ratio: number }
  | { op: 'point-groups-resident'; call: 'voxelCentroids'; points: Float32Array; size: number; ratio: number }
  | { op: 'point-normals-resident'; name: string; points: Float32Array; k: number; length: number }
  | { op: 'projection-resident'; name: string; call: 'closest' | 'signedDistances'; points: Float32Array; band: number; ratio: number }
  | { op: 'rays-resident'; name: string; rays: Float32Array; moved?: Float32Array; lift: number; ratio: number; trail: number; reset: boolean }
  | { op: 'cloud-resident'; name: string; call: 'knn' | 'radiusOutliers' | 'statisticalOutliers'; points: Float32Array; a: number; b: number; ratio: number }
  | { op: 'levelset-resident'; grid: number; thickness: number; phase: number }
  | { op: 'deform-resident'; name: string; handles: Uint32Array; targets: Float32Array }
  | { op: 'smooth-resident'; name: string; sourceId: number; passes: number; noisy?: Float32Array }
  | { op: 'hull-resident'; points: Float32Array }
  | { op: 'minkowski-resident'; left: Float32Array; right: Float32Array }
  | { op: 'sampling-resident'; name: string; count: number; seed: number; ratio: number }
  | ({ op: 'subdivision-resident' } & SubdivisionArgs)
  | { op: 'segment-resident'; name: string; angle: number; explode: number; centre: number[]; radius: number }
  | { op: 'geodesic-resident'; name: string; sources: Uint32Array; pixelRatio: number }
  | { op: 'instances-resident'; name: string; transforms: Float32Array }
  | { op: 'simplify-resident'; name: string; target: number }
  | { op: 'simplify-resident'; name: string; ratio: number }
  | { op: 'sphere-resident'; sphere: SphereArgs };

export type Request =
  | { op: 'planar-emit'; xy: Float64Array; sizes: Uint32Array; refine: boolean; angle: number; area: number }
  | { op: 'remesh-emit'; name: string; target: number; iterations: number }
  | ({ op: 'reconstruction-emit' } & ReconstructionInput)
  | ({ op: 'domain-emit' } & DomainInput)
  | { op: 'init'; pkg: string }
  | { op: 'levelset-emit'; grid: number; thickness: number; phase: number }
  | { op: 'ply-emit'; positions: Float32Array; indices: Uint32Array; format: string }
  | { op: 'minkowski-emit'; left: Float32Array; right: Float32Array }
  | TopologyRequest
  | { op: 'simplify-emit'; name: string; target: number }
  | { op: 'primitive-emit'; primitive: PrimitiveCall }
  | { op: 'sphere-emit'; sphere: SphereArgs }
  | ({ op: 'subdivision-emit' } & SubdivisionArgs)
  | (ResidentSource & { id: number; canvas?: OffscreenCanvas })
  | { op: 'simplify-draw'; id: number; matrix: Float32Array; modelView: Float32Array; width: number; height: number; dark: boolean }
  | { op: 'simplify-close'; id: number }
  | { op: 'smoothing-close'; name: string; id: number }
  | { op: 'mesh'; name: string; positions: Float32Array; indices: Uint32Array }
  | { op: 'slice'; name: string; lane: Lane; point: Vec3; normal: Vec3 }
  | { op: 'distance-grid'; name: string; lane: Lane; min: Vec3; max: Vec3; dimensions: Vec3 }
  | { op: 'rays'; name: string; lane: Lane; rays: Float32Array }
  /** Surface area and signed volume of a registered mesh at new positions;
   * on the GPU lanes with the reference's bits for the check (untimed). */
  | { op: 'measure'; name: string; lane: Lane; positions: Float32Array; reference?: boolean }
  | {
      op: 'boolean-open';
      canvas: OffscreenCanvas;
      width: number;
      height: number;
      name: string;
      positions: Float32Array;
      indices: Uint32Array;
      cutterRadius: number;
      /** Any closed cutter mesh in place of the default sphere, centred on the tool. */
      cutter?: { positions: Float32Array; indices: Uint32Array };
      /** The cutter's wire (endpoint pairs, model units) for the preview's tool guide. */
      wire?: Float32Array;
      background: Vec3;
    }
  | { op: 'boolean'; lane: Lane; operation: BooleanOp; tool: Vec3; eye: Vec3; target: Vec3 }
  | { op: 'boolean-resize'; width: number; height: number }
  | { op: 'boolean-background'; background: Vec3 }
  /** The CPU surface Boolean (no WebGPU needed): `SiteBoolean` over a registered mesh. */
  | { op: 'boolean-cpu-open'; key: string; name: string; radius: number; segments: number; rings: number; cutter?: { positions: Float32Array; indices: Uint32Array } }
  | { op: 'boolean-cpu-tool'; key: string; radius: number; segments: number; rings: number }
  | { op: 'boolean-cpu'; key: string; operation: BooleanOp; tool: Vec3 }
  /** A `SiteMesh` method on a registered mesh (crates/crater-wasm/src/site_ops.rs). */
  | { op: 'site'; name: string; call: string; args: unknown[] }
  /** A free site_ops function (cleanupSoup, minkowskiSum, gyroidLevelSet). */
  | { op: 'site-fn'; call: string; args: unknown[] }
  /** The GPU → CPU form of a preview's call on a registered mesh (the worker's `gpuCall`). */
  | { op: 'gpu'; name: string; call: GpuCall; args: unknown[] }
  /** Ordered triangle pairs on two registered meshes, with the pose applied to B. */
  | { op: 'collide'; lane: 'cpu' | 'emit'; a: string; b: string; pose: Float32Array };

export type GpuIssue = 'unavailable' | 'startup' | 'lost';

export interface InitResult {
  /** The WebGPU adapter's name, or null without WebGPU. */
  adapter: string | null;
  /** Only when the browser or the device prevents GPU use. */
  gpuIssue?: GpuIssue;
}

export type Response =
  | { id: number; ok: true; ms: number; value: unknown }
  | { id: number; ok: false; error: string };
