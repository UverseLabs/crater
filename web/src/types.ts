export type Scale =
  | 'small'
  | 'medium'
  | 'huge'
  | 'giant'
  | 'real-rock'
  | 'lion'
  | 'tyrannosaurus'
  | 'triceratops'
export type Operation = 'union' | 'difference' | 'intersection'
export type BackendMode = 'auto' | 'gpu' | 'cpu'
export type ToolPosition = readonly [number, number, number]

export interface ComputeSpec {
  scale: Scale
  operation: Operation
  backend: BackendMode
  position: ToolPosition
  cold: boolean
  animationFrame?: number
}

export interface RuntimeMetrics {
  animationFrame?: number
  inputTriangles: number
  outputTriangles: number
  outputVolume: number
  totalMs: number
  kernelMs: number
  readbackMs: number
  extractionMs: number
  validationMs: number
  sceneCacheHit: boolean
  poseCacheHit: boolean
  materializedResultHit: boolean
  fieldCacheHit: boolean
  scratchCacheHit: boolean
  closedManifold: boolean
  boundaryEdges: number
  nonManifoldEdges: number
  orientationConflicts: number
  readbackPath: string
  activeSurfaceCells: number
  surfaceCapacity: number
  copiedBytes: number
}

export interface AbMetrics {
  protocol: 'exact-repeat-and-moving-pose'
  finalPosition: ToolPosition
  inputPreparationMs: number
  oneShotMs: number
  cachedMedianMs: number
  cachedP95Ms: number
  cachedP99Ms: number
  cachedMadMs: number
  movingMedianMs: number
  movingP95Ms: number
  movingP99Ms: number
  movingMadMs: number
  cachedSpeedup: number
  samples: number
  cachedResultHits: number
  movingResultHits: number
  cachedSamples: number[]
  movingSamples: number[]
}

export interface MappedExtractionAbMetrics {
  scale: Scale
  position: ToolPosition
  backend: 'gpu'
  controlColdMs: number
  candidateColdMs: number
  controlMedianMs: number
  candidateMedianMs: number
  speedup: number
  samples: number
  controlP95Ms: number
  candidateP95Ms: number
  controlMadMs: number
  candidateMadMs: number
  exactMesh: boolean
  controlSamples: number[]
  candidateSamples: number[]
}

export interface CompactSurfaceAbMetrics extends MappedExtractionAbMetrics {
  controlReadbackPath: string
  candidateReadbackPath: string
  candidateActiveSurfaceCells: number
  candidateSurfaceCapacity: number
  controlCopiedBytes: number
  candidateCopiedBytes: number
}

export interface RenderMeshReadbackAbMetrics extends MappedExtractionAbMetrics {
  controlReadbackPath: string
  candidateReadbackPath: string
  controlCopiedBytes: number
  candidateCopiedBytes: number
  controlReadbackMs: number
  candidateReadbackMs: number
  controlExtractionMs: number
  candidateExtractionMs: number
  positionTolerance: number
}

export interface ValidationAbMetrics extends MappedExtractionAbMetrics {
  controlValidationMs: number
  candidateValidationMs: number
}

export interface LeafTriangleAbMetrics {
  scale: Scale
  position: ToolPosition
  backend: 'gpu'
  controlMedianMs: number
  candidateMedianMs: number
  speedup: number
  samples: number
  controlP95Ms: number
  candidateP95Ms: number
  controlMadMs: number
  candidateMadMs: number
  exactMesh: boolean
  controlSceneBytes: number
  candidateSceneBytes: number
  controlSamples: number[]
  candidateSamples: number[]
}

export interface PreviewTriangleSoupAbMetrics {
  scale: Scale
  position: ToolPosition
  backend: 'gpu'
  ticksPerSample: number
  samples: number
  controlMedianMsPerTick: number
  candidateMedianMsPerTick: number
  speedup: number
  controlP95MsPerTick: number
  candidateP95MsPerTick: number
  controlMadMsPerTick: number
  candidateMadMsPerTick: number
  exactCanonicalGeometry: boolean
  closedManifold: boolean
  candidateTriangleSoup: boolean
  controlRawVertices: number
  candidateRawVertices: number
  outputTriangles: number
  controlSamplesMsPerTick: number[]
  candidateSamplesMsPerTick: number[]
}

export interface ResidentSessionMetrics {
  warmTicks: number
  totalTicks: number
  fullColdMs: number
  fullWarmMedianMs: number
  coldSubmitMs: number
  submitMedianMs: number
  submitP95Ms: number
  submitMadMs: number
  completedSessionMs: number
  amortizedMsPerTick: number
  projectedMaterializeEveryTickMs: number
  speedup: number
  finalMaterializationMs: number
  baselineSamples: number
  scratchEntries: number
  finalPosition: ToolPosition
  finalOutputTriangles: number
  finalOutputVolume: number
  finalOutputClosedManifold: boolean
  fullWarmSamples: number[]
  submitSamples: number[]
}

export interface GpuPreviewMetrics {
  animationFrame?: number
  inputTriangles: number
  outputTriangles: number
  outputVolume: number
  closedManifold: boolean
  topologyValidated: boolean
  cpuAssisted: boolean
  totalMs: number
  renderSubmitMs: number
  sceneCacheHit: boolean
  poseCacheHit: boolean
  fieldCacheHit: boolean
  scratchCacheHit: boolean
  triangleSoup: boolean
  vertexCapacity: number
  indexCapacity: number
  geometryReadback: false
}

export interface VisualGpuPreviewMetrics {
  animationFrame?: number
  inputTriangles: number
  totalMs: number
  submitMs: number
  depthLayersPerOperand: number
  viewConvexOnly: boolean
  exactSurfaceFallback: boolean
  outputTriangles?: number
  outputVolume?: number
  closedManifold?: boolean
  topologyValidated?: boolean
}

export interface VisualGpuPreviewBenchMetrics {
  samples: number
  medianMs: number
  p95Ms: number
  p99Ms: number
  madMs: number
  submitMedianMs: number
  samplesMs: number[]
  finalPosition: ToolPosition
  exactSurfaceFallback: boolean
}

/** Opaque handle for an attribute-complete mesh retained by the worker. */
export type MeshResourceId = number & {
  readonly __meshResourceId: unique symbol
}

export const MeshResourceChannel = {
  normals: 1 << 0,
  tangents: 1 << 1,
  texCoords0: 1 << 2,
  colors0: 1 << 3,
  triangleMaterials: 1 << 4,
} as const

export interface MeshResourceBuffers {
  positions: Float32Array
  indices: Uint32Array
  normals: Float32Array
  tangents: Float32Array
  texCoords0: Float32Array
  colors0: Float32Array
  triangleMaterials: Uint32Array
}

export interface MeshResourceInputBuffers {
  positions: Float32Array
  indices: Uint32Array
  normals?: Float32Array
  tangents?: Float32Array
  texCoords0?: Float32Array
  colors0?: Float32Array
  triangleMaterials?: Uint32Array
}

export interface MeshResourceRegistryMetrics {
  registryRetainedBytes: number
  registryBudgetBytes: number
}

export type MeshResourceErrorCode =
  | 'invalid-request'
  | 'invalid-resource'
  | 'resource-limit'
  | 'registry-limit'
  | 'mesh-validation-failed'
  | 'internal-error'

export interface MeshResourceErrorDetails {
  code: MeshResourceErrorCode
  message: string
  stage: 'create' | 'drop' | 'download' | 'transform' | 'protocol'
  resource?: string
  required?: number
  limit?: number
  sourceIndex?: number
}

export type MeshResourceCommand =
  | {
      type: 'mesh-resource-create'
      requestId: number
      buffers: MeshResourceBuffers
    }
  | { type: 'mesh-resource-drop'; requestId: number; resourceId: MeshResourceId }
  | { type: 'mesh-resource-download'; requestId: number; resourceId: MeshResourceId }
  | {
      type: 'mesh-resource-transform'
      requestId: number
      resourceId: MeshResourceId
      transform: Float32Array
    }

export type MeshResourceEvent =
  | ({
      type: 'mesh-resource-created'
      requestId: number
      resourceId: MeshResourceId
      vertexCount: number
      triangleCount: number
      channelMask: number
      retainedBytes: number
      peakWorkspaceBytes: number
    } & MeshResourceRegistryMetrics)
  | ({
      type: 'mesh-resource-transformed'
      requestId: number
      sourceResourceId: MeshResourceId
      resourceId: MeshResourceId
      vertexCount: number
      triangleCount: number
      channelMask: number
      retainedBytes: number
      peakWorkspaceBytes: number
    } & MeshResourceRegistryMetrics)
  | ({
      type: 'mesh-resource-dropped'
      requestId: number
      resourceId: MeshResourceId
    } & MeshResourceRegistryMetrics)
  | {
      type: 'mesh-resource-downloaded'
      requestId: number
      resourceId: MeshResourceId
      vertexCount: number
      triangleCount: number
      channelMask: number
      buffers: MeshResourceBuffers
    }
  | { type: 'mesh-resource-error'; requestId: number; error: MeshResourceErrorDetails }

/** Opaque handle for a MeshQuery retained by the Boolean worker. */
export type MeshQueryResourceId = number & {
  readonly __meshQueryResourceId: unique symbol
}

export type MeshQueryBuildStrategy = 'trace-optimized' | 'fast-build'

/**
 * Explicit triangle-soup interior convention. These rules do not imply that
 * the source is closed, manifold, consistently oriented, or self-intersection
 * free. `oriented-sheet` is a local side test rather than a solid guarantee.
 */
export type MeshQueryFillRule = 'even-odd' | 'non-zero' | 'oriented-sheet'

export const MeshQueryPointClassification = {
  outside: 0,
  inside: 1,
  boundary: 2,
} as const

export type MeshQueryCommand =
  | {
      type: 'mesh-query-create'
      requestId: number
      positions: Float32Array
      indices: Uint32Array
      strategy: MeshQueryBuildStrategy
    }
  | { type: 'mesh-query-drop'; requestId: number; resourceId: MeshQueryResourceId }
  | {
      type: 'mesh-query-closest-points'
      requestId: number
      resourceId: MeshQueryResourceId
      points: Float32Array
    }
  | {
      type: 'mesh-query-closest-points-transformed'
      requestId: number
      resourceId: MeshQueryResourceId
      transform: Float32Array
      points: Float32Array
    }
  | {
      type: 'mesh-query-signed-distances'
      requestId: number
      resourceId: MeshQueryResourceId
      points: Float32Array
      fillRule: MeshQueryFillRule
    }
  | {
      type: 'mesh-query-signed-distances-transformed'
      requestId: number
      resourceId: MeshQueryResourceId
      transform: Float32Array
      points: Float32Array
      fillRule: MeshQueryFillRule
    }
  | {
      type: 'mesh-query-contains-points'
      requestId: number
      resourceId: MeshQueryResourceId
      points: Float32Array
      fillRule: MeshQueryFillRule
    }
  | {
      type: 'mesh-query-contains-points-transformed'
      requestId: number
      resourceId: MeshQueryResourceId
      transform: Float32Array
      points: Float32Array
      fillRule: MeshQueryFillRule
    }
  | {
      type: 'mesh-query-classify-points'
      requestId: number
      resourceId: MeshQueryResourceId
      points: Float32Array
      fillRule: MeshQueryFillRule
      surfaceTolerance: number
    }
  | {
      type: 'mesh-query-classify-points-transformed'
      requestId: number
      resourceId: MeshQueryResourceId
      transform: Float32Array
      points: Float32Array
      fillRule: MeshQueryFillRule
      surfaceTolerance: number
    }
  | {
      type: 'mesh-query-raycast-batch'
      requestId: number
      resourceId: MeshQueryResourceId
      rays: Float32Array
      allHits: boolean
    }
  | {
      type: 'mesh-query-raycast-batch-transformed'
      requestId: number
      resourceId: MeshQueryResourceId
      transform: Float32Array
      rays: Float32Array
      allHits: boolean
    }

export interface MeshQueryClosestPointsResult {
  pointCount: number
  positions: Float32Array
  geometricNormals: Float32Array
  distances: Float32Array
  triangleIds: Uint32Array
  barycentrics: Float32Array
}

export interface MeshQueryRaycastBatchResult {
  rayCount: number
  hitCount: number
  offsets: Uint32Array
  triangleIds: Uint32Array
  distances: Float32Array
  frontFaces: Uint8Array
  positions: Float32Array
  barycentrics: Float32Array
  geometricNormals: Float32Array
}

export interface MeshQueryRegistryMetrics {
  registryRetainedBytes: number
  registryBudgetBytes: number
}

export type MeshQueryEvent =
  | {
      type: 'mesh-query-created'
      requestId: number
      resourceId: MeshQueryResourceId
      accelerationBytes: number
      sourceBytes: number
      retainedBytes: number
      estimatedRetainedBytes: number
      buildStrategy: MeshQueryBuildStrategy
    } & MeshQueryRegistryMetrics
  | ({
      type: 'mesh-query-dropped'
      requestId: number
      resourceId: MeshQueryResourceId
    } & MeshQueryRegistryMetrics)
  | ({ type: 'mesh-query-closest-points-result'; requestId: number } &
      MeshQueryClosestPointsResult)
  | {
      type: 'mesh-query-signed-distances-result'
      requestId: number
      values: Float32Array
    }
  | {
      type: 'mesh-query-contains-points-result'
      requestId: number
      values: Uint8Array
    }
  | {
      type: 'mesh-query-classify-points-result'
      requestId: number
      values: Uint8Array
    }
  | ({ type: 'mesh-query-raycast-batch-result'; requestId: number } &
      MeshQueryRaycastBatchResult)
  | { type: 'mesh-query-error'; requestId: number; message: string }

export type WorkerCommand =
  | { type: 'init' }
  | { type: 'clear' }
  | { type: 'preview-init'; canvas: OffscreenCanvas; width: number; height: number }
  | { type: 'preview-resize'; width: number; height: number }
  | { type: 'preview-camera'; eye: ToolPosition; target: ToolPosition }
  | { type: 'compute'; id: number; spec: ComputeSpec }
  | { type: 'preview'; id: number; spec: ComputeSpec }
  | { type: 'visual-preview'; id: number; spec: ComputeSpec }
  | { type: 'visual-preview-bench'; id: number; spec: ComputeSpec }
  | { type: 'ab'; id: number; spec: ComputeSpec }
  | { type: 'mapped-ab'; id: number; spec: ComputeSpec }
  | { type: 'compact-ab'; id: number; spec: ComputeSpec }
  | { type: 'render-readback-ab'; id: number; spec: ComputeSpec }
  | { type: 'validation-ab'; id: number; spec: ComputeSpec }
  | { type: 'leaf-triangle-ab'; id: number; spec: ComputeSpec }
  | { type: 'preview-soup-ab'; id: number; spec: ComputeSpec }
  | { type: 'resident-ab'; id: number; spec: ComputeSpec }
  | MeshResourceCommand
  | MeshQueryCommand

export type WorkerEvent =
  | { type: 'ready'; adapterName: string; adapterBackend: string }
  | { type: 'preview-ready' }
  | { type: 'working'; id: number }
  | ({ type: 'preview-result'; id: number } & GpuPreviewMetrics)
  | ({ type: 'visual-preview-result'; id: number } & VisualGpuPreviewMetrics)
  | ({ type: 'visual-preview-bench-result'; id: number; bench: VisualGpuPreviewBenchMetrics })
  | ({ type: 'result'; id: number } & RuntimeMetrics)
  | ({ type: 'ab-result'; id: number; ab: AbMetrics } & RuntimeMetrics)
  | ({
      type: 'mapped-ab-result'
      id: number
      mapped: MappedExtractionAbMetrics
    } & RuntimeMetrics)
  | ({
      type: 'compact-ab-result'
      id: number
      compact: CompactSurfaceAbMetrics
    } & RuntimeMetrics)
  | ({
      type: 'render-readback-ab-result'
      id: number
      renderReadback: RenderMeshReadbackAbMetrics
    } & RuntimeMetrics)
  | ({
      type: 'validation-ab-result'
      id: number
      validation: ValidationAbMetrics
    } & RuntimeMetrics)
  | ({
      type: 'leaf-triangle-ab-result'
      id: number
      leafTriangle: LeafTriangleAbMetrics
    } & RuntimeMetrics)
  | {
      type: 'preview-soup-ab-result'
      id: number
      soup: PreviewTriangleSoupAbMetrics
    }
  | ({
      type: 'resident-ab-result'
      id: number
      resident: ResidentSessionMetrics
    } & RuntimeMetrics)
  | { type: 'error'; id?: number; message: string }
  | MeshResourceEvent
  | MeshQueryEvent
