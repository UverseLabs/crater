/// <reference lib="webworker" />

import type {
  DemoEngine,
  DemoOutput,
  DemoPreviewOutput,
  DemoVisualPreviewOutput,
  DemoPreviewSessionOutput,
  DemoResidentField,
  MeshQuery,
  MeshResource as WasmMeshResource,
  MeshQueryFillRule as WasmMeshQueryFillRule,
  RaycastBatchHits,
} from '../wasm/pkg/crater_wasm'
import type {
  ComputeSpec,
  LeafTriangleAbMetrics,
  PreviewTriangleSoupAbMetrics,
  RenderMeshReadbackAbMetrics,
  ValidationAbMetrics,
  ResidentSessionMetrics,
  VisualGpuPreviewMetrics,
  MeshQueryBuildStrategy,
  MeshQueryClosestPointsResult,
  MeshQueryCommand,
  MeshQueryEvent,
  MeshQueryFillRule,
  MeshQueryRaycastBatchResult,
  MeshQueryResourceId,
  MeshResourceBuffers,
  MeshResourceCommand,
  MeshResourceErrorCode,
  MeshResourceErrorDetails,
  MeshResourceEvent,
  MeshResourceId,
  WorkerCommand,
  WorkerEvent,
} from '../types'
import { MeshQueryRegistryBudget } from './meshQueryBudget'
import {
  MeshResourceBudgetError,
  MeshResourceRegistryBudget,
} from './meshResourceBudget'

const scope = self as DedicatedWorkerGlobalScope
type WasmModule = typeof import('../wasm/pkg/crater_wasm')
type ThreadedWasmModule = WasmModule & {
  initThreadPool?: (threads: number) => Promise<void>
}
type RealRockGeometry = { positions: Float32Array; indices: Uint32Array }
type RetainedMeshQuery = {
  query: MeshQuery
  retainedBytes: number
}
type RetainedMeshResource = {
  mesh: WasmMeshResource
  retainedBytes: number
}

// More workers regress dense surface splitting through allocator contention.
// Keep the threaded build on the measured four-worker sweet spot. The optional
// export check preserves the explicitly supported single-threaded fallback.
const SURFACE_THREAD_POOL_SIZE = 4
// Default trace-optimized Giant retains roughly 261 MiB and conservatively
// estimates roughly 288 MiB. This admits two such resources, rejects a third
// before construction, and leaves the rest of the worker's address space
// outside this registry's accounting boundary.
const MESH_QUERY_REGISTRY_BUDGET_BYTES = 768 * 1024 * 1024
const MESH_RESOURCE_REGISTRY_BUDGET_BYTES = 768 * 1024 * 1024
const MESH_RESOURCE_PER_RESOURCE_BUDGET_BYTES = 256 * 1024 * 1024
const MESH_RESOURCE_PEAK_WORKSPACE_BUDGET_BYTES = 512 * 1024 * 1024

let wasmModulePromise: Promise<WasmModule> | undefined
let enginePromise: Promise<DemoEngine> | undefined
let realRockGeometryPromise: Promise<RealRockGeometry> | undefined
const registeredFixtures = new WeakMap<object, Set<string>>()
const meshQueries = new Map<number, RetainedMeshQuery>()
let nextMeshQueryResourceId = 1
const meshQueryBudget = new MeshQueryRegistryBudget(MESH_QUERY_REGISTRY_BUDGET_BYTES)
const meshResources = new Map<number, RetainedMeshResource>()
let nextMeshResourceId = 1
const meshResourceBudget = new MeshResourceRegistryBudget(
  MESH_RESOURCE_REGISTRY_BUDGET_BYTES,
  MESH_RESOURCE_PER_RESOURCE_BUDGET_BYTES,
  MESH_RESOURCE_PEAK_WORKSPACE_BUDGET_BYTES,
)

function loadWasmModule(): Promise<WasmModule> {
  wasmModulePromise ??= (async () => {
    const wasm = await import('../wasm/pkg/crater_wasm.js')
    await wasm.default()
    const initThreadPool = (wasm as ThreadedWasmModule).initThreadPool
    if (initThreadPool && globalThis.crossOriginIsolated) {
      await initThreadPool(SURFACE_THREAD_POOL_SIZE)
    }
    return wasm
  })()
  return wasmModulePromise
}

async function createEngine(
  directMappedExtraction: boolean,
  compactSurfaceReadback = false,
  leafTrianglePacking?: boolean,
  previewTriangleSoup?: boolean,
  sortedValidation?: boolean,
): Promise<DemoEngine> {
  const wasm = await loadWasmModule()
  return wasm.DemoEngine.create(
    undefined,
    directMappedExtraction,
    compactSurfaceReadback,
    leafTrianglePacking,
    previewTriangleSoup,
    sortedValidation,
  )
}

function initialize(): Promise<DemoEngine> {
  enginePromise ??= createEngine(false, false, undefined, undefined, true)
  return enginePromise
}

async function resolveFixture(engine: DemoEngine, spec: ComputeSpec): Promise<ComputeSpec> {
  if (spec.scale === 'real-rock') {
    if (!isFixtureRegistered(engine, spec.scale)) {
      realRockGeometryPromise ??= import('./realRock').then(({ loadRealRockGeometry }) =>
        loadRealRockGeometry(),
      )
      const geometry = await realRockGeometryPromise
      engine.registerRealRock(geometry.positions, geometry.indices)
      markFixtureRegistered(engine, spec.scale)
    }
    return spec
  }
  if (!['lion', 'tyrannosaurus', 'triceratops'].includes(spec.scale)) return spec

  const { loadSampleFixture } = await import('./sampleFixtures')
  const fixture = await loadSampleFixture(spec.scale as 'lion' | 'tyrannosaurus' | 'triceratops')
  const frame = spec.scale === 'triceratops'
    ? Math.abs(Math.trunc(spec.animationFrame ?? 0)) % fixture.frames.length
    : 0
  const fixtureName = spec.scale === 'triceratops'
    ? `${spec.scale}-frame-${frame}`
    : spec.scale
  if (!isFixtureRegistered(engine, fixtureName)) {
    const geometry = fixture.frames[frame]
    const resolution = spec.scale === 'triceratops' ? 96 : 128
    const cutterRadius = spec.scale === 'triceratops' ? 0.42 : 0.48
    engine.registerFixture(
      fixtureName,
      geometry.positions,
      geometry.indices,
      resolution,
      cutterRadius,
    )
    markFixtureRegistered(engine, fixtureName)
  }
  return { ...spec, scale: fixtureName as ComputeSpec['scale'] }
}

function isFixtureRegistered(engine: DemoEngine, name: string): boolean {
  return registeredFixtures.get(engine)?.has(name) ?? false
}

function markFixtureRegistered(engine: DemoEngine, name: string): void {
  let fixtures = registeredFixtures.get(engine)
  if (!fixtures) {
    fixtures = new Set()
    registeredFixtures.set(engine, fixtures)
  }
  fixtures.add(name)
}

function messageText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

let commandChain = Promise.resolve()
let latestCameraCommand: Extract<WorkerCommand, { type: 'preview-camera' }> | undefined
let cameraCommandQueued = false
scope.addEventListener('message', (event: MessageEvent<WorkerCommand>) => {
  if (event.data.type === 'preview-camera') {
    latestCameraCommand = event.data
    queueLatestCamera()
    return
  }
  commandChain = commandChain.then(() => handleCommand(event.data))
})

function queueLatestCamera(): void {
  if (cameraCommandQueued) return
  cameraCommandQueued = true
  commandChain = commandChain.then(async () => {
    const command = latestCameraCommand
    latestCameraCommand = undefined
    cameraCommandQueued = false
    if (command) await handleCommand(command)
    if (latestCameraCommand) queueLatestCamera()
  })
}
scope.addEventListener('error', (event) => {
  const details = event.error instanceof Error ? event.error.stack : event.message
  post({ type: 'error', message: `worker error: ${details}` })
})
scope.addEventListener('unhandledrejection', (event) => {
  post({ type: 'error', message: `worker rejection: ${messageText(event.reason)}` })
})

async function handleCommand(command: WorkerCommand): Promise<void> {
  try {
    if (isMeshResourceCommand(command)) {
      await handleMeshResourceCommand(command)
      return
    }
    if (isMeshQueryCommand(command)) {
      await handleMeshQueryCommand(command)
      return
    }
    const engine = await initialize()
    if (command.type === 'init') {
      post({
        type: 'ready',
        adapterName: engine.adapterName,
        adapterBackend: engine.adapterBackend,
      })
      return
    }
    if (command.type === 'clear') {
      engine.clearCache()
      return
    }
    if (command.type === 'preview-init') {
      await engine.attachPreviewCanvas(command.canvas, command.width, command.height)
      post({ type: 'preview-ready' })
      return
    }
    if (command.type === 'preview-resize') {
      engine.resizePreview(command.width, command.height)
      return
    }
    if (command.type === 'preview-camera') {
      engine.setPreviewCamera(...command.eye, ...command.target)
      return
    }

    post({ type: 'working', id: command.id })
    if (command.type === 'preview') {
      await runPreview(engine, command.id, command.spec)
      return
    }
    if (command.type === 'visual-preview') {
      await runVisualPreview(engine, command.id, command.spec)
      return
    }
    if (command.type === 'visual-preview-bench') {
      await runVisualPreviewBench(engine, command.id, command.spec)
      return
    }
    if (command.type === 'ab') {
      await runAbTest(engine, command.id, command.spec)
      return
    }
    if (command.type === 'mapped-ab') {
      await runMappedExtractionAbTest(engine, command.id, command.spec)
      return
    }
    if (command.type === 'compact-ab') {
      await runCompactSurfaceAbTest(engine, command.id, command.spec)
      return
    }
    if (command.type === 'render-readback-ab') {
      await runRenderMeshReadbackAbTest(engine, command.id, command.spec)
      return
    }
    if (command.type === 'validation-ab') {
      await runValidationAbTest(engine, command.id, command.spec)
      return
    }
    if (command.type === 'leaf-triangle-ab') {
      await runLeafTriangleAbTest(engine, command.id, command.spec)
      return
    }
    if (command.type === 'preview-soup-ab') {
      await runPreviewTriangleSoupAbTest(engine, command.id, command.spec)
      return
    }
    if (command.type === 'resident-ab') {
      await runResidentAbTest(engine, command.id, command.spec)
      return
    }
    if (command.spec.cold) engine.clearCache()
    const output = await computeRendered(engine, command.spec)
    try {
      postOutput({
        type: 'result',
        id: command.id,
        output,
        animationFrame: command.spec.animationFrame,
      })
    } finally {
      output.free()
    }
  } catch (error) {
    if (isMeshResourceCommand(command)) {
      postMeshResource({
        type: 'mesh-resource-error',
        requestId: command.requestId,
        error: meshResourceErrorDetails(error, command),
      })
      return
    }
    if (isMeshQueryCommand(command)) {
      postQuery({
        type: 'mesh-query-error',
        requestId: command.requestId,
        message: messageText(error),
      })
      return
    }
    post({
      type: 'error',
      id: 'id' in command ? command.id : undefined,
      message: messageText(error),
    })
  }
}

async function runPreview(engine: DemoEngine, id: number, spec: ComputeSpec): Promise<void> {
  const resolved = await resolveFixture(engine, spec)
  const [x, y, z] = resolved.position
  const output: DemoPreviewOutput = await engine.renderPreview(
    resolved.scale,
    resolved.operation,
    x,
    y,
    z,
  )
  try {
    post({
      type: 'preview-result',
      id,
      animationFrame: spec.animationFrame,
      inputTriangles: output.inputTriangles,
      outputTriangles: output.outputTriangles,
      outputVolume: output.outputVolume,
      closedManifold: output.closedManifold,
      topologyValidated: output.topologyValidated,
      cpuAssisted: output.cpuAssisted,
      totalMs: output.totalMs,
      renderSubmitMs: output.renderSubmitMs,
      sceneCacheHit: output.sceneCacheHit,
      poseCacheHit: output.poseCacheHit,
      fieldCacheHit: output.fieldCacheHit,
      scratchCacheHit: output.scratchCacheHit,
      triangleSoup: output.triangleSoup,
      vertexCapacity: output.vertexCapacity,
      indexCapacity: output.indexCapacity,
      geometryReadback: false,
    })
  } finally {
    output.free()
  }
}

async function compute(engine: DemoEngine, spec: Extract<WorkerCommand, { type: 'compute' }>['spec']) {
  const resolved = await resolveFixture(engine, spec)
  const [x, y, z] = resolved.position
  return engine.compute(resolved.scale, resolved.operation, resolved.backend, x, y, z)
}

async function computeRendered(
  engine: DemoEngine,
  spec: Extract<WorkerCommand, { type: 'compute' }>['spec'],
) {
  const resolved = await resolveFixture(engine, spec)
  const [x, y, z] = resolved.position
  return engine.computeAndRender(
    resolved.scale,
    resolved.operation,
    resolved.backend,
    x,
    y,
    z,
  )
}

async function dispatchResident(
  engine: DemoEngine,
  spec: ComputeSpec,
  position: ComputeSpec['position'],
): Promise<DemoResidentField> {
  const resolved = await resolveFixture(engine, spec)
  const [x, y, z] = position
  return engine.dispatchResident(resolved.scale, resolved.operation, resolved.backend, x, y, z)
}

async function runAbTest(
  engine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'ab' }>['spec'],
): Promise<void> {
  const sampleCount = 11
  const preparationStarted = performance.now()
  const resolved = await resolveFixture(engine, spec)
  engine.prepareFixtureInputs(resolved.scale)
  const inputPreparationMs = performance.now() - preparationStarted
  engine.clearResultCache()
  const oneShot = await compute(engine, spec)
  const oneShotMs = oneShot.totalMs
  try {
    assertBenchmarkOutput(oneShot, spec, 'One-shot benchmark sample')
  } catch (error) {
    oneShot.free()
    throw error
  }
  oneShot.free()

  const cachedSamples: number[] = []
  let cachedResultHits = 0
  for (let sample = 0; sample < sampleCount; sample += 1) {
    const cached = await compute(engine, spec)
    try {
      assertBenchmarkOutput(cached, spec, `Exact-repeat sample ${sample + 1}`)
      cachedSamples.push(cached.totalMs)
      cachedResultHits += Number(cached.materializedResultHit)
    } catch (error) {
      cached.free()
      throw error
    }
    cached.free()
  }

  const movingSamples: number[] = []
  let movingResultHits = 0
  let moving: DemoOutput | undefined
  const finalPosition = residentPosition(spec.position, sampleCount, sampleCount)
  for (let sample = 0; sample < sampleCount; sample += 1) {
    moving?.free()
    const position = residentPosition(spec.position, sample + 1, sampleCount)
    const movingSpec = { ...spec, position }
    moving = await compute(engine, movingSpec)
    try {
      assertBenchmarkOutput(moving, movingSpec, `Moving-pose sample ${sample + 1}`)
    } catch (error) {
      moving.free()
      moving = undefined
      throw error
    }
    movingSamples.push(moving.totalMs)
    movingResultHits += Number(moving.materializedResultHit)
  }
  if (!moving) throw new Error('A/B test produced no moving-pose sample')
  moving.free()
  moving = undefined
  const finalSpec = { ...spec, position: finalPosition }
  const rendered = await computeRendered(engine, finalSpec)
  try {
    assertBenchmarkOutput(rendered, finalSpec, 'Final moving-pose display')
    postOutput({
      type: 'ab-result',
      id,
      output: rendered,
      finalPosition,
      inputPreparationMs,
      oneShotMs,
      sampleCount,
      cachedSamples,
      movingSamples,
      cachedResultHits,
      movingResultHits,
    })
  } finally {
    rendered.free()
  }
}

async function runMappedExtractionAbTest(
  controlEngine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'mapped-ab' }>['spec'],
): Promise<void> {
  const gpuSpec: ComputeSpec = { ...spec, backend: 'gpu', cold: false }
  const sampleCount = spec.scale === 'giant' ? 3 : 11
  const candidateEngine = await createEngine(true, false, undefined, undefined, true)
  let controlLast: DemoOutput | undefined
  let candidateLast: DemoOutput | undefined
  try {
    await resolveFixture(controlEngine, gpuSpec)
    await resolveFixture(candidateEngine, gpuSpec)
    controlEngine.clearCache()
    candidateEngine.clearCache()

    const controlCold = await compute(controlEngine, gpuSpec)
    const controlColdMs = controlCold.totalMs
    try {
      assertBenchmarkOutput(controlCold, gpuSpec, 'Copied-readback cold sample')
    } finally {
      controlCold.free()
    }
    const candidateCold = await compute(candidateEngine, gpuSpec)
    const candidateColdMs = candidateCold.totalMs
    try {
      assertBenchmarkOutput(candidateCold, gpuSpec, 'Mapped-readback cold sample')
    } finally {
      candidateCold.free()
    }

    const controlSamples: number[] = []
    const candidateSamples: number[] = []
    for (let sample = 0; sample < sampleCount; sample += 1) {
      const controlFirst = sample % 2 === 0
      for (const mode of controlFirst ? ['control', 'candidate'] : ['candidate', 'control']) {
        if (mode === 'control') {
          controlLast?.free()
          controlLast = await compute(controlEngine, gpuSpec)
          try {
            assertBenchmarkOutput(controlLast, gpuSpec, `Copied-readback sample ${sample + 1}`)
          } catch (error) {
            controlLast.free()
            controlLast = undefined
            throw error
          }
          controlSamples.push(controlLast.totalMs)
        } else {
          candidateLast?.free()
          candidateLast = await compute(candidateEngine, gpuSpec)
          try {
            assertBenchmarkOutput(candidateLast, gpuSpec, `Mapped-readback sample ${sample + 1}`)
          } catch (error) {
            candidateLast.free()
            candidateLast = undefined
            throw error
          }
          candidateSamples.push(candidateLast.totalMs)
        }
      }
    }
    if (!controlLast || !candidateLast) {
      throw new Error('Mapped extraction A/B produced no warm result')
    }
    assertExactMesh(controlLast, candidateLast)
    const controlMedianMs = median(controlSamples)
    const candidateMedianMs = median(candidateSamples)
    postOutput({
      type: 'mapped-ab-result',
      id,
      output: candidateLast,
      mapped: {
        scale: gpuSpec.scale,
        position: gpuSpec.position,
        backend: 'gpu',
        controlColdMs,
        candidateColdMs,
        controlMedianMs,
        candidateMedianMs,
        speedup: controlMedianMs / Math.max(candidateMedianMs, Number.EPSILON),
        samples: sampleCount,
        controlP95Ms: percentile(controlSamples, 0.95),
        candidateP95Ms: percentile(candidateSamples, 0.95),
        controlMadMs: medianAbsoluteDeviation(controlSamples),
        candidateMadMs: medianAbsoluteDeviation(candidateSamples),
        exactMesh: true,
        controlSamples,
        candidateSamples,
      },
    })
  } finally {
    controlLast?.free()
    candidateLast?.free()
    candidateEngine.free()
  }
}

async function runCompactSurfaceAbTest(
  controlEngine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'compact-ab' }>['spec'],
): Promise<void> {
  const gpuSpec: ComputeSpec = { ...spec, backend: 'gpu', cold: false }
  const sampleCount = spec.scale === 'giant' ? 7 : 11
  const candidateEngine = await createEngine(false, true, undefined, undefined, true)
  let controlLast: DemoOutput | undefined
  let candidateLast: DemoOutput | undefined
  try {
    await resolveFixture(controlEngine, gpuSpec)
    await resolveFixture(candidateEngine, gpuSpec)
    controlEngine.clearCache()
    candidateEngine.clearCache()

    const controlCold = await materializeTimed(
      controlEngine,
      gpuSpec,
      'Full-field cold materialization',
    )
    const controlColdMs = controlCold.incrementalMs
    controlCold.output.free()
    const candidateCold = await materializeTimed(
      candidateEngine,
      gpuSpec,
      'Compact cold materialization',
    )
    const candidateColdMs = candidateCold.incrementalMs
    candidateCold.output.free()

    const controlSamples: number[] = []
    const candidateSamples: number[] = []
    for (let sample = 0; sample < sampleCount; sample += 1) {
      const controlFirst = sample % 2 === 0
      for (const mode of controlFirst ? ['control', 'candidate'] : ['candidate', 'control']) {
        if (mode === 'control') {
          controlLast?.free()
          const result = await materializeTimed(
            controlEngine,
            gpuSpec,
            `Full-field materialization ${sample + 1}`,
          )
          controlLast = result.output
          controlSamples.push(result.incrementalMs)
        } else {
          candidateLast?.free()
          const result = await materializeTimed(
            candidateEngine,
            gpuSpec,
            `Compact materialization ${sample + 1}`,
          )
          candidateLast = result.output
          candidateSamples.push(result.incrementalMs)
        }
      }
    }
    if (!controlLast || !candidateLast) {
      throw new Error('Compact surface A/B produced no warm result')
    }
    assertExactMesh(controlLast, candidateLast)
    if (controlLast.readbackPath !== 'full-field') {
      throw new Error(`Compact A/B control used unexpected ${controlLast.readbackPath} readback`)
    }
    if (candidateLast.readbackPath !== 'compact-surface') {
      throw new Error(
        `Compact A/B candidate used ${candidateLast.readbackPath}; overflow/fallback timings are not accepted`,
      )
    }
    const controlMedianMs = median(controlSamples)
    const candidateMedianMs = median(candidateSamples)
    postOutput({
      type: 'compact-ab-result',
      id,
      output: candidateLast,
      compact: {
        scale: gpuSpec.scale,
        position: gpuSpec.position,
        backend: 'gpu',
        controlColdMs,
        candidateColdMs,
        controlMedianMs,
        candidateMedianMs,
        speedup: controlMedianMs / Math.max(candidateMedianMs, Number.EPSILON),
        samples: sampleCount,
        controlP95Ms: percentile(controlSamples, 0.95),
        candidateP95Ms: percentile(candidateSamples, 0.95),
        controlMadMs: medianAbsoluteDeviation(controlSamples),
        candidateMadMs: medianAbsoluteDeviation(candidateSamples),
        exactMesh: true,
        controlSamples,
        candidateSamples,
        controlReadbackPath: controlLast.readbackPath,
        candidateReadbackPath: candidateLast.readbackPath,
        candidateActiveSurfaceCells: candidateLast.activeSurfaceCells,
        candidateSurfaceCapacity: candidateLast.surfaceCapacity,
        controlCopiedBytes: controlLast.copiedBytes,
        candidateCopiedBytes: candidateLast.copiedBytes,
      },
    })
  } finally {
    controlLast?.free()
    candidateLast?.free()
    candidateEngine.free()
  }
}

async function runRenderMeshReadbackAbTest(
  engine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'render-readback-ab' }>['spec'],
): Promise<void> {
  const gpuSpec: ComputeSpec = { ...spec, backend: 'gpu', cold: false }
  const sampleCount = ['giant', 'lion', 'tyrannosaurus'].includes(spec.scale) ? 7 : 11
  let controlLast: DemoOutput | undefined
  let candidateLast: DemoOutput | undefined
  try {
    await resolveFixture(engine, gpuSpec)
    engine.clearCache()

    const controlCold = await materializeTimed(engine, gpuSpec, 'Full-field cold materialization')
    controlCold.output.free()
    const candidateCold = await materializeRenderTimed(
      engine,
      gpuSpec,
      'GPU-emitted cold materialization',
    )
    candidateCold.output.free()

    const controlSamples: number[] = []
    const candidateSamples: number[] = []
    for (let sample = 0; sample < sampleCount; sample += 1) {
      const controlFirst = sample % 2 === 0
      for (const mode of controlFirst ? ['control', 'candidate'] : ['candidate', 'control']) {
        if (mode === 'control') {
          controlLast?.free()
          const result = await materializeTimed(
            engine,
            gpuSpec,
            `Full-field materialization ${sample + 1}`,
          )
          controlLast = result.output
          controlSamples.push(result.incrementalMs)
        } else {
          candidateLast?.free()
          const result = await materializeRenderTimed(
            engine,
            gpuSpec,
            `GPU-emitted materialization ${sample + 1}`,
          )
          candidateLast = result.output
          candidateSamples.push(result.incrementalMs)
        }
      }
    }
    if (!controlLast || !candidateLast) {
      throw new Error('GPU mesh readback A/B produced no warm result')
    }
    assertRenderMeshQuality(controlLast, candidateLast)
    if (controlLast.readbackPath !== 'full-field') {
      throw new Error(`GPU mesh A/B control used unexpected ${controlLast.readbackPath} readback`)
    }
    if (candidateLast.readbackPath !== 'render-mesh') {
      throw new Error(
        `GPU mesh A/B candidate used unexpected ${candidateLast.readbackPath} readback`,
      )
    }
    const controlMedianMs = median(controlSamples)
    const candidateMedianMs = median(candidateSamples)
    const renderReadback: RenderMeshReadbackAbMetrics = {
      scale: gpuSpec.scale,
      position: gpuSpec.position,
      backend: 'gpu',
      controlColdMs: controlCold.incrementalMs,
      candidateColdMs: candidateCold.incrementalMs,
      controlMedianMs,
      candidateMedianMs,
      speedup: controlMedianMs / Math.max(candidateMedianMs, Number.EPSILON),
      samples: sampleCount,
      controlP95Ms: percentile(controlSamples, 0.95),
      candidateP95Ms: percentile(candidateSamples, 0.95),
      controlMadMs: medianAbsoluteDeviation(controlSamples),
      candidateMadMs: medianAbsoluteDeviation(candidateSamples),
      exactMesh: false,
      controlSamples,
      candidateSamples,
      controlReadbackPath: controlLast.readbackPath,
      candidateReadbackPath: candidateLast.readbackPath,
      controlCopiedBytes: controlLast.copiedBytes,
      candidateCopiedBytes: candidateLast.copiedBytes,
      controlReadbackMs: controlLast.readbackMs,
      candidateReadbackMs: candidateLast.readbackMs,
      controlExtractionMs: controlLast.extractionMs,
      candidateExtractionMs: candidateLast.extractionMs,
      positionTolerance: 1e-3,
    }
    postOutput({
      type: 'render-readback-ab-result',
      id,
      output: candidateLast,
      renderReadback,
    })
  } finally {
    controlLast?.free()
    candidateLast?.free()
  }
}

async function runValidationAbTest(
  _defaultEngine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'validation-ab' }>['spec'],
): Promise<void> {
  const gpuSpec: ComputeSpec = { ...spec, backend: 'gpu', cold: false }
  const sampleCount = ['giant', 'lion', 'tyrannosaurus'].includes(spec.scale) ? 7 : 11
  const controlEngine = await createEngine(false, false, undefined, undefined, false)
  const candidateEngine = await createEngine(false, false, undefined, undefined, true)
  let controlLast: DemoOutput | undefined
  let candidateLast: DemoOutput | undefined
  try {
    await resolveFixture(controlEngine, gpuSpec)
    await resolveFixture(candidateEngine, gpuSpec)
    controlEngine.clearCache()
    candidateEngine.clearCache()

    const controlCold = await materializeTimed(controlEngine, gpuSpec, 'Hash validation cold')
    controlCold.output.free()
    const candidateCold = await materializeTimed(candidateEngine, gpuSpec, 'Sorted validation cold')
    candidateCold.output.free()

    const controlSamples: number[] = []
    const candidateSamples: number[] = []
    for (let sample = 0; sample < sampleCount; sample += 1) {
      const controlFirst = sample % 2 === 0
      for (const mode of controlFirst ? ['control', 'candidate'] : ['candidate', 'control']) {
        if (mode === 'control') {
          controlLast?.free()
          const result = await materializeTimed(
            controlEngine,
            gpuSpec,
            `Hash validation ${sample + 1}`,
          )
          controlLast = result.output
          controlSamples.push(result.incrementalMs)
        } else {
          candidateLast?.free()
          const result = await materializeTimed(
            candidateEngine,
            gpuSpec,
            `Sorted validation ${sample + 1}`,
          )
          candidateLast = result.output
          candidateSamples.push(result.incrementalMs)
        }
      }
    }
    if (!controlLast || !candidateLast) throw new Error('Validation A/B produced no warm result')
    assertExactMesh(controlLast, candidateLast)
    const controlMedianMs = median(controlSamples)
    const candidateMedianMs = median(candidateSamples)
    const validation: ValidationAbMetrics = {
      scale: gpuSpec.scale,
      position: gpuSpec.position,
      backend: 'gpu',
      controlColdMs: controlCold.incrementalMs,
      candidateColdMs: candidateCold.incrementalMs,
      controlMedianMs,
      candidateMedianMs,
      speedup: controlMedianMs / Math.max(candidateMedianMs, Number.EPSILON),
      samples: sampleCount,
      controlP95Ms: percentile(controlSamples, 0.95),
      candidateP95Ms: percentile(candidateSamples, 0.95),
      controlMadMs: medianAbsoluteDeviation(controlSamples),
      candidateMadMs: medianAbsoluteDeviation(candidateSamples),
      exactMesh: true,
      controlSamples,
      candidateSamples,
      controlValidationMs: controlLast.validationMs,
      candidateValidationMs: candidateLast.validationMs,
    }
    postOutput({ type: 'validation-ab-result', id, output: candidateLast, validation })
  } finally {
    controlLast?.free()
    candidateLast?.free()
    controlEngine.free()
    candidateEngine.free()
  }
}

async function materializeTimed(
  engine: DemoEngine,
  spec: ComputeSpec,
  label: string,
): Promise<{ output: DemoOutput; incrementalMs: number }> {
  const resident = await dispatchResident(engine, spec, spec.position)
  const submitMs = resident.totalMs
  try {
    const output = await engine.materializeResident(resident)
    try {
      assertBenchmarkOutput(output, spec, label)
    } catch (error) {
      output.free()
      throw error
    }
    return {
      output,
      incrementalMs: Math.max(0, output.totalMs - submitMs),
    }
  } finally {
    resident.free()
  }
}

async function materializeRenderTimed(
  engine: DemoEngine,
  spec: ComputeSpec,
  label: string,
): Promise<{ output: DemoOutput; incrementalMs: number }> {
  const resident = await dispatchResident(engine, spec, spec.position)
  const submitMs = resident.totalMs
  try {
    const output = await engine.materializeRenderResident(resident)
    try {
      assertBenchmarkOutput(output, spec, label)
    } catch (error) {
      output.free()
      throw error
    }
    return {
      output,
      incrementalMs: Math.max(0, output.totalMs - submitMs),
    }
  } finally {
    resident.free()
  }
}

async function runLeafTriangleAbTest(
  candidateEngine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'leaf-triangle-ab' }>['spec'],
): Promise<void> {
  const gpuSpec: ComputeSpec = { ...spec, backend: 'gpu', cold: false }
  const sampleCount = leafTriangleSamples(spec.scale)
  const controlEngine = await createEngine(false, false, false, undefined, true)
  let controlLast: DemoOutput | undefined
  let candidateLast: DemoOutput | undefined
  try {
    await resolveFixture(controlEngine, gpuSpec)
    await resolveFixture(candidateEngine, gpuSpec)

    const warmControl = await runColdGpuField(
      controlEngine,
      gpuSpec,
      'Indexed-BVH warmup',
    )
    warmControl.output.free()
    const warmCandidate = await runColdGpuField(
      candidateEngine,
      gpuSpec,
      'Leaf-packed warmup',
    )
    warmCandidate.output.free()

    const controlSamples: number[] = []
    const candidateSamples: number[] = []
    let controlSceneBytes = 0
    let candidateSceneBytes = 0
    for (let sample = 0; sample < sampleCount; sample += 1) {
      const controlFirst = sample % 2 === 0
      for (const mode of controlFirst ? ['control', 'candidate'] : ['candidate', 'control']) {
        if (mode === 'control') {
          controlLast?.free()
          const result = await runColdGpuField(
            controlEngine,
            gpuSpec,
            `Indexed-BVH sample ${sample + 1}`,
          )
          controlLast = result.output
          controlSceneBytes = result.sceneBytes
          controlSamples.push(result.totalMs)
        } else {
          candidateLast?.free()
          const result = await runColdGpuField(
            candidateEngine,
            gpuSpec,
            `Leaf-packed sample ${sample + 1}`,
          )
          candidateLast = result.output
          candidateSceneBytes = result.sceneBytes
          candidateSamples.push(result.totalMs)
        }
      }
    }
    if (!controlLast || !candidateLast) {
      throw new Error('Leaf-triangle A/B produced no measured result')
    }
    assertExactMesh(controlLast, candidateLast)
    const controlMedianMs = median(controlSamples)
    const candidateMedianMs = median(candidateSamples)
    const leafTriangle: LeafTriangleAbMetrics = {
      scale: gpuSpec.scale,
      position: gpuSpec.position,
      backend: 'gpu',
      controlMedianMs,
      candidateMedianMs,
      speedup: controlMedianMs / Math.max(candidateMedianMs, Number.EPSILON),
      samples: sampleCount,
      controlP95Ms: percentile(controlSamples, 0.95),
      candidateP95Ms: percentile(candidateSamples, 0.95),
      controlMadMs: medianAbsoluteDeviation(controlSamples),
      candidateMadMs: medianAbsoluteDeviation(candidateSamples),
      exactMesh: true,
      controlSceneBytes,
      candidateSceneBytes,
      controlSamples,
      candidateSamples,
    }
    postOutput({
      type: 'leaf-triangle-ab-result',
      id,
      output: candidateLast,
      leafTriangle,
    })
  } finally {
    controlLast?.free()
    candidateLast?.free()
    controlEngine.free()
  }
}

async function runColdGpuField(
  engine: DemoEngine,
  spec: ComputeSpec,
  label: string,
): Promise<{ output: DemoOutput; totalMs: number; sceneBytes: number }> {
  engine.clearGpuCache()
  const resident = await dispatchResident(engine, spec, spec.position)
  const totalMs = resident.totalMs
  const sceneBytes = resident.sceneBytes
  try {
    const output = await engine.materializeResident(resident)
    try {
      assertBenchmarkOutput(output, spec, label)
    } catch (error) {
      output.free()
      throw error
    }
    return { output, totalMs, sceneBytes }
  } finally {
    resident.free()
  }
}

function leafTriangleSamples(scale: ComputeSpec['scale']): number {
  if (scale === 'giant') return 2
  if (scale === 'huge') return 3
  return 5
}

async function runPreviewTriangleSoupAbTest(
  candidateEngine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'preview-soup-ab' }>['spec'],
): Promise<void> {
  const gpuSpec: ComputeSpec = { ...spec, backend: 'gpu', cold: false }
  const ticksPerSample = previewSoupTicks(spec.scale)
  const sampleCount = 5
  const controlEngine = await createEngine(false, false, undefined, false, true)
  let controlLast: DemoPreviewSessionOutput | undefined
  let candidateLast: DemoPreviewSessionOutput | undefined
  try {
    await resolveFixture(controlEngine, gpuSpec)
    await resolveFixture(candidateEngine, gpuSpec)
    controlEngine.clearCache()
    candidateEngine.clearCache()

    const warmControl = await previewSession(controlEngine, gpuSpec, ticksPerSample)
    assertPreviewSession(warmControl, 'Welded preview warmup')
    warmControl.free()
    const warmCandidate = await previewSession(candidateEngine, gpuSpec, ticksPerSample)
    assertPreviewSession(warmCandidate, 'Triangle-soup preview warmup')
    warmCandidate.free()

    const controlSamplesMsPerTick: number[] = []
    const candidateSamplesMsPerTick: number[] = []
    for (let sample = 0; sample < sampleCount; sample += 1) {
      const controlFirst = sample % 2 === 0
      for (const mode of controlFirst ? ['control', 'candidate'] : ['candidate', 'control']) {
        if (mode === 'control') {
          controlLast?.free()
          controlLast = await previewSession(controlEngine, gpuSpec, ticksPerSample)
          assertPreviewSession(controlLast, `Welded preview sample ${sample + 1}`)
          controlSamplesMsPerTick.push(controlLast.completedMs / controlLast.ticks)
        } else {
          candidateLast?.free()
          candidateLast = await previewSession(candidateEngine, gpuSpec, ticksPerSample)
          assertPreviewSession(candidateLast, `Triangle-soup preview sample ${sample + 1}`)
          candidateSamplesMsPerTick.push(candidateLast.completedMs / candidateLast.ticks)
        }
      }
    }
    if (!controlLast || !candidateLast) {
      throw new Error('Preview triangle-soup A/B produced no measured result')
    }
    assertExactPreviewGeometry(controlLast, candidateLast)
    const controlMedianMsPerTick = median(controlSamplesMsPerTick)
    const candidateMedianMsPerTick = median(candidateSamplesMsPerTick)
    const soup: PreviewTriangleSoupAbMetrics = {
      scale: gpuSpec.scale,
      position: gpuSpec.position,
      backend: 'gpu',
      ticksPerSample,
      samples: sampleCount,
      controlMedianMsPerTick,
      candidateMedianMsPerTick,
      speedup:
        controlMedianMsPerTick / Math.max(candidateMedianMsPerTick, Number.EPSILON),
      controlP95MsPerTick: percentile(controlSamplesMsPerTick, 0.95),
      candidateP95MsPerTick: percentile(candidateSamplesMsPerTick, 0.95),
      controlMadMsPerTick: medianAbsoluteDeviation(controlSamplesMsPerTick),
      candidateMadMsPerTick: medianAbsoluteDeviation(candidateSamplesMsPerTick),
      exactCanonicalGeometry: true,
      closedManifold: true,
      candidateTriangleSoup: candidateLast.triangleSoup,
      controlRawVertices: controlLast.rawVertices,
      candidateRawVertices: candidateLast.rawVertices,
      outputTriangles: candidateLast.outputTriangles,
      controlSamplesMsPerTick,
      candidateSamplesMsPerTick,
    }
    post({ type: 'preview-soup-ab-result', id, soup })
  } finally {
    controlLast?.free()
    candidateLast?.free()
    controlEngine.free()
  }
}

async function previewSession(
  engine: DemoEngine,
  spec: ComputeSpec,
  ticks: number,
): Promise<DemoPreviewSessionOutput> {
  const resolved = await resolveFixture(engine, spec)
  const [x, y, z] = resolved.position
  return engine.previewSession(resolved.scale, resolved.operation, x, y, z, ticks)
}

function previewSoupTicks(scale: ComputeSpec['scale']): number {
  if (scale === 'giant') return 5
  if (scale === 'huge') return 20
  return 100
}

function assertPreviewSession(output: DemoPreviewSessionOutput, label: string): void {
  if (output.capacityOverflow) throw new Error(`${label} overflowed render capacity`)
  if (!output.closedManifold) throw new Error(`${label} produced open topology`)
  if (output.outputTriangles === 0) throw new Error(`${label} produced an empty preview`)
}

function assertExactPreviewGeometry(
  control: DemoPreviewSessionOutput,
  candidate: DemoPreviewSessionOutput,
): void {
  if (control.outputTriangles !== candidate.outputTriangles) {
    throw new Error('Preview triangle-soup A/B changed the triangle count')
  }
  assertExactArray(control.positions(), candidate.positions(), 'preview positions')
  const controlTriangles = canonicalOrientedTriangles(control.indices())
  const candidateTriangles = canonicalOrientedTriangles(candidate.indices())
  if (controlTriangles.length !== candidateTriangles.length) {
    throw new Error('Preview triangle-soup A/B changed canonical triangle count')
  }
  for (let index = 0; index < controlTriangles.length; index += 1) {
    if (controlTriangles[index] !== candidateTriangles[index]) {
      throw new Error(`Preview triangle-soup A/B changed canonical triangle ${index}`)
    }
  }
}

function canonicalOrientedTriangles(indices: Uint32Array): BigUint64Array {
  const triangles = new BigUint64Array(indices.length / 3)
  for (let index = 0; index < indices.length; index += 3) {
    const a = indices[index]
    const b = indices[index + 1]
    const c = indices[index + 2]
    if (a >= 2 ** 21 || b >= 2 ** 21 || c >= 2 ** 21) {
      throw new Error('Preview canonical triangle key exceeded its exact 21-bit vertex lanes')
    }
    let first: number
    let second: number
    let third: number
    if (a <= b && a <= c) [first, second, third] = [a, b, c]
    else if (b <= a && b <= c) [first, second, third] = [b, c, a]
    else [first, second, third] = [c, a, b]
    triangles[index / 3] =
      BigInt(first) | (BigInt(second) << 21n) | (BigInt(third) << 42n)
  }
  triangles.sort()
  return triangles
}

function assertExactMesh(control: DemoOutput, candidate: DemoOutput): void {
  if (
    control.outputTriangles !== candidate.outputTriangles ||
    !Object.is(control.outputVolume, candidate.outputVolume)
  ) {
    throw new Error('Extraction A/B changed output triangle count or volume')
  }
  const controlPositions = control.positions()
  const candidatePositions = candidate.positions()
  const controlIndices = control.indices()
  const candidateIndices = candidate.indices()
  assertExactArray(controlPositions, candidatePositions, 'positions')
  assertExactArray(controlIndices, candidateIndices, 'indices')
}

function assertRenderMeshQuality(control: DemoOutput, candidate: DemoOutput): void {
  if (control.outputTriangles !== candidate.outputTriangles) {
    throw new Error('GPU mesh readback changed the output triangle count')
  }
  const relativeVolumeError =
    Math.abs(control.outputVolume - candidate.outputVolume) /
    Math.max(Math.abs(control.outputVolume), Number.EPSILON)
  if (relativeVolumeError >= 1e-5) {
    throw new Error(`GPU mesh readback changed volume by ${relativeVolumeError}`)
  }
}

function assertExactArray(
  control: Float32Array | Uint32Array,
  candidate: Float32Array | Uint32Array,
  label: string,
): void {
  if (control.length !== candidate.length) {
    throw new Error(`Extraction A/B changed ${label} length`)
  }
  for (let index = 0; index < control.length; index += 1) {
    if (!Object.is(control[index], candidate[index])) {
      throw new Error(`Extraction A/B changed ${label}[${index}]`)
    }
  }
}

async function runResidentAbTest(
  engine: DemoEngine,
  id: number,
  spec: Extract<WorkerCommand, { type: 'resident-ab' }>['spec'],
): Promise<void> {
  const baselineSamples = residentBaselineSamples(spec.scale)
  const warmTicks = residentWarmTicks(spec.scale)

  engine.clearCache()
  const fullCold = await compute(engine, spec)
  const fullColdMs = fullCold.totalMs
  try {
    assertBenchmarkOutput(fullCold, spec, 'Resident A/B full cold sample')
  } finally {
    fullCold.free()
  }

  const fullWarmSamples: number[] = []
  for (let sample = 0; sample < baselineSamples; sample += 1) {
    const output = await compute(engine, spec)
    try {
      assertBenchmarkOutput(output, spec, `Resident A/B full warm sample ${sample + 1}`)
      fullWarmSamples.push(output.totalMs)
    } finally {
      output.free()
    }
  }
  const fullWarmMedianMs = median(fullWarmSamples)

  engine.clearCache()
  const sessionStarted = performance.now()
  const cold = await dispatchResident(engine, spec, spec.position)
  const coldSubmitMs = cold.totalMs
  cold.free()

  const submitSamples: number[] = []
  let latest: DemoResidentField | undefined
  let latestPosition = spec.position
  try {
    for (let tick = 1; tick <= warmTicks; tick += 1) {
      latestPosition = residentPosition(spec.position, tick, warmTicks)
      const next = await dispatchResident(engine, spec, latestPosition)
      submitSamples.push(next.totalMs)
      latest?.free()
      latest = next
    }
    if (!latest) throw new Error('Resident A/B test produced no retained field')

    const latestSubmitMs = latest.totalMs
    const scratchEntries = latest.scratchEntries
    const output = await engine.materializeResident(latest)
    const completedSessionMs = performance.now() - sessionStarted
    try {
      assertBenchmarkOutput(
        output,
        { ...spec, position: latestPosition },
        'Resident A/B final materialization',
      )
      const projectedMaterializeEveryTickMs = fullColdMs + fullWarmMedianMs * warmTicks
      const metrics: ResidentSessionMetrics = {
        warmTicks,
        totalTicks: warmTicks + 1,
        fullColdMs,
        fullWarmMedianMs,
        coldSubmitMs,
        submitMedianMs: median(submitSamples),
        submitP95Ms: percentile(submitSamples, 0.95),
        submitMadMs: medianAbsoluteDeviation(submitSamples),
        completedSessionMs,
        amortizedMsPerTick: completedSessionMs / (warmTicks + 1),
        projectedMaterializeEveryTickMs,
        speedup:
          projectedMaterializeEveryTickMs /
          Math.max(completedSessionMs, Number.EPSILON),
        finalMaterializationMs: Math.max(0, output.totalMs - latestSubmitMs),
        baselineSamples,
        scratchEntries,
        finalPosition: latestPosition,
        finalOutputTriangles: output.outputTriangles,
        finalOutputVolume: output.outputVolume,
        finalOutputClosedManifold: output.closedManifold,
        fullWarmSamples,
        submitSamples,
      }
      postOutput({ type: 'resident-ab-result', id, output, resident: metrics })
    } finally {
      output.free()
    }
  } finally {
    latest?.free()
  }
}

function residentBaselineSamples(scale: ComputeSpec['scale']): number {
  if (scale === 'giant') return 1
  if (scale === 'huge') return 3
  return 5
}

function residentWarmTicks(scale: ComputeSpec['scale']): number {
  if (scale === 'giant') return 10
  if (scale === 'huge') return 100
  return 1_000
}

function residentPosition(
  origin: ComputeSpec['position'],
  tick: number,
  warmTicks: number,
): ComputeSpec['position'] {
  const phase = (Math.PI * 2 * tick) / (warmTicks + 1)
  return [
    origin[0] + Math.sin(phase) * 0.08,
    origin[1] + (Math.cos(phase) - 1) * 0.04,
    origin[2] + Math.sin(phase * 2) * 0.03,
  ]
}

function assertBenchmarkOutput(
  output: DemoOutput,
  spec: Extract<WorkerCommand, { type: 'ab' }>['spec'],
  label: string,
): void {
  const position = spec.position.map((value) => value.toFixed(3)).join(', ')
  if (spec.operation !== 'intersection' && output.outputTriangles === 0) {
    throw new Error(`${label} produced an empty output at Mesh B [${position}]`)
  }
  if (output.outputTriangles > 0 && !output.closedManifold) {
    throw new Error(`${label} produced open topology at Mesh B [${position}]`)
  }
  const proceduralDifference =
    spec.operation === 'difference' &&
    ['small', 'medium', 'huge', 'giant'].includes(spec.scale)
  if (
    proceduralDifference &&
    (!Number.isFinite(output.outputVolume) ||
      output.outputVolume < 2.25 ||
      output.outputVolume > 2.85)
  ) {
    throw new Error(
      `${label} produced implausible procedural volume ${output.outputVolume.toFixed(6)} ` +
      `at Mesh B [${position}]`,
    )
  }
}

function isMeshResourceCommand(command: WorkerCommand): command is MeshResourceCommand {
  return command.type.startsWith('mesh-resource-')
}

async function handleMeshResourceCommand(command: MeshResourceCommand): Promise<void> {
  assertRequestId(command.requestId)
  if (command.type === 'mesh-resource-create') {
    const wasm = await loadWasmModule()
    const metrics = meshResourceBufferMetrics(command.buffers)
    const estimatedRetainedBytes = checkedByteMetric(
      wasm.MeshResource.estimateRetainedBytes(
        metrics.vertexCount,
        metrics.triangleCount,
        metrics.channelMask,
      ),
      'estimated mesh resource retained bytes',
    )
    const estimatedPeakWorkspaceBytes = checkedByteMetric(
      wasm.MeshResource.estimateCreatePeakWorkspaceBytes(
        metrics.vertexCount,
        metrics.triangleCount,
        metrics.channelMask,
      ),
      'estimated mesh resource peak workspace bytes',
    )
    meshResourceBudget.preflight(estimatedRetainedBytes, estimatedPeakWorkspaceBytes)
    const { buffers } = command
    const mesh = new wasm.MeshResource(
      buffers.positions,
      buffers.indices,
      buffers.normals,
      buffers.tangents,
      buffers.texCoords0,
      buffers.colors0,
      buffers.triangleMaterials,
    )
    retainNewMeshResource(
      mesh,
      command.requestId,
      'mesh-resource-created',
      undefined,
      estimatedPeakWorkspaceBytes,
    )
    return
  }
  if (command.type === 'mesh-resource-drop') {
    const retained = requireMeshResource(command.resourceId)
    meshResources.delete(command.resourceId)
    retained.mesh.free()
    meshResourceBudget.release(retained.retainedBytes)
    postMeshResource({
      type: 'mesh-resource-dropped',
      requestId: command.requestId,
      resourceId: command.resourceId,
      registryRetainedBytes: meshResourceBudget.retainedBytes,
      registryBudgetBytes: meshResourceBudget.limitBytes,
    })
    return
  }
  if (command.type === 'mesh-resource-download') {
    const retained = requireMeshResource(command.resourceId)
    meshResourceBudget.preflight(0, retained.retainedBytes)
    const result = retained.mesh.download()
    try {
      const buffers: MeshResourceBuffers = {
        positions: result.takePositions(),
        indices: result.takeIndices(),
        normals: result.takeNormals(),
        tangents: result.takeTangents(),
        texCoords0: result.takeTexCoords0(),
        colors0: result.takeColors0(),
        triangleMaterials: result.takeTriangleMaterials(),
      }
      const event: MeshResourceEvent = {
        type: 'mesh-resource-downloaded',
        requestId: command.requestId,
        resourceId: command.resourceId,
        vertexCount: retained.mesh.vertexCount,
        triangleCount: retained.mesh.triangleCount,
        channelMask: result.channelMask,
        buffers,
      }
      postMeshResource(event, meshResourceTransferBuffers(buffers))
    } finally {
      result.free()
    }
    return
  }
  if (command.type === 'mesh-resource-transform') {
    const source = requireMeshResource(command.resourceId)
    assertMeshResourceTransform(command.transform)
    meshResourceBudget.preflight(source.retainedBytes, source.retainedBytes)
    const transformed = source.mesh.transformed(command.transform)
    retainNewMeshResource(
      transformed,
      command.requestId,
      'mesh-resource-transformed',
      command.resourceId,
      source.retainedBytes,
    )
  }
}

function retainNewMeshResource(
  mesh: WasmMeshResource,
  requestId: number,
  eventType: 'mesh-resource-created' | 'mesh-resource-transformed',
  sourceResourceId: MeshResourceId | undefined,
  estimatedPeakWorkspaceBytes: number,
): void {
  let resourceId: MeshResourceId | undefined
  let budgetReserved = false
  let retainedBytes = 0
  try {
    retainedBytes = checkedByteMetric(mesh.retainedBytes, 'mesh resource retained bytes')
    const peakWorkspaceBytes = checkedByteMetric(
      mesh.peakWorkspaceBytes,
      'mesh resource peak workspace bytes',
    )
    meshResourceBudget.preflight(retainedBytes, peakWorkspaceBytes)
    meshResourceBudget.reserve(retainedBytes)
    budgetReserved = true
    resourceId = allocateMeshResourceId()
    meshResources.set(resourceId, { mesh, retainedBytes })
    const common = {
      requestId,
      resourceId,
      vertexCount: mesh.vertexCount,
      triangleCount: mesh.triangleCount,
      channelMask: mesh.channelMask,
      retainedBytes,
      peakWorkspaceBytes: Math.max(peakWorkspaceBytes, estimatedPeakWorkspaceBytes),
      registryRetainedBytes: meshResourceBudget.retainedBytes,
      registryBudgetBytes: meshResourceBudget.limitBytes,
    }
    if (eventType === 'mesh-resource-created') {
      postMeshResource({ type: eventType, ...common })
    } else {
      if (sourceResourceId === undefined) {
        throw new Error('transformed mesh resource is missing its source resource ID')
      }
      postMeshResource({ type: eventType, sourceResourceId, ...common })
    }
  } catch (error) {
    if (resourceId !== undefined) meshResources.delete(resourceId)
    if (budgetReserved) meshResourceBudget.release(retainedBytes)
    mesh.free()
    throw error
  }
}

function allocateMeshResourceId(): MeshResourceId {
  if (nextMeshResourceId > Number.MAX_SAFE_INTEGER) {
    throw new MeshResourceProtocolError(
      'resource-limit',
      'protocol',
      'mesh resource ID space exhausted',
      'mesh resource IDs',
      nextMeshResourceId,
      Number.MAX_SAFE_INTEGER,
    )
  }
  return nextMeshResourceId++ as MeshResourceId
}

function requireMeshResource(resourceId: MeshResourceId): RetainedMeshResource {
  if (!Number.isSafeInteger(resourceId) || resourceId <= 0) {
    throw new MeshResourceProtocolError(
      'invalid-resource',
      'protocol',
      'mesh resource ID must be a positive safe integer',
    )
  }
  const resource = meshResources.get(resourceId)
  if (!resource) {
    throw new MeshResourceProtocolError(
      'invalid-resource',
      'protocol',
      `mesh resource ${resourceId} does not exist`,
    )
  }
  return resource
}

function meshResourceBufferMetrics(buffers: MeshResourceBuffers): {
  vertexCount: number
  triangleCount: number
  channelMask: number
  transferBytes: number
} {
  if (!buffers || typeof buffers !== 'object') {
    throw new TypeError('mesh resource buffers must be an object')
  }
  assertFloat32Array(buffers.positions, 'mesh resource positions')
  assertUint32Array(buffers.indices, 'mesh resource indices')
  assertFloat32Array(buffers.normals, 'mesh resource normals')
  assertFloat32Array(buffers.tangents, 'mesh resource tangents')
  assertFloat32Array(buffers.texCoords0, 'mesh resource UV0')
  assertFloat32Array(buffers.colors0, 'mesh resource colors')
  assertUint32Array(buffers.triangleMaterials, 'mesh resource triangle materials')
  if (buffers.positions.length % 3 !== 0) {
    throw new TypeError('mesh resource positions must contain xyz triples')
  }
  if (buffers.indices.length % 3 !== 0) {
    throw new TypeError('mesh resource indices must contain triangle triples')
  }
  const vertexCount = buffers.positions.length / 3
  const triangleCount = buffers.indices.length / 3
  assertOptionalMeshChannelLength(buffers.normals, vertexCount, 3, 'normals')
  assertOptionalMeshChannelLength(buffers.tangents, vertexCount, 4, 'tangents')
  assertOptionalMeshChannelLength(buffers.texCoords0, vertexCount, 2, 'UV0')
  assertOptionalMeshChannelLength(buffers.colors0, vertexCount, 4, 'colors')
  assertOptionalMeshChannelLength(
    buffers.triangleMaterials,
    triangleCount,
    1,
    'triangle materials',
  )
  const channelMask = (buffers.normals.length > 0 ? 1 << 0 : 0)
    | (buffers.tangents.length > 0 ? 1 << 1 : 0)
    | (buffers.texCoords0.length > 0 ? 1 << 2 : 0)
    | (buffers.colors0.length > 0 ? 1 << 3 : 0)
    | (buffers.triangleMaterials.length > 0 ? 1 << 4 : 0)
  const transferBytes = Object.values(buffers).reduce(
    (total, buffer) => total + buffer.byteLength,
    0,
  )
  checkedByteMetric(transferBytes, 'mesh resource transfer bytes')
  return { vertexCount, triangleCount, channelMask, transferBytes }
}

function assertOptionalMeshChannelLength(
  values: Float32Array | Uint32Array,
  itemCount: number,
  stride: number,
  label: string,
): void {
  const expected = itemCount * stride
  if (values.length !== 0 && values.length !== expected) {
    throw new TypeError(
      `mesh resource ${label} contains ${values.length} values; expected zero or ${expected}`,
    )
  }
}

function assertMeshResourceTransform(value: unknown): asserts value is Float32Array {
  assertFloat32Array(value, 'mesh resource transform')
  if (value.length !== 16) {
    throw new TypeError('mesh resource transform must contain 16 column-major values')
  }
  if (value.some((component) => !Number.isFinite(component))) {
    throw new TypeError('mesh resource transform must be finite')
  }
}

class MeshResourceProtocolError extends Error {
  readonly code: MeshResourceErrorCode
  readonly stage: MeshResourceErrorDetails['stage']
  readonly resource?: string
  readonly required?: number
  readonly limit?: number
  readonly sourceIndex?: number

  constructor(
    code: MeshResourceErrorCode,
    stage: MeshResourceErrorDetails['stage'],
    message: string,
    resource?: string,
    required?: number,
    limit?: number,
    sourceIndex?: number,
  ) {
    super(message)
    this.name = 'MeshResourceProtocolError'
    this.code = code
    this.stage = stage
    this.resource = resource
    this.required = required
    this.limit = limit
    this.sourceIndex = sourceIndex
  }
}

function meshResourceErrorDetails(
  error: unknown,
  command: MeshResourceCommand,
): MeshResourceErrorDetails {
  const stage = meshResourceCommandStage(command)
  if (error instanceof MeshResourceProtocolError) {
    return {
      code: error.code,
      message: error.message,
      stage: error.stage === 'protocol' ? stage : error.stage,
      resource: error.resource,
      required: error.required,
      limit: error.limit,
      sourceIndex: error.sourceIndex,
    }
  }
  if (error instanceof MeshResourceBudgetError) {
    return {
      code: error.code,
      message: error.message,
      stage,
      resource: error.resource,
      required: error.required,
      limit: error.limit,
    }
  }
  const message = messageText(error)
  const sourceIndexMatch = /(?:vertex|index) (\d+)/i.exec(message)
  if (error instanceof TypeError) {
    return {
      code: 'invalid-request',
      message,
      stage,
      sourceIndex: sourceIndexMatch ? Number(sourceIndexMatch[1]) : undefined,
    }
  }
  const resourceFailure = /(?:allocation failed|maximum|requires? \d+|needs? \d+)/i.test(message)
  return {
    code: resourceFailure
      ? 'resource-limit'
      : stage === 'create' || stage === 'transform'
        ? 'mesh-validation-failed'
        : 'internal-error',
    message,
    stage,
    sourceIndex: sourceIndexMatch ? Number(sourceIndexMatch[1]) : undefined,
  }
}

function meshResourceCommandStage(
  command: MeshResourceCommand,
): MeshResourceErrorDetails['stage'] {
  switch (command.type) {
    case 'mesh-resource-create': return 'create'
    case 'mesh-resource-drop': return 'drop'
    case 'mesh-resource-download': return 'download'
    case 'mesh-resource-transform': return 'transform'
  }
}

function meshResourceTransferBuffers(buffers: MeshResourceBuffers): ArrayBuffer[] {
  return [...new Set(Object.values(buffers)
    .filter((value) => value.byteLength > 0)
    .map((value) => value.buffer))]
}

function postMeshResource(event: MeshResourceEvent, transfer: Transferable[] = []): void {
  scope.postMessage(event, transfer)
}

function isMeshQueryCommand(command: WorkerCommand): command is MeshQueryCommand {
  return command.type.startsWith('mesh-query-')
}

async function handleMeshQueryCommand(command: MeshQueryCommand): Promise<void> {
  assertRequestId(command.requestId)
  if (command.type === 'mesh-query-create') {
    const wasm = await loadWasmModule()
    assertFloat32Array(command.positions, 'mesh query positions')
    assertUint32Array(command.indices, 'mesh query indices')
    const strategy = assertBuildStrategy(command.strategy)
    const { vertexCount, triangleCount } = meshQueryElementCounts(
      command.positions,
      command.indices,
    )
    const estimatedRetainedBytes = checkedByteMetric(
      wasm.MeshQuery.estimateRetainedBytes(vertexCount, triangleCount, strategy),
      'estimated MeshQuery retained bytes',
    )
    meshQueryBudget.preflight(estimatedRetainedBytes)
    const query = strategy === 'trace-optimized'
      ? new wasm.MeshQuery(command.positions, command.indices)
      : wasm.MeshQuery.withBuildStrategy(command.positions, command.indices, strategy)
    let resourceId: MeshQueryResourceId | undefined
    let budgetReserved = false
    try {
      const sourceBytes = checkedByteMetric(query.sourceBytes, 'MeshQuery source bytes')
      const retainedBytes = checkedByteMetric(
        query.retainedBytes,
        'MeshQuery retained bytes',
      )
      meshQueryBudget.reserve(retainedBytes)
      budgetReserved = true
      resourceId = allocateMeshQueryResourceId()
      meshQueries.set(resourceId, { query, retainedBytes })
      postQuery({
        type: 'mesh-query-created',
        requestId: command.requestId,
        resourceId,
        accelerationBytes: checkedByteMetric(
          query.accelerationBytes,
          'MeshQuery acceleration bytes',
        ),
        sourceBytes,
        retainedBytes,
        estimatedRetainedBytes: checkedByteMetric(
          query.estimatedRetainedBytes,
          'estimated MeshQuery retained bytes',
        ),
        buildStrategy: assertBuildStrategy(query.buildStrategy),
        registryRetainedBytes: meshQueryBudget.retainedBytes,
        registryBudgetBytes: meshQueryBudget.limitBytes,
      })
    } catch (error) {
      if (resourceId !== undefined) meshQueries.delete(resourceId)
      if (budgetReserved) meshQueryBudget.release(query.retainedBytes)
      query.free()
      throw error
    }
    return
  }
  if (command.type === 'mesh-query-drop') {
    const retained = requireMeshQuery(command.resourceId)
    meshQueries.delete(command.resourceId)
    retained.query.free()
    meshQueryBudget.release(retained.retainedBytes)
    postQuery({
      type: 'mesh-query-dropped',
      requestId: command.requestId,
      resourceId: command.resourceId,
      registryRetainedBytes: meshQueryBudget.retainedBytes,
      registryBudgetBytes: meshQueryBudget.limitBytes,
    })
    return
  }

  const { query } = requireMeshQuery(command.resourceId)
  switch (command.type) {
    case 'mesh-query-closest-points':
      assertFloat32Array(command.points, 'mesh query points')
      postClosestPoints(command.requestId, query.closestPoints(command.points))
      return
    case 'mesh-query-closest-points-transformed':
      assertTransform(command.transform)
      assertFloat32Array(command.points, 'mesh query points')
      postClosestPoints(
        command.requestId,
        query.closestPointsTransformed(command.transform, command.points),
      )
      return
    case 'mesh-query-signed-distances':
      assertFloat32Array(command.points, 'mesh query points')
      postFloatValues(
        'mesh-query-signed-distances-result',
        command.requestId,
        query.signedDistances(command.points, wasmFillRule(command.fillRule)),
      )
      return
    case 'mesh-query-signed-distances-transformed':
      assertTransform(command.transform)
      assertFloat32Array(command.points, 'mesh query points')
      postFloatValues(
        'mesh-query-signed-distances-result',
        command.requestId,
        query.signedDistancesTransformed(
          command.transform,
          command.points,
          wasmFillRule(command.fillRule),
        ),
      )
      return
    case 'mesh-query-contains-points':
      assertFloat32Array(command.points, 'mesh query points')
      postByteValues(
        'mesh-query-contains-points-result',
        command.requestId,
        query.containsPoints(command.points, wasmFillRule(command.fillRule)),
      )
      return
    case 'mesh-query-contains-points-transformed':
      assertTransform(command.transform)
      assertFloat32Array(command.points, 'mesh query points')
      postByteValues(
        'mesh-query-contains-points-result',
        command.requestId,
        query.containsPointsTransformed(
          command.transform,
          command.points,
          wasmFillRule(command.fillRule),
        ),
      )
      return
    case 'mesh-query-classify-points':
      assertFloat32Array(command.points, 'mesh query points')
      assertFiniteNumber(command.surfaceTolerance, 'mesh query surface tolerance')
      postByteValues(
        'mesh-query-classify-points-result',
        command.requestId,
        query.classifyPoints(
          command.points,
          wasmFillRule(command.fillRule),
          command.surfaceTolerance,
        ),
      )
      return
    case 'mesh-query-classify-points-transformed':
      assertTransform(command.transform)
      assertFloat32Array(command.points, 'mesh query points')
      assertFiniteNumber(command.surfaceTolerance, 'mesh query surface tolerance')
      postByteValues(
        'mesh-query-classify-points-result',
        command.requestId,
        query.classifyPointsTransformed(
          command.transform,
          command.points,
          wasmFillRule(command.fillRule),
          command.surfaceTolerance,
        ),
      )
      return
    case 'mesh-query-raycast-batch':
      assertFloat32Array(command.rays, 'mesh query rays')
      assertBoolean(command.allHits, 'mesh query allHits')
      postRaycastBatch(command.requestId, query.raycastBatch(command.rays, command.allHits))
      return
    case 'mesh-query-raycast-batch-transformed': {
      assertTransform(command.transform)
      assertFloat32Array(command.rays, 'mesh query rays')
      assertBoolean(command.allHits, 'mesh query allHits')
      postRaycastBatch(
        command.requestId,
        query.raycastBatchTransformed(
          command.transform,
          command.rays,
          command.allHits,
        ),
      )
      return
    }
  }
}

function allocateMeshQueryResourceId(): MeshQueryResourceId {
  if (nextMeshQueryResourceId > Number.MAX_SAFE_INTEGER) {
    throw new Error('MeshQuery worker resource ID space exhausted')
  }
  return nextMeshQueryResourceId++ as MeshQueryResourceId
}

function requireMeshQuery(resourceId: MeshQueryResourceId): RetainedMeshQuery {
  if (!Number.isSafeInteger(resourceId) || resourceId <= 0) {
    throw new Error('MeshQuery resource ID must be a positive safe integer')
  }
  const query = meshQueries.get(resourceId)
  if (!query) throw new Error(`MeshQuery resource ${resourceId} does not exist`)
  return query
}

function meshQueryElementCounts(
  positions: Float32Array,
  indices: Uint32Array,
): { vertexCount: number; triangleCount: number } {
  if (positions.length % 3 !== 0) {
    throw new TypeError('mesh query positions must contain xyz triples')
  }
  if (indices.length % 3 !== 0) {
    throw new TypeError('mesh query indices must contain triangle triples')
  }
  return { vertexCount: positions.length / 3, triangleCount: indices.length / 3 }
}

function checkedByteMetric(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer`)
  }
  return value
}

function assertFloat32Array(value: unknown, label: string): asserts value is Float32Array {
  if (!(value instanceof Float32Array)) throw new TypeError(`${label} must be a Float32Array`)
}

function assertUint32Array(value: unknown, label: string): asserts value is Uint32Array {
  if (!(value instanceof Uint32Array)) throw new TypeError(`${label} must be a Uint32Array`)
}

function assertTransform(value: unknown): asserts value is Float32Array {
  assertFloat32Array(value, 'mesh query transform')
  if (value.length !== 16) {
    throw new TypeError('mesh query transform must contain 16 column-major values')
  }
}

function assertBuildStrategy(value: unknown): MeshQueryBuildStrategy {
  if (value !== 'trace-optimized' && value !== 'fast-build') {
    throw new TypeError('mesh query strategy must be trace-optimized or fast-build')
  }
  return value
}

function assertRequestId(value: unknown): asserts value is number {
  if (!Number.isSafeInteger(value) || (value as number) <= 0) {
    throw new TypeError('MeshQuery request ID must be a positive safe integer')
  }
}

function assertBoolean(value: unknown, label: string): asserts value is boolean {
  if (typeof value !== 'boolean') throw new TypeError(`${label} must be a boolean`)
}

function assertFiniteNumber(value: unknown, label: string): asserts value is number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new TypeError(`${label} must be a finite number`)
  }
}

function wasmFillRule(fillRule: MeshQueryFillRule): WasmMeshQueryFillRule {
  switch (fillRule) {
    case 'even-odd': return 0
    case 'non-zero': return 1
    case 'oriented-sheet': return 2
    default: throw new TypeError('invalid MeshQuery fill rule')
  }
}

function postClosestPoints(
  requestId: number,
  result: ReturnType<MeshQuery['closestPoints']>,
): void {
  try {
    const event: MeshQueryEvent & MeshQueryClosestPointsResult = {
      type: 'mesh-query-closest-points-result',
      requestId,
      pointCount: result.pointCount,
      positions: result.takePositions(),
      geometricNormals: result.takeGeometricNormals(),
      distances: result.takeDistances(),
      triangleIds: result.takeTriangleIds(),
      barycentrics: result.takeBarycentrics(),
    }
    postQuery(event, resultBuffers(event))
  } finally {
    result.free()
  }
}

function postFloatValues(
  type: 'mesh-query-signed-distances-result',
  requestId: number,
  values: Float32Array,
): void {
  postQuery({ type, requestId, values }, [values.buffer])
}

function postByteValues(
  type: 'mesh-query-contains-points-result' | 'mesh-query-classify-points-result',
  requestId: number,
  values: Uint8Array,
): void {
  postQuery({ type, requestId, values } as MeshQueryEvent, [values.buffer])
}

function postRaycastBatch(requestId: number, result: RaycastBatchHits): void {
  try {
    const event: MeshQueryEvent & MeshQueryRaycastBatchResult = {
      type: 'mesh-query-raycast-batch-result',
      requestId,
      rayCount: result.rayCount,
      hitCount: result.hitCount,
      offsets: result.takeOffsets(),
      triangleIds: result.takeTriangleIds(),
      distances: result.takeDistances(),
      frontFaces: result.takeFrontFaces(),
      positions: result.takePositions(),
      barycentrics: result.takeBarycentrics(),
      geometricNormals: result.takeGeometricNormals(),
    }
    postQuery(event, resultBuffers(event))
  } finally {
    result.free()
  }
}

function resultBuffers(
  result: MeshQueryClosestPointsResult | MeshQueryRaycastBatchResult,
): ArrayBuffer[] {
  return [...new Set(Object.values(result)
    .filter((value): value is ArrayBufferView<ArrayBuffer> => ArrayBuffer.isView(value))
    .map((value) => value.buffer))]
}

function postQuery(event: MeshQueryEvent, transfer: Transferable[] = []): void {
  scope.postMessage(event, transfer)
}

async function runVisualPreview(engine: DemoEngine, id: number, spec: ComputeSpec): Promise<void> {
  const resolved = await resolveFixture(engine, spec)
  post({
    type: 'visual-preview-result',
    id,
    animationFrame: spec.animationFrame,
    ...(await renderVisualFrame(engine, resolved, resolved.position)),
  })
}

async function runVisualPreviewBench(
  engine: DemoEngine,
  id: number,
  spec: ComputeSpec,
): Promise<void> {
  const sampleCount = 30
  const resolved = await resolveFixture(engine, spec)
  await renderVisualFrame(engine, resolved, resolved.position)

  const samplesMs: number[] = []
  const submitSamplesMs: number[] = []
  const finalPosition = residentPosition(spec.position, sampleCount, sampleCount)
  for (let sample = 0; sample < sampleCount; sample += 1) {
    const position = residentPosition(spec.position, sample + 1, sampleCount)
    const output = await renderVisualFrame(engine, resolved, position)
    samplesMs.push(output.totalMs)
    submitSamplesMs.push(output.submitMs)
  }
  post({
    type: 'visual-preview-bench-result',
    id,
    bench: {
      samples: sampleCount,
      medianMs: median(samplesMs),
      p95Ms: percentile(samplesMs, 0.95),
      p99Ms: percentile(samplesMs, 0.99),
      madMs: medianAbsoluteDeviation(samplesMs),
      submitMedianMs: median(submitSamplesMs),
      samplesMs,
      finalPosition,
      exactSurfaceFallback: usesExactVisualFallback(resolved.scale),
    },
  })
}

function usesExactVisualFallback(scale: string): boolean {
  // The seven-part T. rex scan is open, so a finite image-space winding cannot
  // define a reliable solid. Keep its visual lane GPU-resident, but use the
  // exact triangle-surface renderer rather than showing invalid raster CSG.
  return scale === 'tyrannosaurus'
}

async function renderVisualFrame(
  engine: DemoEngine,
  resolved: ComputeSpec,
  position: ComputeSpec['position'],
): Promise<Omit<VisualGpuPreviewMetrics, 'animationFrame'>> {
  if (usesExactVisualFallback(resolved.scale)) {
    const output: DemoPreviewOutput = await engine.renderPreview(
      resolved.scale,
      resolved.operation,
      ...position,
    )
    try {
      return {
        inputTriangles: output.inputTriangles,
        totalMs: output.totalMs,
        submitMs: output.renderSubmitMs,
        depthLayersPerOperand: 0,
        viewConvexOnly: false,
        exactSurfaceFallback: true,
        outputTriangles: output.outputTriangles,
        outputVolume: output.outputVolume,
        closedManifold: output.closedManifold,
        topologyValidated: output.topologyValidated,
      }
    } finally {
      output.free()
    }
  }

  const output: DemoVisualPreviewOutput = await engine.renderVisualPreview(
    resolved.scale,
    resolved.operation,
    ...position,
  )
  try {
    return {
      inputTriangles: output.inputTriangles,
      totalMs: output.totalMs,
      submitMs: output.submitMs,
      depthLayersPerOperand: output.depthLayersPerOperand,
      viewConvexOnly: output.viewConvexOnly,
      exactSurfaceFallback: false,
    }
  } finally {
    output.free()
  }
}

type OutputEnvelope =
  | { type: 'result'; id: number; output: DemoOutput; animationFrame?: number }
  | {
      type: 'ab-result'
      id: number
      output: DemoOutput
      finalPosition: ComputeSpec['position']
      inputPreparationMs: number
      oneShotMs: number
      sampleCount: number
      cachedSamples: number[]
      movingSamples: number[]
      cachedResultHits: number
      movingResultHits: number
    }
  | {
      type: 'resident-ab-result'
      id: number
      output: DemoOutput
      resident: ResidentSessionMetrics
    }
  | {
      type: 'mapped-ab-result'
      id: number
      output: DemoOutput
      mapped: Extract<WorkerEvent, { type: 'mapped-ab-result' }>['mapped']
    }
  | {
      type: 'compact-ab-result'
      id: number
      output: DemoOutput
      compact: Extract<WorkerEvent, { type: 'compact-ab-result' }>['compact']
    }
  | {
      type: 'render-readback-ab-result'
      id: number
      output: DemoOutput
      renderReadback: Extract<WorkerEvent, { type: 'render-readback-ab-result' }>['renderReadback']
    }
  | {
      type: 'validation-ab-result'
      id: number
      output: DemoOutput
      validation: Extract<WorkerEvent, { type: 'validation-ab-result' }>['validation']
    }
  | {
      type: 'leaf-triangle-ab-result'
      id: number
      output: DemoOutput
      leafTriangle: Extract<WorkerEvent, { type: 'leaf-triangle-ab-result' }>['leafTriangle']
    }

function postOutput(envelope: OutputEnvelope): void {
  const { output } = envelope
  const common = {
    id: envelope.id,
    animationFrame: envelope.type === 'result' ? envelope.animationFrame : undefined,
    inputTriangles: output.inputTriangles,
    outputTriangles: output.outputTriangles,
    outputVolume: output.outputVolume,
    totalMs: output.totalMs,
    kernelMs: output.kernelMs,
    readbackMs: output.readbackMs,
    extractionMs: output.extractionMs,
    validationMs: output.validationMs,
    sceneCacheHit: output.sceneCacheHit,
    poseCacheHit: output.poseCacheHit,
    materializedResultHit: output.materializedResultHit,
    fieldCacheHit: output.fieldCacheHit,
    scratchCacheHit: output.scratchCacheHit,
    closedManifold: output.closedManifold,
    boundaryEdges: output.boundaryEdges,
    nonManifoldEdges: output.nonManifoldEdges,
    orientationConflicts: output.orientationConflicts,
    readbackPath: output.readbackPath,
    activeSurfaceCells: output.activeSurfaceCells,
    surfaceCapacity: output.surfaceCapacity,
    copiedBytes: output.copiedBytes,
  }
  let event: WorkerEvent
  if (envelope.type === 'ab-result') {
    event = {
          type: 'ab-result',
          ...common,
          ab: {
            protocol: 'exact-repeat-and-moving-pose',
            finalPosition: envelope.finalPosition,
            inputPreparationMs: envelope.inputPreparationMs,
            oneShotMs: envelope.oneShotMs,
            cachedMedianMs: median(envelope.cachedSamples),
            cachedP95Ms: percentile(envelope.cachedSamples, 0.95),
            cachedP99Ms: percentile(envelope.cachedSamples, 0.99),
            cachedMadMs: medianAbsoluteDeviation(envelope.cachedSamples),
            movingMedianMs: median(envelope.movingSamples),
            movingP95Ms: percentile(envelope.movingSamples, 0.95),
            movingP99Ms: percentile(envelope.movingSamples, 0.99),
            movingMadMs: medianAbsoluteDeviation(envelope.movingSamples),
            cachedSpeedup:
              envelope.oneShotMs / Math.max(median(envelope.cachedSamples), Number.EPSILON),
            samples: envelope.sampleCount,
            cachedResultHits: envelope.cachedResultHits,
            movingResultHits: envelope.movingResultHits,
            cachedSamples: envelope.cachedSamples,
            movingSamples: envelope.movingSamples,
          },
        }
  } else if (envelope.type === 'mapped-ab-result') {
    event = {
      type: 'mapped-ab-result',
      ...common,
      mapped: envelope.mapped,
    }
  } else if (envelope.type === 'compact-ab-result') {
    event = {
      type: 'compact-ab-result',
      ...common,
      compact: envelope.compact,
    }
  } else if (envelope.type === 'render-readback-ab-result') {
    event = {
      type: 'render-readback-ab-result',
      ...common,
      renderReadback: envelope.renderReadback,
    }
  } else if (envelope.type === 'validation-ab-result') {
    event = {
      type: 'validation-ab-result',
      ...common,
      validation: envelope.validation,
    }
  } else if (envelope.type === 'leaf-triangle-ab-result') {
    event = {
      type: 'leaf-triangle-ab-result',
      ...common,
      leafTriangle: envelope.leafTriangle,
    }
  } else if (envelope.type === 'resident-ab-result') {
    event = {
      type: 'resident-ab-result',
      ...common,
      resident: envelope.resident,
    }
  } else {
    event = { type: 'result', ...common }
  }
  scope.postMessage(event)
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 0
    ? (sorted[middle - 1] + sorted[middle]) / 2
    : sorted[middle]
}

function percentile(values: number[], quantile: number): number {
  const sorted = [...values].sort((a, b) => a - b)
  const index = Math.max(0, Math.ceil(sorted.length * quantile) - 1)
  return sorted[index]
}

function medianAbsoluteDeviation(values: number[]): number {
  const center = median(values)
  return median(values.map((value) => Math.abs(value - center)))
}

function post(event: WorkerEvent): void {
  scope.postMessage(event)
}
