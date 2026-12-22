import { startTransition, useCallback, useEffect, useRef, useState } from 'react'

import type {
  ComputeSpec,
  AbMetrics,
  CompactSurfaceAbMetrics,
  LeafTriangleAbMetrics,
  PreviewTriangleSoupAbMetrics,
  RenderMeshReadbackAbMetrics,
  ValidationAbMetrics,
  MappedExtractionAbMetrics,
  GpuPreviewMetrics,
  VisualGpuPreviewMetrics,
  VisualGpuPreviewBenchMetrics,
  ResidentSessionMetrics,
  RuntimeMetrics,
  WorkerCommand,
  WorkerEvent,
} from '../types'
import { getSharedBooleanWorker } from '../worker/sharedBooleanWorker'

type RuntimeStatus = 'booting' | 'ready' | 'working' | 'error'
type PendingRequest = {
  type:
    | 'compute'
    | 'preview'
    | 'visual-preview'
    | 'visual-preview-bench'
    | 'ab'
    | 'mapped-ab'
    | 'compact-ab'
    | 'render-readback-ab'
    | 'validation-ab'
    | 'leaf-triangle-ab'
    | 'preview-soup-ab'
    | 'resident-ab'
  spec: ComputeSpec
}

export function useBooleanWorker() {
  const workerRef = useRef<Worker | undefined>(undefined)
  const pendingRef = useRef<PendingRequest | null>(null)
  const inFlightRef = useRef(false)
  const nextIdRef = useRef(1)
  const pendingPreviewCanvasRef = useRef<{
    canvas: OffscreenCanvas
    width: number
    height: number
  } | null>(null)
  const pendingPreviewSizeRef = useRef<{ width: number; height: number } | null>(null)

  const [status, setStatus] = useState<RuntimeStatus>('booting')
  const [metrics, setMetrics] = useState<RuntimeMetrics | null>(null)
  const [adapter, setAdapter] = useState('WebGPU')
  const [error, setError] = useState<string | null>(null)
  const [ab, setAb] = useState<AbMetrics | null>(null)
  const [mappedAb, setMappedAb] = useState<MappedExtractionAbMetrics | null>(null)
  const [compactAb, setCompactAb] = useState<CompactSurfaceAbMetrics | null>(null)
  const [renderReadbackAb, setRenderReadbackAb] =
    useState<RenderMeshReadbackAbMetrics | null>(null)
  const [validationAb, setValidationAb] = useState<ValidationAbMetrics | null>(null)
  const [leafTriangleAb, setLeafTriangleAb] = useState<LeafTriangleAbMetrics | null>(null)
  const [previewSoupAb, setPreviewSoupAb] = useState<PreviewTriangleSoupAbMetrics | null>(null)
  const [resident, setResident] = useState<ResidentSessionMetrics | null>(null)
  const [previewReady, setPreviewReady] = useState(false)
  const [previewMetrics, setPreviewMetrics] = useState<GpuPreviewMetrics | null>(null)
  const [visualPreviewMetrics, setVisualPreviewMetrics] =
    useState<VisualGpuPreviewMetrics | null>(null)
  const [visualPreviewBench, setVisualPreviewBench] =
    useState<VisualGpuPreviewBenchMetrics | null>(null)

  const clearComparisonResults = useCallback(() => {
    setAb(null)
    setMappedAb(null)
    setCompactAb(null)
    setRenderReadbackAb(null)
    setValidationAb(null)
    setLeafTriangleAb(null)
    setPreviewSoupAb(null)
    setResident(null)
    setVisualPreviewBench(null)
  }, [])

  const sendPending = useCallback(() => {
    const worker = workerRef.current
    const pending = pendingRef.current
    if (!worker || !pending || inFlightRef.current) return
    pendingRef.current = null
    inFlightRef.current = true
    setError(null)
    setStatus('working')
    const command = {
      type: pending.type,
      id: nextIdRef.current++,
      spec: pending.spec,
    } satisfies WorkerCommand
    worker.postMessage(command)
  }, [])

  useEffect(() => {
    const worker = getSharedBooleanWorker()
    workerRef.current = worker
    const onMessage = (event: MessageEvent<WorkerEvent>) => {
      const message = event.data
      // MeshQuery clients multiplex their own request IDs on the shared
      // worker. Query events are deliberately invisible to DemoEngine state.
      if ('requestId' in message) return
      if (message.type === 'ready') {
        setAdapter(
          [message.adapterName, message.adapterBackend].filter(Boolean).join(' · '),
        )
        setStatus('ready')
        setError(null)
        sendPending()
        return
      }
      if (message.type === 'preview-ready') {
        setPreviewReady(true)
        return
      }
      if (message.type === 'working') {
        setStatus('working')
        return
      }
      if (message.type === 'error') {
        inFlightRef.current = false
        setStatus('error')
        setError(message.message)
        if (message.id === undefined) return
        sendPending()
        return
      }
      if (message.type === 'preview-result') {
        inFlightRef.current = false
        setStatus('ready')
        startTransition(() => setPreviewMetrics(message))
        sendPending()
        return
      }
      if (message.type === 'visual-preview-result') {
        inFlightRef.current = false
        setStatus('ready')
        startTransition(() => setVisualPreviewMetrics(message))
        sendPending()
        return
      }
      if (message.type === 'visual-preview-bench-result') {
        inFlightRef.current = false
        setStatus('ready')
        startTransition(() => setVisualPreviewBench(message.bench))
        sendPending()
        return
      }
      if (message.type === 'preview-soup-ab-result') {
        inFlightRef.current = false
        setStatus('ready')
        startTransition(() => setPreviewSoupAb(message.soup))
        sendPending()
        return
      }

      inFlightRef.current = false
      setStatus('ready')
      startTransition(() => {
        setMetrics({
          animationFrame: message.animationFrame,
          inputTriangles: message.inputTriangles,
          outputTriangles: message.outputTriangles,
          outputVolume: message.outputVolume,
          totalMs: message.totalMs,
          kernelMs: message.kernelMs,
          readbackMs: message.readbackMs,
          extractionMs: message.extractionMs,
          validationMs: message.validationMs,
          sceneCacheHit: message.sceneCacheHit,
          poseCacheHit: message.poseCacheHit,
          materializedResultHit: message.materializedResultHit,
          fieldCacheHit: message.fieldCacheHit,
          scratchCacheHit: message.scratchCacheHit,
          closedManifold: message.closedManifold,
          boundaryEdges: message.boundaryEdges,
          nonManifoldEdges: message.nonManifoldEdges,
          orientationConflicts: message.orientationConflicts,
          readbackPath: message.readbackPath,
          activeSurfaceCells: message.activeSurfaceCells,
          surfaceCapacity: message.surfaceCapacity,
          copiedBytes: message.copiedBytes,
        })
        if (message.type === 'ab-result') setAb(message.ab)
        if (message.type === 'mapped-ab-result') setMappedAb(message.mapped)
        if (message.type === 'compact-ab-result') setCompactAb(message.compact)
        if (message.type === 'render-readback-ab-result') {
          setRenderReadbackAb(message.renderReadback)
        }
        if (message.type === 'validation-ab-result') setValidationAb(message.validation)
        if (message.type === 'leaf-triangle-ab-result') setLeafTriangleAb(message.leafTriangle)
        if (message.type === 'resident-ab-result') setResident(message.resident)
      })
      sendPending()
    }
    const onWorkerError = (event: ErrorEvent) => {
      inFlightRef.current = false
      setStatus('error')
      setError(event.message || 'The Boolean worker stopped unexpectedly')
    }
    worker.addEventListener('message', onMessage)
    worker.addEventListener('error', onWorkerError)
    worker.postMessage({ type: 'init' } satisfies WorkerCommand)
    const pendingPreview = pendingPreviewCanvasRef.current
    if (pendingPreview) {
      pendingPreviewCanvasRef.current = null
      worker.postMessage(
        { type: 'preview-init', ...pendingPreview } satisfies WorkerCommand,
        [pendingPreview.canvas],
      )
    }
    const pendingSize = pendingPreviewSizeRef.current
    if (pendingSize) {
      pendingPreviewSizeRef.current = null
      worker.postMessage({ type: 'preview-resize', ...pendingSize } satisfies WorkerCommand)
    }
    return () => {
      worker.removeEventListener('message', onMessage)
      worker.removeEventListener('error', onWorkerError)
    }
  }, [sendPending])

  const requestCompute = useCallback(
    (spec: ComputeSpec) => {
      if (
        pendingRef.current &&
        pendingRef.current.type !== 'compute' &&
        pendingRef.current.type !== 'preview' &&
        pendingRef.current.type !== 'visual-preview'
      ) return
      pendingRef.current = { type: 'compute', spec }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestGpuPreview = useCallback(
    (spec: ComputeSpec, preserveComparisons = false) => {
      if (
        pendingRef.current &&
        pendingRef.current.type !== 'compute' &&
        pendingRef.current.type !== 'preview' &&
        pendingRef.current.type !== 'visual-preview'
      ) return
      pendingRef.current = { type: 'preview', spec: { ...spec, backend: 'gpu', cold: false } }
      if (!preserveComparisons) clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestVisualGpuPreview = useCallback(
    (spec: ComputeSpec) => {
      if (
        pendingRef.current &&
        pendingRef.current.type !== 'compute' &&
        pendingRef.current.type !== 'preview' &&
        pendingRef.current.type !== 'visual-preview'
      ) return
      pendingRef.current = {
        type: 'visual-preview',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestVisualGpuPreviewBench = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = {
        type: 'visual-preview-bench',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const attachGpuPreview = useCallback(
    (canvas: OffscreenCanvas, width: number, height: number) => {
      const worker = workerRef.current
      if (!worker) {
        pendingPreviewCanvasRef.current = { canvas, width, height }
        return
      }
      worker.postMessage(
        { type: 'preview-init', canvas, width, height } satisfies WorkerCommand,
        [canvas],
      )
    },
    [],
  )

  const resizeGpuPreview = useCallback((width: number, height: number) => {
    const worker = workerRef.current
    if (!worker) {
      pendingPreviewSizeRef.current = { width, height }
      return
    }
    worker.postMessage({
      type: 'preview-resize',
      width,
      height,
    } satisfies WorkerCommand)
  }, [])

  const updatePreviewCamera = useCallback(
    (eye: ComputeSpec['position'], target: ComputeSpec['position']) => {
      workerRef.current?.postMessage({
        type: 'preview-camera',
        eye,
        target,
      } satisfies WorkerCommand)
    },
    [],
  )

  const requestAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = { type: 'ab', spec: { ...spec, cold: false } }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestMappedExtractionAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = {
        type: 'mapped-ab',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestCompactSurfaceAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = {
        type: 'compact-ab',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestRenderMeshReadbackAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = {
        type: 'render-readback-ab',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestValidationAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = {
        type: 'validation-ab',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestResidentAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = { type: 'resident-ab', spec: { ...spec, backend: 'gpu', cold: false } }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestLeafTriangleAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = {
        type: 'leaf-triangle-ab',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const requestPreviewSoupAbTest = useCallback(
    (spec: ComputeSpec) => {
      pendingRef.current = {
        type: 'preview-soup-ab',
        spec: { ...spec, backend: 'gpu', cold: false },
      }
      clearComparisonResults()
      sendPending()
    },
    [clearComparisonResults, sendPending],
  )

  const clearCache = useCallback(() => {
    workerRef.current?.postMessage({ type: 'clear' } satisfies WorkerCommand)
  }, [])

  return {
    status,
    metrics,
    ab,
    mappedAb,
    compactAb,
    renderReadbackAb,
    validationAb,
    leafTriangleAb,
    previewSoupAb,
    resident,
    previewReady,
    previewMetrics,
    visualPreviewMetrics,
    visualPreviewBench,
    adapter,
    error,
    requestCompute,
    requestGpuPreview,
    requestVisualGpuPreview,
    requestVisualGpuPreviewBench,
    requestAbTest,
    requestMappedExtractionAbTest,
    requestCompactSurfaceAbTest,
    requestRenderMeshReadbackAbTest,
    requestValidationAbTest,
    requestLeafTriangleAbTest,
    requestPreviewSoupAbTest,
    requestResidentAbTest,
    clearCache,
    attachGpuPreview,
    resizeGpuPreview,
    updatePreviewCamera,
  }
}
