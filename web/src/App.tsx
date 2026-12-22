import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react'
import type { ReactNode } from 'react'

import {
  ChevronIcon,
  CompareIcon,
  DifferenceIcon,
  FrameIcon,
  IntersectionIcon,
  MenuIcon,
  MoveIcon,
  ResetIcon,
  RunIcon,
  UnionIcon,
} from './components/Icons'
import { useBooleanWorker } from './hooks/useBooleanWorker'
import type {
  BackendMode,
  ComputeSpec,
  Operation,
  Scale,
  ToolPosition,
} from './types'

const BooleanViewport = lazy(() =>
  import('./scene/BooleanViewport').then((module) => ({
    default: module.BooleanViewport,
  })),
)

const INITIAL_POSITION: ToolPosition = [0.55, 0.08, 0]
const TRICERATOPS_FRAME_COUNT = 24
const operations: Array<{
  value: Operation
  label: string
  icon: typeof UnionIcon
}> = [
  { value: 'union', label: 'Union', icon: UnionIcon },
  { value: 'difference', label: 'Difference', icon: DifferenceIcon },
  { value: 'intersection', label: 'Intersection', icon: IntersectionIcon },
]
const scales: Array<{ value: Scale; label: string; title?: string }> = [
  { value: 'small', label: 'Small', title: 'Mesh A: 32 × 16 · Mesh B: fixed 160 × 96' },
  { value: 'medium', label: 'Medium', title: 'Mesh A: 160 × 96 · Mesh B: fixed 160 × 96' },
  { value: 'huge', label: 'Huge', title: 'Mesh A: 512 × 512 · Mesh B: fixed 160 × 96' },
  { value: 'giant', label: 'Giant', title: 'Mesh A: 1,152 × 1,152 · Mesh B: fixed 160 × 96' },
  { value: 'real-rock', label: 'Rock', title: 'Real-world CC0 Rock 07' },
  { value: 'lion', label: 'Lion', title: 'CC0 Lion sculpture · 300K triangles' },
  { value: 'tyrannosaurus', label: 'T. rex', title: 'CC0 T. rex skull · 618K triangles' },
  { value: 'triceratops', label: 'Tricera', title: 'CC0 animated Triceratops · 29K triangles' },
]
const fixtureDetails: Partial<Record<Scale, {
  triangles: string
  detail: string
  source: string
}>> = {
  'real-rock': {
    triangles: '14.8K triangles',
    detail: 'Static real-world scan',
    source: 'https://polyhaven.com/a/rock_07',
  },
  lion: {
    triangles: '300K triangles',
    detail: 'Three-part sculpture',
    source: 'https://sketchfab.com/3d-models/lion-sculpture-3d1956be9e724235817f03a1d570f408',
  },
  tyrannosaurus: {
    triangles: '618K triangles',
    detail: 'Seven-part scanned skull',
    source: 'https://sketchfab.com/3d-models/vertebrate-tyrannosaurus-rex-skull-mote-cf48487de55d454b8adc92dce2840a0d',
  },
  triceratops: {
    triangles: '29.2K triangles',
    detail: 'Live Walk skin · 24 geometry poses',
    source: 'https://sketchfab.com/3d-models/animated-triceratops-skeleton-06cb55f941d94dc8b95ac46f92d89e7c',
  },
}
const backends: Array<{
  value: BackendMode
  label: string
  title: string
  disabled?: boolean
}> = [
  { value: 'auto', label: 'Auto', title: 'Choose the fastest validated exact solver' },
  { value: 'cpu', label: 'CPU', title: 'Force the exact CPU Surface solver' },
  {
    value: 'gpu',
    label: 'GPU EXP',
    title: 'Experimental GPU-assisted solve; CPU Mesh still performs one final materialization',
  },
]

type ExactOutputLane = 'cpu-materialized' | 'gpu-materialized' | 'gpu-preview'

const adaptiveExactLanes: Record<Scale, ExactOutputLane> = {
  small: 'cpu-materialized',
  medium: 'cpu-materialized',
  huge: 'gpu-preview',
  giant: 'gpu-preview',
  'real-rock': 'cpu-materialized',
  lion: 'gpu-preview',
  tyrannosaurus: 'cpu-materialized',
  triceratops: 'cpu-materialized',
}

const adaptiveLaneLabels: Record<ExactOutputLane, string> = {
  'cpu-materialized': 'CPU Mesh',
  'gpu-materialized': 'GPU→CPU Mesh',
  'gpu-preview': 'GPU Mesh · hybrid',
}

type FinalBenchmark = {
  name: string
  triangles: string
  cpu?: { timing: string; ratio: string }
  gpu?: { timing: string; ratio: string }
  preview?: { timing: string; ratio: string }
  trueform?: string
  withheld?: string
}

const finalBenchmarks: FinalBenchmark[] = [
  {
    name: 'Small',
    triangles: '31,360 tris',
    cpu: { timing: '5.98 / 4.42 / 4.66 ms', ratio: '1.48 / 1.55 / 1.59×' },
    gpu: { timing: '6.18 / 5.82 / 7.34 ms', ratio: '1.44 / 1.18 / 1.01×' },
    preview: { timing: '6.38 / 4.90 / 6.41 ms', ratio: '1.39 / 1.40 / 1.15×' },
    trueform: '8.88 / 6.86 / 7.39 ms',
  },
  {
    name: 'Medium',
    triangles: '60,800 tris',
    cpu: { timing: '4.38 / 4.68 / 4.93 ms', ratio: '2.72 / 1.93 / 1.93×' },
    gpu: { timing: '3.93 / 7.08 / 7.58 ms', ratio: '3.04 / 1.28 / 1.25×' },
    preview: { timing: '3.93 / 5.74 / 6.50 ms', ratio: '3.04 / 1.57 / 1.46×' },
    trueform: '11.94 / 9.03 / 9.51 ms',
  },
  {
    name: 'Huge',
    triangles: '553,664 tris',
    cpu: { timing: '10.25 / 8.32 / 8.85 ms', ratio: '2.10 / 2.36 / 2.32×' },
    gpu: { timing: '9.77 / 8.45 / 9.66 ms', ratio: '2.21 / 2.32 / 2.13×' },
    preview: { timing: '7.46 / 5.88 / 7.46 ms', ratio: '2.89 / 3.34 / 2.76×' },
    trueform: '21.55 / 19.62 / 20.57 ms',
  },
  {
    name: 'Giant',
    triangles: '2,682,304 tris',
    cpu: { timing: '25.63 / 21.56 / 22.30 ms', ratio: '2.11 / 2.37 / 2.47×' },
    gpu: { timing: '27.02 / 21.92 / 23.95 ms', ratio: '2.01 / 2.34 / 2.30×' },
    preview: { timing: '19.15 / 16.83 / 18.88 ms', ratio: '2.83 / 3.04 / 2.92×' },
    trueform: '54.19 / 51.18 / 55.09 ms',
  },
  {
    name: 'Rock',
    triangles: '45,244 tris',
    cpu: { timing: '3.82 / 3.58 / 3.81 ms', ratio: '2.61 / 2.29 / 2.30×' },
    gpu: { timing: '3.88 / 5.22 / 7.10 ms', ratio: '2.58 / 1.57 / 1.23×' },
    preview: { timing: '3.92 / 4.58 / 6.44 ms', ratio: '2.55 / 1.79 / 1.36×' },
    trueform: '9.99 / 8.21 / 8.76 ms',
  },
  {
    name: 'Lion',
    triangles: '330,400 tris',
    cpu: { timing: '8.10 / 6.73 / 7.21 ms', ratio: '2.05 / 2.20 / 2.12×' },
    gpu: { timing: '8.52 / 7.66 / 8.50 ms', ratio: '1.94 / 1.93 / 1.80×' },
    preview: { timing: '4.94 / 4.80 / 5.47 ms', ratio: '3.35 / 3.08 / 2.80×' },
    trueform: '16.56 / 14.80 / 15.31 ms',
  },
  {
    name: 'Triceratops',
    triangles: '59,560 tris · bind pose',
    cpu: { timing: '7.19 / 5.20 / 5.49 ms', ratio: '1.57 / 1.83 / 1.82×' },
    gpu: { timing: '5.82 / 7.35 / 7.86 ms', ratio: '1.94 / 1.29 / 1.27×' },
    preview: { timing: '5.80 / 6.69 / 7.19 ms', ratio: '1.95 / 1.42 / 1.39×' },
    trueform: '11.28 / 9.52 / 10.01 ms',
  },
  {
    name: 'T. rex',
    triangles: 'source mesh',
    withheld: 'Withheld · 10,431 boundary edges after exact weld',
  },
]

export function App() {
  const {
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
    attachGpuPreview,
    resizeGpuPreview,
    updatePreviewCamera,
  } = useBooleanWorker()
  const [operation, setOperation] = useState<Operation>('difference')
  const [scale, setScale] = useState<Scale>('small')
  const [backend, setBackend] = useState<BackendMode>('auto')
  const [gpuPreview, setGpuPreview] = useState(false)
  const [visualPreview, setVisualPreview] = useState(false)
  const [adaptiveExact, setAdaptiveExact] = useState(true)
  const [resetSignal, setResetSignal] = useState(0)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [animationFrame, setAnimationFrame] = useState(0)
  const [animationPaused, setAnimationPaused] = useState(false)
  const [loadingFixture, setLoadingFixture] = useState(true)
  const toolPositionRef = useRef<ToolPosition>(INITIAL_POSITION)
  const handledAbRef = useRef(ab)
  const animationFrameRef = useRef(0)
  const automaticRunRef = useRef<string | null>(null)
  const adaptiveLane = adaptiveExactLanes[scale]
  const exactGpuPreview = adaptiveExact ? adaptiveLane === 'gpu-preview' : gpuPreview
  const materializedBackend: BackendMode = adaptiveExact
    ? adaptiveLane === 'cpu-materialized'
      ? 'cpu'
      : 'gpu'
    : backend
  const activeBackend = adaptiveExact ? materializedBackend : backend
  const canvasPreview = exactGpuPreview || visualPreview
  const animationRuntimeAvailable = status === 'ready' || status === 'working'
  const liveScale =
    canvasPreview ||
    scale === 'small' ||
    scale === 'medium' ||
    scale === 'real-rock' ||
    scale === 'lion' ||
    scale === 'tyrannosaurus' ||
    scale === 'triceratops'
  const fixtureDetail = fixtureDetails[scale]

  const makeSpec = useCallback(
    (position: ToolPosition, backendOverride: BackendMode = backend): ComputeSpec => {
      return {
        scale,
        operation,
        backend: backendOverride,
        position,
        cold: false,
        animationFrame: scale === 'triceratops' ? animationFrameRef.current : undefined,
      }
    },
    [backend, operation, scale],
  )

  const compute = useCallback(
    (position: ToolPosition) => {
      if (visualPreview) {
        if (previewReady) requestVisualGpuPreview(makeSpec(position, 'gpu'))
        return
      }
      if (exactGpuPreview) {
        if (previewReady) requestGpuPreview(makeSpec(position, 'gpu'))
        return
      }
      requestCompute(makeSpec(position, materializedBackend))
    },
    [
      exactGpuPreview,
      makeSpec,
      materializedBackend,
      previewReady,
      requestCompute,
      requestGpuPreview,
      requestVisualGpuPreview,
      visualPreview,
    ],
  )

  const onToolMove = useCallback(
    (position: ToolPosition) => {
      toolPositionRef.current = position
      if (liveScale) compute(position)
    },
    [compute, liveScale],
  )

  useEffect(() => {
    if (
      (status !== 'ready' && status !== 'error') ||
      !liveScale ||
      (canvasPreview && !previewReady)
    )
      return
    const lane = visualPreview
      ? 'visual'
      : exactGpuPreview
        ? 'gpu-preview'
        : `${materializedBackend}-materialized`
    const key = `${adaptiveExact ? 'adaptive' : 'manual'}:${lane}:${scale}:${operation}`
    if (automaticRunRef.current === key) return
    automaticRunRef.current = key
    compute(toolPositionRef.current)
  }, [
    adaptiveExact,
    canvasPreview,
    compute,
    exactGpuPreview,
    liveScale,
    operation,
    previewReady,
    scale,
    status,
    visualPreview,
  ])

  useEffect(() => {
    setLoadingFixture(true)
    setAnimationPaused(false)
  }, [scale])

  useEffect(() => {
    if (status === 'ready' || status === 'error') setLoadingFixture(false)
  }, [status])

  useEffect(() => {
    if (scale !== 'triceratops') {
      animationFrameRef.current = 0
      setAnimationFrame(0)
      return
    }
    if (animationPaused || !animationRuntimeAvailable) return
    const timer = window.setInterval(() => {
      const next = (animationFrameRef.current + 1) % TRICERATOPS_FRAME_COUNT
      animationFrameRef.current = next
      setAnimationFrame(next)
      compute(toolPositionRef.current)
    }, 50)
    return () => window.clearInterval(timer)
  }, [animationPaused, animationRuntimeAvailable, compute, scale])

  const run = () => {
    setAnimationPaused(false)
    compute(toolPositionRef.current)
  }
  const selectMaterializedOutput = () => {
    automaticRunRef.current = `manual:${activeBackend}-materialized:${scale}:${operation}`
    setAdaptiveExact(false)
    setBackend(activeBackend)
    setGpuPreview(false)
    setVisualPreview(false)
    requestCompute(makeSpec(toolPositionRef.current, activeBackend))
  }
  const toggleAdaptiveExact = () => {
    if (adaptiveExact) {
      const nextBackend = adaptiveLane === 'cpu-materialized' ? 'cpu' : 'gpu'
      const nextGpuPreview = adaptiveLane === 'gpu-preview'
      const nextLane = nextGpuPreview ? 'gpu-preview' : `${nextBackend}-materialized`
      automaticRunRef.current = `manual:${nextLane}:${scale}:${operation}`
      setBackend(nextBackend)
      setGpuPreview(nextGpuPreview)
      setAdaptiveExact(false)
      return
    }
    automaticRunRef.current = null
    setVisualPreview(false)
    setGpuPreview(false)
    setAdaptiveExact(true)
  }
  const runAb = () => {
    setAnimationPaused(true)
    // Pose Bench is a comparable performance lane, so its deterministic
    // motion must not depend on the last pointer hover or adaptive output route.
    // It resolves one backend here, then remains pinned to that materialized lane.
    const benchmarkSpec = makeSpec(INITIAL_POSITION, activeBackend)
    if (visualPreview) requestVisualGpuPreviewBench(makeSpec(INITIAL_POSITION))
    else requestAbTest(benchmarkSpec)
  }
  useEffect(() => {
    if (!ab || handledAbRef.current === ab) return
    handledAbRef.current = ab
    toolPositionRef.current = ab.finalPosition
    if (adaptiveExact && adaptiveLane === 'gpu-preview' && previewReady) {
      automaticRunRef.current = `adaptive:gpu-preview:${scale}:${operation}`
      requestGpuPreview(makeSpec(ab.finalPosition, 'gpu'), true)
      return
    }
    if (gpuPreview) {
      automaticRunRef.current = `materialized:${scale}:${operation}:${backend}`
      setGpuPreview(false)
    }
    if (visualPreview) setVisualPreview(false)
  }, [
    ab,
    adaptiveExact,
    adaptiveLane,
    backend,
    gpuPreview,
    makeSpec,
    operation,
    previewReady,
    requestGpuPreview,
    scale,
    visualPreview,
  ])
  useEffect(() => {
    if (visualPreviewBench) toolPositionRef.current = visualPreviewBench.finalPosition
  }, [visualPreviewBench])
  const runMappedAb = () => {
    setAnimationPaused(true)
    requestMappedExtractionAbTest(makeSpec(toolPositionRef.current))
  }
  const runCompactAb = () => {
    setAnimationPaused(true)
    requestCompactSurfaceAbTest(makeSpec(toolPositionRef.current))
  }
  const runRenderReadbackAb = () => {
    setAnimationPaused(true)
    requestRenderMeshReadbackAbTest(makeSpec(toolPositionRef.current))
  }
  const runValidationAb = () => {
    setAnimationPaused(true)
    requestValidationAbTest(makeSpec(toolPositionRef.current))
  }
  const runLeafTriangleAb = () => {
    setAnimationPaused(true)
    requestLeafTriangleAbTest(makeSpec(toolPositionRef.current))
  }
  const runPreviewSoupAb = () => {
    setAnimationPaused(true)
    requestPreviewSoupAbTest(makeSpec(toolPositionRef.current))
  }
  const runResidentAb = () => {
    setAnimationPaused(true)
    requestResidentAbTest(makeSpec(toolPositionRef.current))
  }
  const reset = () => setResetSignal((value) => value + 1)
  const cacheSource = canvasPreview ? previewMetrics : metrics
  const poseCacheHit = cacheSource?.poseCacheHit
  const materializedResultHit = !canvasPreview && metrics?.materializedResultHit
  const resultAnimationFrame = visualPreview
    ? visualPreviewMetrics?.animationFrame
    : exactGpuPreview
      ? previewMetrics?.animationFrame
      : metrics?.animationFrame
  const cacheValue =
    visualPreview
      ? 'N/A'
      : poseCacheHit === undefined
      ? '—'
      : materializedResultHit
        ? 'RESULT HIT'
        : poseCacheHit
          ? 'POSE HIT'
          : 'MISS'
  const statusText = statusLabel(status)
  const visualExactSurface = Boolean(visualPreviewMetrics?.exactSurfaceFallback)
  const visualWorkLabel = visualExactSurface ? 'Exact GPU surface' : 'Raster CSG'

  return (
    <div className="app-shell">
      <header className="app-bar">
        <a className="brand" href="#workspace" aria-label="PhotonMesh Workspace">
          <span className="brand-mark" aria-hidden="true">
            <span />
            <span />
          </span>
          <span>PHOTONMESH</span>
        </a>
        <nav className="primary-nav" aria-label="Primary">
          <a className="active" href="#workspace">
            Workspace
          </a>
          <a href="#benchmarks">Benchmarks</a>
          <a
            href="https://github.com/UverseLabs/crater/blob/main/docs/architecture.md"
            target="_blank"
            rel="noreferrer"
          >
            Architecture
          </a>
          <a
            href="https://github.com/UverseLabs/crater"
            target="_blank"
            rel="noreferrer"
          >
            GitHub
          </a>
        </nav>
        <button
          className="mobile-menu"
          type="button"
          aria-label="Workspace controls"
          aria-expanded={mobileOpen}
          onClick={() => setMobileOpen((value) => !value)}
        >
          <MenuIcon />
        </button>
      </header>

      <main className="workspace" id="workspace">
        <aside className="operation-rail" aria-label="Boolean operation">
          {operations.map(({ value, label, icon: Icon }) => (
            <button
              className={operation === value ? 'tool-button active' : 'tool-button'}
              type="button"
              key={value}
              aria-pressed={operation === value}
              onClick={() => setOperation(value)}
            >
              <Icon />
              <span>{label}</span>
            </button>
          ))}
        </aside>

        <section className="viewport-panel" aria-label="Boolean result viewport">
          <Suspense fallback={<div className="viewport-loading" aria-hidden="true" />}>
            <BooleanViewport
              onToolMove={onToolMove}
              resetSignal={resetSignal}
              onPreviewAttach={attachGpuPreview}
              onPreviewResize={resizeGpuPreview}
              onCameraChange={updatePreviewCamera}
            />
          </Suspense>
          <div className="viewport-toolbar" aria-label="Viewport tools">
            <button className="icon-button active" type="button" aria-label="Move">
              <MoveIcon />
            </button>
            <button className="icon-button" type="button" aria-label="Frame" onClick={reset}>
              <FrameIcon />
            </button>
            <button className="icon-button" type="button" aria-label="Reset" onClick={reset}>
              <ResetIcon />
            </button>
          </div>
          <div className="viewport-status">
            <span className={`status-dot ${status}`} />
            <span>{statusText}</span>
            <span className="adapter-name">{adapter}</span>
          </div>
          {status === 'working' && loadingFixture ? (
            <div className="viewport-loader" role="status" aria-live="polite">
              <span className="loader-spinner" aria-hidden="true" />
              <span>
                <strong>Loading mesh</strong>
                <small>Decoding and preparing the selected fixture off-thread</small>
              </span>
            </div>
          ) : null}
          <div className="pointer-hint">
            <MoveIcon />
            <span>Move pointer to position Mesh B</span>
          </div>
          {error ? <div className="error-banner">{error}</div> : null}
        </section>

        <aside className={mobileOpen ? 'inspector open' : 'inspector'}>
          <div className="inspector-heading">
            <span className="eyebrow">PHOTONMESH</span>
            <h1>Mesh Boolean Laboratory</h1>
            <span className="animation-badge">TRIANGLE SURFACE · NO VOXELS</span>
            {scale === 'triceratops' ? (
              <span className="animation-badge">
                LIVE SKIN · WALK {animationFrame + 1}/{TRICERATOPS_FRAME_COUNT}
                {resultAnimationFrame === undefined
                  ? null
                  : ` · RESULT ${resultAnimationFrame + 1}/${TRICERATOPS_FRAME_COUNT}`}
              </span>
            ) : null}
          </div>

          <ControlGroup label="Scale">
            <div className="segmented scale-segments">
              {scales.map(({ value, label, title }) => (
                <button
                  type="button"
                  className={scale === value ? 'active' : ''}
                  aria-pressed={scale === value}
                  title={title}
                  key={value}
                  onClick={() => setScale(value)}
                >
                  {label}
                </button>
              ))}
            </div>
            {fixtureDetail ? (
              <a
                className="fixture-detail"
                href={fixtureDetail.source}
                target="_blank"
                rel="noreferrer"
              >
                <strong>{fixtureDetail.triangles}</strong>
                <span>{fixtureDetail.detail} · CC0 source ↗</span>
              </a>
            ) : null}
            <div className="fixture-detail cutter-detail">
              <strong>Mesh B · 30.4K triangles</strong>
              <span>Fixed 160 × 96 cutter · gizmo wire decimated</span>
            </div>
          </ControlGroup>

          <ControlGroup label="Backend">
            <div className="segmented">
              {backends.map(({ value, label, title, disabled }) => (
                <button
                  type="button"
                  className={activeBackend === value ? 'active' : ''}
                  aria-pressed={activeBackend === value}
                  disabled={disabled}
                  title={title}
                  key={value}
                  onClick={() => {
                    automaticRunRef.current = null
                    setAdaptiveExact(false)
                    setBackend(value)
                    if (value === 'cpu') {
                      setGpuPreview(false)
                      setVisualPreview(false)
                    }
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          </ControlGroup>

          <ControlGroup label="Output">
            <div className="segmented output-segments">
              <button
                type="button"
                className={!canvasPreview ? 'active' : ''}
                aria-pressed={!canvasPreview}
                onClick={selectMaterializedOutput}
              >
                CPU Mesh
              </button>
              <button
                type="button"
                className={exactGpuPreview ? 'active' : ''}
                aria-pressed={exactGpuPreview}
                disabled={!previewReady}
                title="Render the exact triangle-surface result from resident GPU buffers without a CPU mesh payload"
                onClick={() => {
                  automaticRunRef.current = null
                  setAdaptiveExact(false)
                  setBackend('gpu')
                  setVisualPreview(false)
                  setGpuPreview(true)
                }}
              >
                GPU Mesh · Hybrid
              </button>
            </div>
            <div className="output-contract" aria-label="Output mode contracts">
              <span><strong>CPU Mesh</strong> Final exact indexed mesh is CPU-accessible.</span>
              <span><strong>GPU Mesh</strong> Final exact indexed mesh stays GPU-resident; robust split/repair is currently CPU-assisted.</span>
            </div>
            <button
              className={adaptiveExact ? 'adaptive-route active' : 'adaptive-route'}
              type="button"
              aria-pressed={adaptiveExact}
              onClick={toggleAdaptiveExact}
              title="Choose the fastest exact interactive output for this fixture. Benchmarks remain pinned to one explicit lane."
            >
              <span>
                <strong>Adaptive exact</strong>
                <small>Interactive only · benchmarks pinned</small>
              </span>
              <span className="adaptive-route-state">
                {adaptiveExact ? adaptiveLaneLabels[adaptiveLane] : 'OFF'}
              </span>
            </button>
          </ControlGroup>

          <div className="action-stack">
            <button
              className="primary-action"
              type="button"
              onClick={run}
              disabled={status === 'booting'}
            >
              <RunIcon />
              <span>Run Boolean</span>
            </button>
            <button
              className={ab || visualPreviewBench ? 'secondary-action active' : 'secondary-action'}
              type="button"
              aria-pressed={Boolean(ab || visualPreviewBench)}
              onClick={runAb}
              disabled={status === 'booting' || status === 'working'}
              title="Measure one-shot, identical-result cache, and moving-pose Surface Boolean separately"
            >
              <CompareIcon />
              <span>Pose Bench</span>
            </button>
            <button
              className={mappedAb ? 'secondary-action active' : 'secondary-action'}
              type="button"
              aria-pressed={Boolean(mappedAb)}
              onClick={runMappedAb}
              disabled={status === 'booting' || status === 'working'}
              title="Compare copied readback vectors with direct extraction from mapped wgpu ranges"
            >
              <CompareIcon />
              <span>Mapped A/B</span>
            </button>
            <button
              className={compactAb ? 'secondary-action active' : 'secondary-action'}
              type="button"
              aria-pressed={Boolean(compactAb)}
              onClick={runCompactAb}
              disabled={status === 'booting' || status === 'working'}
              title="Compare full-field resident readback with exact active-cell sample readback"
            >
              <CompareIcon />
              <span>Compact A/B</span>
            </button>
            <button
              className={renderReadbackAb ? 'secondary-action active' : 'secondary-action'}
              type="button"
              aria-pressed={Boolean(renderReadbackAb)}
              onClick={runRenderReadbackAb}
              disabled={status === 'booting' || status === 'working'}
              title="Compare scalar-field readback plus CPU extraction with final GPU mesh readback"
            >
              <CompareIcon />
              <span>GPU→CPU A/B</span>
            </button>
            <button
              className={validationAb ? 'secondary-action active' : 'secondary-action'}
              type="button"
              aria-pressed={Boolean(validationAb)}
              onClick={runValidationAb}
              disabled={status === 'booting' || status === 'working'}
              title="Compare hash-table topology validation with contiguous sorted edges"
            >
              <CompareIcon />
              <span>Validate A/B</span>
            </button>
            <button
              className={leafTriangleAb ? 'secondary-action active' : 'secondary-action'}
              type="button"
              aria-pressed={Boolean(leafTriangleAb)}
              onClick={runLeafTriangleAb}
              disabled={status === 'booting' || status === 'working'}
              title="Compare indexed BVH traversal with exact leaf-packed GPU triangles"
            >
              <CompareIcon />
              <span>Leaf BVH A/B</span>
            </button>
            <button
              className={previewSoupAb ? 'secondary-action active' : 'secondary-action'}
              type="button"
              aria-pressed={Boolean(previewSoupAb)}
              onClick={runPreviewSoupAb}
              disabled={status === 'booting' || status === 'working'}
              title="Compare completed welded and adapter-calibrated GPU Mesh sessions"
            >
              <CompareIcon />
              <span>Preview Stream A/B</span>
            </button>
            <button
              className={
                resident ? 'secondary-action resident-action active' : 'secondary-action resident-action'
              }
              type="button"
              aria-pressed={Boolean(resident)}
              onClick={runResidentAb}
              disabled={status === 'booting' || status === 'working'}
              title="Keep Boolean fields on the GPU and materialize only the final tick"
            >
              <CompareIcon />
              <span>Resident {residentTickLabel(scale)}</span>
            </button>
          </div>

          {ab ? (
            <div
              className="ab-result"
              id="mesh-visible-ab-result"
              data-metrics={JSON.stringify({
                ...ab,
                outputTriangles: metrics?.outputTriangles,
                outputVolume: metrics?.outputVolume,
                kernelMs: metrics?.kernelMs,
                extractionMs: metrics?.extractionMs,
                totalMs: metrics?.totalMs,
                closedManifold: metrics?.closedManifold,
              })}
              aria-live="polite"
            >
              <span>Input prep {duration(ab.inputPreparationMs)}</span>
              <span>One-shot {duration(ab.oneShotMs)}</span>
              <span>
                Exact repeat {duration(ab.cachedMedianMs)} · MAD {duration(ab.cachedMadMs)}
              </span>
              <strong>
                {ab.cachedResultHits === ab.samples
                  ? 'RESULT CACHE'
                  : `${ab.cachedSpeedup.toFixed(2)}×`}{' '}
                <small>{ab.samples} samples</small>
              </strong>
              <span className="ab-spread">
                Moving {duration(ab.movingMedianMs)} · p95 {duration(ab.movingP95Ms)} · p99{' '}
                {duration(ab.movingP99Ms)} · MAD {duration(ab.movingMadMs)} · result hits{' '}
                {ab.cachedResultHits}/{ab.samples} cached, {ab.movingResultHits}/{ab.samples} moving
              </span>
            </div>
          ) : null}

          {exactGpuPreview && previewMetrics ? (
            <div
              className="ab-result resident-result"
              id="gpu-preview-result"
              data-metrics={JSON.stringify(previewMetrics)}
              aria-live="polite"
            >
              <span>Queued {duration(previewMetrics.totalMs)}</span>
              <span>Surface upload {duration(previewMetrics.renderSubmitMs)}</span>
              <strong>{previewMetrics.cpuAssisted ? 'CPU-ASSISTED EXACT' : 'GPU-ONLY EXACT'}</strong>
              <span className="ab-spread">
                0 B output readback · capacity {integer(previewMetrics.vertexCapacity)} vertices ·{' '}
                {integer(previewMetrics.indexCapacity / 3)} triangles ·{' '}
                {previewMetrics.triangleSoup ? 'triangle stream' : 'welded'}
              </span>
            </div>
          ) : null}

          {visualPreview && visualPreviewMetrics ? (
            <div
              className="ab-result resident-result"
              id="gpu-visual-preview-result"
              data-metrics={JSON.stringify(visualPreviewMetrics)}
              aria-live="polite"
            >
              <span>Completed {duration(visualPreviewMetrics.totalMs)}</span>
              <span>Queued {duration(visualPreviewMetrics.submitMs)}</span>
              <strong>{visualExactSurface ? 'EXACT GPU SURFACE' : 'IMAGE CSG'}</strong>
              <span className="ab-spread">
                {visualExactSurface ? (
                  <>Scanned/open source safety fallback · 0 B readback</>
                ) : (
                  <>
                    {visualPreviewMetrics.depthLayersPerOperand} depth layers/operand ·{' '}
                    {visualPreviewMetrics.viewConvexOnly
                      ? 'view-convex validation scope'
                      : 'layered'}
                  </>
                )}
              </span>
            </div>
          ) : null}

          {visualPreview && visualPreviewBench ? (
            <div
              className="ab-result resident-result"
              id="gpu-visual-preview-bench-result"
              data-metrics={JSON.stringify(visualPreviewBench)}
              aria-live="polite"
            >
              <span>Moving median {duration(visualPreviewBench.medianMs)}</span>
              <span>p95 {duration(visualPreviewBench.p95Ms)}</span>
              <strong>
                {visualPreviewBench.samples} POSES
                {visualPreviewBench.exactSurfaceFallback ? ' · EXACT GPU SURFACE' : ''}
              </strong>
              <span className="ab-spread">
                p99 {duration(visualPreviewBench.p99Ms)} · MAD{' '}
                {duration(visualPreviewBench.madMs)} · queue median{' '}
                {duration(visualPreviewBench.submitMedianMs)}
              </span>
            </div>
          ) : null}

          {resident ? (
            <div
              className="ab-result resident-result"
              id="resident-session-result"
              data-metrics={JSON.stringify(resident)}
              aria-live="polite"
            >
              <span>Completed {duration(resident.completedSessionMs)}</span>
              <span>
                Full × tick {duration(resident.projectedMaterializeEveryTickMs)}
              </span>
              <strong>{resident.speedup.toFixed(2)}×</strong>
              <span className="ab-spread">
                {integer(resident.totalTicks)} ticks · {duration(resident.amortizedMsPerTick)}/tick
                {' · '}submit {duration(resident.submitMedianMs)} · {resident.scratchEntries} buffers
              </span>
            </div>
          ) : null}

          {mappedAb ? (
            <div
              className="ab-result"
              id="mapped-extraction-ab-result"
              data-metrics={JSON.stringify({
                ...mappedAb,
                outputTriangles: metrics?.outputTriangles,
                outputVolume: metrics?.outputVolume,
                kernelMs: metrics?.kernelMs,
                extractionMs: metrics?.extractionMs,
                totalMs: metrics?.totalMs,
                closedManifold: metrics?.closedManifold,
              })}
              aria-live="polite"
            >
              <span>Copied {duration(mappedAb.controlMedianMs)}</span>
              <span>Mapped {duration(mappedAb.candidateMedianMs)}</span>
              <strong>
                {mappedAb.speedup.toFixed(2)}× <small>{mappedAb.samples}× each</small>
              </strong>
              <span className="ab-spread">
                p95 {duration(mappedAb.controlP95Ms)} → {duration(mappedAb.candidateP95Ms)}
                {' · '}{mappedAb.exactMesh ? 'exact mesh' : 'mismatch'}
              </span>
            </div>
          ) : null}

          {compactAb ? (
            <div
              className="ab-result"
              id="compact-surface-ab-result"
              data-metrics={JSON.stringify({
                ...compactAb,
                outputTriangles: metrics?.outputTriangles,
                outputVolume: metrics?.outputVolume,
                closedManifold: metrics?.closedManifold,
              })}
              aria-live="polite"
            >
              <span>Full field {duration(compactAb.controlMedianMs)}</span>
              <span>Active cells {duration(compactAb.candidateMedianMs)}</span>
              <strong>
                {compactAb.speedup.toFixed(2)}× <small>{compactAb.samples}× each</small>
              </strong>
              <span className="ab-spread">
                p95 {duration(compactAb.controlP95Ms)} → {duration(compactAb.candidateP95Ms)}
                {' · '}{compactAb.exactMesh ? 'exact mesh' : 'mismatch'}
              </span>
            </div>
          ) : null}

          {renderReadbackAb ? (
            <div
              className="ab-result"
              id="render-readback-ab-result"
              data-metrics={JSON.stringify({
                ...renderReadbackAb,
                outputTriangles: metrics?.outputTriangles,
                outputVolume: metrics?.outputVolume,
                closedManifold: metrics?.closedManifold,
              })}
              aria-live="polite"
            >
              <span>Field → CPU {duration(renderReadbackAb.controlMedianMs)}</span>
              <span>GPU mesh → CPU {duration(renderReadbackAb.candidateMedianMs)}</span>
              <strong>
                {renderReadbackAb.speedup.toFixed(2)}×{' '}
                <small>{renderReadbackAb.samples}× each</small>
              </strong>
              <span className="ab-spread">
                p95 {duration(renderReadbackAb.controlP95Ms)} →{' '}
                {duration(renderReadbackAb.candidateP95Ms)} · closed/count/volume match · canonical
                geometry differs
              </span>
            </div>
          ) : null}

          {validationAb ? (
            <div
              className="ab-result"
              id="validation-ab-result"
              data-metrics={JSON.stringify({
                ...validationAb,
                outputTriangles: metrics?.outputTriangles,
                outputVolume: metrics?.outputVolume,
                closedManifold: metrics?.closedManifold,
              })}
              aria-live="polite"
            >
              <span>Hash edges {duration(validationAb.controlMedianMs)}</span>
              <span>Sorted edges {duration(validationAb.candidateMedianMs)}</span>
              <strong>
                {validationAb.speedup.toFixed(2)}× <small>{validationAb.samples}× each</small>
              </strong>
              <span className="ab-spread">
                p95 {duration(validationAb.controlP95Ms)} →{' '}
                {duration(validationAb.candidateP95Ms)} · byte-identical mesh/report
              </span>
            </div>
          ) : null}

          {leafTriangleAb ? (
            <div
              className="ab-result"
              id="leaf-triangle-ab-result"
              data-metrics={JSON.stringify({
                ...leafTriangleAb,
                outputTriangles: metrics?.outputTriangles,
                outputVolume: metrics?.outputVolume,
                closedManifold: metrics?.closedManifold,
              })}
              aria-live="polite"
            >
              <span>Indexed {duration(leafTriangleAb.controlMedianMs)}</span>
              <span>Leaf packed {duration(leafTriangleAb.candidateMedianMs)}</span>
              <strong>
                {leafTriangleAb.speedup.toFixed(2)}× <small>{leafTriangleAb.samples}× each</small>
              </strong>
              <span className="ab-spread">
                p95 {duration(leafTriangleAb.controlP95Ms)} →{' '}
                {duration(leafTriangleAb.candidateP95Ms)}
                {' · '}{leafTriangleAb.exactMesh ? 'exact mesh' : 'mismatch'}
              </span>
            </div>
          ) : null}

          {previewSoupAb ? (
            <div
              className="ab-result resident-result"
              id="preview-soup-ab-result"
              data-metrics={JSON.stringify(previewSoupAb)}
              aria-live="polite"
            >
              <span>Welded {duration(previewSoupAb.controlMedianMsPerTick)}/tick</span>
              <span>
                {previewSoupAb.candidateTriangleSoup ? 'Stream' : 'Adaptive welded'}{' '}
                {duration(previewSoupAb.candidateMedianMsPerTick)}/tick
              </span>
              <strong>
                {previewSoupAb.speedup.toFixed(2)}× <small>{previewSoupAb.samples}× sessions</small>
              </strong>
              <span className="ab-spread">
                p95 {duration(previewSoupAb.controlP95MsPerTick)} →{' '}
                {duration(previewSoupAb.candidateP95MsPerTick)}
                {' · '}{previewSoupAb.ticksPerSample} ticks · exact geometry
              </span>
            </div>
          ) : null}

          <div className="metrics-list" aria-live="polite">
            <MetricRow
              label="Input triangles"
              value={integer(
                visualPreview
                  ? visualPreviewMetrics?.inputTriangles
                  : exactGpuPreview
                    ? previewMetrics?.inputTriangles
                    : metrics?.inputTriangles,
              )}
            />
            <MetricRow
              label="Output triangles"
              value={
                visualPreview
                  ? visualExactSurface
                    ? integer(visualPreviewMetrics?.outputTriangles)
                    : 'NOT BUILT'
                  : integer(
                      exactGpuPreview ? previewMetrics?.outputTriangles : metrics?.outputTriangles,
                    )
              }
            />
            <MetricRow
              label="Output volume"
              value={
                visualPreview
                  ? visualExactSurface
                    ? visualPreviewMetrics?.topologyValidated
                      ? decimal(visualPreviewMetrics.outputVolume)
                      : 'DEFERRED'
                    : 'IMAGE ONLY'
                  : exactGpuPreview && previewMetrics && !previewMetrics.topologyValidated
                  ? 'DEFERRED'
                  : decimal(exactGpuPreview ? previewMetrics?.outputVolume : metrics?.outputVolume)
              }
            />
            <MetricRow
              label={
                visualPreview
                  ? visualWorkLabel
                  : exactGpuPreview
                    ? 'Surface upload'
                    : 'Surface solve'
              }
              value={duration(
                visualPreview
                  ? visualPreviewMetrics?.totalMs
                  : exactGpuPreview
                    ? previewMetrics?.renderSubmitMs
                    : metrics?.kernelMs,
              )}
              accent
            />
            <MetricRow
              label={visualPreview ? 'Queue' : canvasPreview ? 'Submit' : 'Total'}
              value={duration(
                visualPreview
                  ? visualPreviewMetrics?.submitMs
                  : exactGpuPreview
                    ? previewMetrics?.totalMs
                    : metrics?.totalMs,
              )}
            />
            {!canvasPreview ? (
              <>
                <MetricRow label="Readback" value={duration(metrics?.readbackMs)} />
                <MetricRow label="Local split" value={duration(metrics?.extractionMs)} />
                <MetricRow label="Validate" value={duration(metrics?.validationMs)} />
              </>
            ) : null}
            <MetricRow label="Pose cache" value={cacheValue} resident={cacheValue !== 'MISS'} />
            <MetricRow
              label="Topology"
              value={
                visualPreview
                  ? visualExactSurface
                    ? visualPreviewMetrics?.topologyValidated
                      ? visualPreviewMetrics.closedManifold
                        ? 'CLOSED'
                        : 'OPEN'
                      : 'DEFERRED'
                    : 'IMAGE ONLY'
                  : exactGpuPreview
                  ? previewMetrics
                    ? previewMetrics.topologyValidated
                      ? previewMetrics.closedManifold
                        ? 'CLOSED'
                        : 'OPEN'
                      : 'DEFERRED'
                    : '—'
                  : metrics
                    ? metrics.closedManifold
                      ? 'CLOSED'
                      : `OPEN · B ${integer(metrics.boundaryEdges)} · NM ${integer(metrics.nonManifoldEdges)} · O ${integer(metrics.orientationConflicts)}`
                    : '—'
              }
              resident={
                visualPreview
                  ? Boolean(
                      visualExactSurface &&
                        visualPreviewMetrics?.topologyValidated &&
                        visualPreviewMetrics.closedManifold,
                    )
                  : exactGpuPreview
                  ? Boolean(
                      previewMetrics?.topologyValidated && previewMetrics.closedManifold,
                    )
                  : Boolean(metrics?.closedManifold)
              }
            />
          </div>
        </aside>
      </main>

      <section className="run-band" aria-label="Run status">
        <div className="run-band-status">
          <span className={`status-dot ${status}`} />
          <span>{statusText}</span>
        </div>
        <div className="run-band-metric">
          <span>
            {visualPreview
              ? visualWorkLabel
              : exactGpuPreview
                ? 'Surface upload'
                : 'Surface solve'}
          </span>
          <strong>
            {duration(
              visualPreview
                ? visualPreviewMetrics?.totalMs
                : exactGpuPreview
                  ? previewMetrics?.renderSubmitMs
                  : metrics?.kernelMs,
            )}
          </strong>
        </div>
        <div className="run-band-metric">
          <span>{visualPreview ? 'Queue' : canvasPreview ? 'Submit' : 'Total'}</span>
          <strong>
            {duration(
              visualPreview
                ? visualPreviewMetrics?.submitMs
                : exactGpuPreview
                  ? previewMetrics?.totalMs
                  : metrics?.totalMs,
            )}
          </strong>
        </div>
        <div className="run-band-metric cache-band">
          <span>Pose cache</span>
          <strong>{cacheValue}</strong>
        </div>
      </section>

      <section className="benchmark-drawer" id="benchmarks">
        <div className="drawer-heading">
          <span>
            Final 10,000-tick Surface benchmark · one-shot / p95 / p99 · × = Trueform ÷ lane ·
            Ryzen 7950X / RTX 4090
          </span>
          <ChevronIcon />
        </div>
        <div className="benchmark-grid" role="table" aria-label="PhotonMesh benchmarks">
          {finalBenchmarks.map((benchmark) => (
            <BenchmarkRow key={benchmark.name} benchmark={benchmark} />
          ))}
        </div>
        <p className="benchmark-note">
          PhotonMesh distributions use unique deterministic moving poses with zero result-cache
          hits. Trueform re-computes one fixed pair while reusing cached input policies. One-shot
          is the first real Boolean after separately measured immutable input preparation in both
          implementations. Every published output is closed with zero recorded topology defects.
        </p>
      </section>
    </div>
  )
}

function ControlGroup({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="control-group">
      <span className="control-label">{label}</span>
      {children}
    </div>
  )
}

function MetricRow({
  label,
  value,
  accent = false,
  resident = false,
}: {
  label: string
  value: string
  accent?: boolean
  resident?: boolean
}) {
  const className = resident ? 'resident' : accent ? 'accent' : ''
  return (
    <div className="metric-row">
      <span>{label}</span>
      <strong className={className}>{value}</strong>
    </div>
  )
}

function BenchmarkRow({ benchmark }: { benchmark: FinalBenchmark }) {
  if (benchmark.withheld) {
    return (
      <div className="benchmark-row benchmark-row-withheld" role="row">
        <div className="benchmark-row-heading" role="cell">
          <strong>{benchmark.name}</strong>
          <span>{benchmark.triangles}</span>
        </div>
        <span className="benchmark-withheld" role="cell">{benchmark.withheld}</span>
      </div>
    )
  }

  return (
    <div className="benchmark-row" role="row">
      <div className="benchmark-row-heading" role="cell">
        <strong>{benchmark.name}</strong>
        <span>{benchmark.triangles}</span>
      </div>
      <BenchmarkLane label="CPU Mesh" timing={benchmark.cpu?.timing} ratio={benchmark.cpu?.ratio} />
      <BenchmarkLane label="GPU→CPU" timing={benchmark.gpu?.timing} ratio={benchmark.gpu?.ratio} />
      <BenchmarkLane
        label="GPU Mesh · hybrid"
        timing={benchmark.preview?.timing}
        ratio={benchmark.preview?.ratio}
      />
      <BenchmarkLane label="Trueform cached" timing={benchmark.trueform} />
    </div>
  )
}

function BenchmarkLane({
  label,
  timing,
  ratio,
}: {
  label: string
  timing: string | undefined
  ratio?: string
}) {
  return (
    <div className="benchmark-lane" role="cell">
      <span>{label}</span>
      <strong>{timing ?? '—'}</strong>
      {ratio ? <small>{ratio}</small> : <small>baseline</small>}
    </div>
  )
}

function duration(value: number | undefined): string {
  return value === undefined || !Number.isFinite(value) || value < 0
    ? '—'
    : `${value.toFixed(2)} ms`
}

function integer(value: number | undefined): string {
  return value === undefined ? '—' : new Intl.NumberFormat('en-US').format(value)
}

function decimal(value: number | undefined): string {
  return value === undefined ? '—' : value.toFixed(6)
}

function residentTickLabel(scale: Scale): string {
  if (scale === 'giant') return '10×'
  if (scale === 'huge') return '100×'
  return '1K×'
}

function statusLabel(status: 'booting' | 'ready' | 'working' | 'error'): string {
  if (status === 'booting') return 'Booting'
  if (status === 'working') return 'Computing'
  if (status === 'error') return 'Error'
  return 'Ready'
}
