import { useEffect, useRef } from 'react'

import type { ToolPosition } from '../types'

interface BooleanViewportProps {
  onToolMove: (position: ToolPosition) => void
  onCameraChange: (eye: ToolPosition, target: ToolPosition) => void
  resetSignal: number
  onPreviewAttach: (canvas: OffscreenCanvas, width: number, height: number) => void
  onPreviewResize: (width: number, height: number) => void
}

const INITIAL_TOOL_POSITION: ToolPosition = [0.55, 0.08, 0]
const INITIAL_EYE: ToolPosition = [3.4, 2.45, 4.2]
const TARGET: ToolPosition = [0, 0, 0]
const FOV_RADIANS = 38 * Math.PI / 180

interface OrbitState {
  yaw: number
  pitch: number
  radius: number
}

export function BooleanViewport({
  onToolMove,
  onCameraChange,
  resetSignal,
  onPreviewAttach,
  onPreviewResize,
}: BooleanViewportProps) {
  const mountRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const attachedRef = useRef(false)
  const moveHandlerRef = useRef(onToolMove)
  const cameraHandlerRef = useRef(onCameraChange)
  const attachRef = useRef(onPreviewAttach)
  const resizeRef = useRef(onPreviewResize)
  const orbitRef = useRef(initialOrbit())
  const orbitDragRef = useRef<{ pointerId: number; x: number; y: number } | null>(null)
  const cameraFrameRef = useRef<number | null>(null)
  const resetRef = useRef<() => void>(() => undefined)

  useEffect(() => {
    moveHandlerRef.current = onToolMove
    cameraHandlerRef.current = onCameraChange
    attachRef.current = onPreviewAttach
    resizeRef.current = onPreviewResize
  }, [onCameraChange, onPreviewAttach, onPreviewResize, onToolMove])

  useEffect(() => {
    const mount = mountRef.current
    const canvas = canvasRef.current
    if (!mount || !canvas) return

    const emitCamera = () => {
      if (cameraFrameRef.current !== null) return
      cameraFrameRef.current = window.requestAnimationFrame(() => {
        cameraFrameRef.current = null
        cameraHandlerRef.current(orbitEye(orbitRef.current), TARGET)
      })
    }

    if (!attachedRef.current && 'transferControlToOffscreen' in canvas) {
      const pixelRatio = Math.min(window.devicePixelRatio, 2)
      const width = Math.max(1, Math.round(mount.clientWidth * pixelRatio))
      const height = Math.max(1, Math.round(mount.clientHeight * pixelRatio))
      canvas.width = width
      canvas.height = height
      const offscreen = canvas.transferControlToOffscreen()
      attachedRef.current = true
      attachRef.current(offscreen, width, height)
      emitCamera()
    }

    const onPointerDown = (event: PointerEvent) => {
      if (event.button !== 0) return
      orbitDragRef.current = { pointerId: event.pointerId, x: event.clientX, y: event.clientY }
      canvas.setPointerCapture(event.pointerId)
      canvas.classList.add('orbiting')
      event.preventDefault()
    }
    const onPointerMove = (event: PointerEvent) => {
      const drag = orbitDragRef.current
      if (drag && drag.pointerId === event.pointerId) {
        const dx = event.clientX - drag.x
        const dy = event.clientY - drag.y
        drag.x = event.clientX
        drag.y = event.clientY
        orbitRef.current.yaw -= dx * 0.008
        orbitRef.current.pitch = clamp(orbitRef.current.pitch + dy * 0.006, -1.35, 1.35)
        emitCamera()
        return
      }
      if (event.buttons !== 0) return
      const position = projectPointerToBooleanPlane(event, canvas, orbitRef.current)
      if (position) moveHandlerRef.current(position)
    }
    const endOrbit = (event: PointerEvent) => {
      const drag = orbitDragRef.current
      if (!drag || drag.pointerId !== event.pointerId) return
      orbitDragRef.current = null
      canvas.classList.remove('orbiting')
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId)
    }
    const onWheel = (event: WheelEvent) => {
      orbitRef.current.radius = clamp(
        orbitRef.current.radius * Math.exp(event.deltaY * 0.0012),
        2.1,
        12,
      )
      emitCamera()
      event.preventDefault()
    }
    canvas.addEventListener('pointerdown', onPointerDown)
    canvas.addEventListener('pointermove', onPointerMove, { passive: true })
    canvas.addEventListener('pointerup', endOrbit)
    canvas.addEventListener('pointercancel', endOrbit)
    canvas.addEventListener('wheel', onWheel, { passive: false })

    const resize = () => {
      const pixelRatio = Math.min(window.devicePixelRatio, 2)
      resizeRef.current(
        Math.max(1, Math.round(mount.clientWidth * pixelRatio)),
        Math.max(1, Math.round(mount.clientHeight * pixelRatio)),
      )
    }
    const observer = new ResizeObserver(resize)
    observer.observe(mount)
    resize()

    resetRef.current = () => {
      orbitRef.current = initialOrbit()
      cameraHandlerRef.current(INITIAL_EYE, TARGET)
      moveHandlerRef.current(INITIAL_TOOL_POSITION)
    }

    return () => {
      observer.disconnect()
      canvas.removeEventListener('pointerdown', onPointerDown)
      canvas.removeEventListener('pointermove', onPointerMove)
      canvas.removeEventListener('pointerup', endOrbit)
      canvas.removeEventListener('pointercancel', endOrbit)
      canvas.removeEventListener('wheel', onWheel)
      if (cameraFrameRef.current !== null) window.cancelAnimationFrame(cameraFrameRef.current)
      resetRef.current = () => undefined
    }
  }, [])

  useEffect(() => {
    if (resetSignal > 0) resetRef.current()
  }, [resetSignal])

  return (
    <div className="viewport-mount" ref={mountRef}>
      <canvas
        className="gpu-preview-canvas active unified"
        ref={canvasRef}
        aria-label="WebGPU Boolean viewport"
      />
    </div>
  )
}

function initialOrbit(): OrbitState {
  const radius = Math.hypot(...INITIAL_EYE)
  return {
    radius,
    yaw: Math.atan2(INITIAL_EYE[0], INITIAL_EYE[2]),
    pitch: Math.asin(INITIAL_EYE[1] / radius),
  }
}

function orbitEye({ yaw, pitch, radius }: OrbitState): ToolPosition {
  const horizontal = Math.cos(pitch) * radius
  return [horizontal * Math.sin(yaw), radius * Math.sin(pitch), horizontal * Math.cos(yaw)]
}

function projectPointerToBooleanPlane(
  event: PointerEvent,
  canvas: HTMLCanvasElement,
  orbit: OrbitState,
): ToolPosition | null {
  const bounds = canvas.getBoundingClientRect()
  const ndcX = ((event.clientX - bounds.left) / Math.max(bounds.width, 1)) * 2 - 1
  const ndcY = 1 - ((event.clientY - bounds.top) / Math.max(bounds.height, 1)) * 2
  const eye = orbitEye(orbit)
  const forward = normalize([-eye[0], -eye[1], -eye[2]])
  const right = normalize([-forward[2], 0, forward[0]])
  const up = cross(right, forward)
  const tangent = Math.tan(FOV_RADIANS * 0.5)
  const aspect = bounds.width / Math.max(bounds.height, 1)
  const direction = normalize([
    forward[0] + right[0] * ndcX * tangent * aspect + up[0] * ndcY * tangent,
    forward[1] + right[1] * ndcX * tangent * aspect + up[1] * ndcY * tangent,
    forward[2] + right[2] * ndcX * tangent * aspect + up[2] * ndcY * tangent,
  ])
  if (Math.abs(direction[2]) < 1e-5) return null
  const distance = -eye[2] / direction[2]
  if (!(distance > 0)) return null
  return [
    clamp(eye[0] + direction[0] * distance, -1.15, 1.15),
    clamp(eye[1] + direction[1] * distance, -1, 1),
    0,
  ]
}

function normalize(vector: ToolPosition): ToolPosition {
  const length = Math.hypot(...vector) || 1
  return [vector[0] / length, vector[1] / length, vector[2] / length]
}

function cross(a: ToolPosition, b: ToolPosition): ToolPosition {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value))
}
