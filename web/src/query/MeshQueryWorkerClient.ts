import type {
  MeshQueryBuildStrategy,
  MeshQueryClosestPointsResult,
  MeshQueryCommand,
  MeshQueryEvent,
  MeshQueryFillRule,
  MeshQueryRaycastBatchResult,
  MeshQueryRegistryMetrics,
  MeshQueryResourceId,
  WorkerEvent,
} from '../types'
import {
  createBooleanWorker,
  getSharedBooleanWorker,
} from '../worker/sharedBooleanWorker'

export interface PreparedMeshQuery {
  resourceId: MeshQueryResourceId
  accelerationBytes: number
  sourceBytes: number
  retainedBytes: number
  estimatedRetainedBytes: number
  buildStrategy: MeshQueryBuildStrategy
  registryRetainedBytes: number
  registryBudgetBytes: number
}

export interface PointQueryOptions {
  fillRule: MeshQueryFillRule
  transform?: Float32Array
}

export interface ClassificationQueryOptions extends PointQueryOptions {
  surfaceTolerance: number
}

export interface RaycastBatchOptions {
  allHits?: boolean
  transform?: Float32Array
}

type QuerySuccessEvent = Exclude<MeshQueryEvent, { type: 'mesh-query-error' }>
type QuerySuccessType = QuerySuccessEvent['type']
type PendingRequest = {
  expected: QuerySuccessType
  resolve: (event: QuerySuccessEvent) => void
  reject: (reason: Error) => void
}

let nextRequestId = 1

/**
 * Promise API for reusable MeshQuery resources owned by a worker.
 *
 * Large typed-array arguments are consumed: their complete ArrayBuffers are
 * transferred to the worker and become detached in the caller. Requiring a
 * full-buffer view prevents an innocent subarray from transferring unrelated
 * caller data or forcing an implicit copy.
 */
export class MeshQueryWorkerClient {
  readonly #worker: Worker
  readonly #terminateOnDispose: boolean
  readonly #pending = new Map<number, PendingRequest>()
  readonly #pendingDrainWaiters = new Set<() => void>()
  readonly #resources = new Set<MeshQueryResourceId>()
  #disposed = false
  #disposing = false
  #disposePromise: Promise<void> | undefined
  #failure: Error | undefined

  readonly #onMessage = (event: MessageEvent<WorkerEvent>): void => {
    const message = event.data
    if (!isMeshQueryEvent(message)) return
    const pending = this.#pending.get(message.requestId)
    if (!pending) return
    this.#pending.delete(message.requestId)
    if (message.type === 'mesh-query-error') {
      pending.reject(new Error(message.message))
      this.#notifyPendingDrained()
      return
    }
    if (message.type !== pending.expected) {
      pending.reject(
        new Error(
          `MeshQuery worker protocol mismatch: expected ${pending.expected}, received ${message.type}`,
        ),
      )
      this.#notifyPendingDrained()
      return
    }
    pending.resolve(message)
    this.#notifyPendingDrained()
  }

  readonly #onMessageError = (): void => {
    this.#fail(new Error('MeshQuery worker returned an unreadable message'))
  }

  readonly #onError = (event: ErrorEvent): void => {
    this.#fail(new Error(event.message || 'MeshQuery worker failed'))
  }

  constructor(worker: Worker = getSharedBooleanWorker(), terminateOnDispose = false) {
    this.#worker = worker
    this.#terminateOnDispose = terminateOnDispose
    worker.addEventListener('message', this.#onMessage)
    worker.addEventListener('messageerror', this.#onMessageError)
    worker.addEventListener('error', this.#onError)
  }

  static createDedicated(): MeshQueryWorkerClient {
    return new MeshQueryWorkerClient(createBooleanWorker('boolcompute-mesh-query'), true)
  }

  async create(
    positions: Float32Array,
    indices: Uint32Array,
    strategy: MeshQueryBuildStrategy = 'trace-optimized',
  ): Promise<PreparedMeshQuery> {
    const event = await this.#request(
      {
        type: 'mesh-query-create',
        requestId: this.#requestId(),
        positions,
        indices,
        strategy,
      },
      'mesh-query-created',
      transferBuffers(positions, indices),
    )
    if (event.type !== 'mesh-query-created') throw protocolTypeError(event.type)
    this.#resources.add(event.resourceId)
    return {
      resourceId: event.resourceId,
      accelerationBytes: event.accelerationBytes,
      sourceBytes: event.sourceBytes,
      retainedBytes: event.retainedBytes,
      estimatedRetainedBytes: event.estimatedRetainedBytes,
      buildStrategy: event.buildStrategy,
      registryRetainedBytes: event.registryRetainedBytes,
      registryBudgetBytes: event.registryBudgetBytes,
    }
  }

  async drop(resourceId: MeshQueryResourceId): Promise<MeshQueryRegistryMetrics> {
    const event = await this.#request(
      { type: 'mesh-query-drop', requestId: this.#requestId(), resourceId },
      'mesh-query-dropped',
    )
    if (event.type !== 'mesh-query-dropped') throw protocolTypeError(event.type)
    this.#resources.delete(resourceId)
    return {
      registryRetainedBytes: event.registryRetainedBytes,
      registryBudgetBytes: event.registryBudgetBytes,
    }
  }

  closestPoints(
    resourceId: MeshQueryResourceId,
    points: Float32Array,
    transform?: Float32Array,
  ): Promise<MeshQueryClosestPointsResult> {
    if (transform) {
      return this.#closestPointsTransformed(resourceId, transform, points)
    }
    return this.#request(
      {
        type: 'mesh-query-closest-points',
        requestId: this.#requestId(),
        resourceId,
        points,
      },
      'mesh-query-closest-points-result',
      transferBuffers(points),
    ).then(closestResult)
  }

  signedDistances(
    resourceId: MeshQueryResourceId,
    points: Float32Array,
    options: PointQueryOptions,
  ): Promise<Float32Array> {
    if (options.transform) {
      const transform = options.transform
      return this.#request(
        {
          type: 'mesh-query-signed-distances-transformed',
          requestId: this.#requestId(),
          resourceId,
          transform,
          points,
          fillRule: options.fillRule,
        },
        'mesh-query-signed-distances-result',
        transferBuffers(transform, points),
      ).then(floatValuesResult)
    }
    return this.#request(
      {
        type: 'mesh-query-signed-distances',
        requestId: this.#requestId(),
        resourceId,
        points,
        fillRule: options.fillRule,
      },
      'mesh-query-signed-distances-result',
      transferBuffers(points),
    ).then(floatValuesResult)
  }

  containsPoints(
    resourceId: MeshQueryResourceId,
    points: Float32Array,
    options: PointQueryOptions,
  ): Promise<Uint8Array> {
    if (options.transform) {
      const transform = options.transform
      return this.#request(
        {
          type: 'mesh-query-contains-points-transformed',
          requestId: this.#requestId(),
          resourceId,
          transform,
          points,
          fillRule: options.fillRule,
        },
        'mesh-query-contains-points-result',
        transferBuffers(transform, points),
      ).then(byteValuesResult)
    }
    return this.#request(
      {
        type: 'mesh-query-contains-points',
        requestId: this.#requestId(),
        resourceId,
        points,
        fillRule: options.fillRule,
      },
      'mesh-query-contains-points-result',
      transferBuffers(points),
    ).then(byteValuesResult)
  }

  classifyPoints(
    resourceId: MeshQueryResourceId,
    points: Float32Array,
    options: ClassificationQueryOptions,
  ): Promise<Uint8Array> {
    if (options.transform) {
      const transform = options.transform
      return this.#request(
        {
          type: 'mesh-query-classify-points-transformed',
          requestId: this.#requestId(),
          resourceId,
          transform,
          points,
          fillRule: options.fillRule,
          surfaceTolerance: options.surfaceTolerance,
        },
        'mesh-query-classify-points-result',
        transferBuffers(transform, points),
      ).then(byteValuesResult)
    }
    return this.#request(
      {
        type: 'mesh-query-classify-points',
        requestId: this.#requestId(),
        resourceId,
        points,
        fillRule: options.fillRule,
        surfaceTolerance: options.surfaceTolerance,
      },
      'mesh-query-classify-points-result',
      transferBuffers(points),
    ).then(byteValuesResult)
  }

  raycastBatch(
    resourceId: MeshQueryResourceId,
    rays: Float32Array,
    options: RaycastBatchOptions = {},
  ): Promise<MeshQueryRaycastBatchResult> {
    const allHits = options.allHits ?? false
    if (options.transform) {
      const transform = options.transform
      return this.#request(
        {
          type: 'mesh-query-raycast-batch-transformed',
          requestId: this.#requestId(),
          resourceId,
          transform,
          rays,
          allHits,
        },
        'mesh-query-raycast-batch-result',
        transferBuffers(transform, rays),
      ).then(raycastResult)
    }
    return this.#request(
      {
        type: 'mesh-query-raycast-batch',
        requestId: this.#requestId(),
        resourceId,
        rays,
        allHits,
      },
      'mesh-query-raycast-batch-result',
      transferBuffers(rays),
    ).then(raycastResult)
  }

  dispose(): Promise<void> {
    this.#disposePromise ??= this.#dispose()
    return this.#disposePromise
  }

  async #dispose(): Promise<void> {
    if (this.#disposed) return
    this.#disposing = true
    if (this.#terminateOnDispose) {
      this.#disposed = true
      this.#worker.removeEventListener('message', this.#onMessage)
      this.#worker.removeEventListener('messageerror', this.#onMessageError)
      this.#worker.removeEventListener('error', this.#onError)
      this.#worker.terminate()
      this.#rejectAll(new Error('MeshQuery worker client was disposed'))
      this.#resources.clear()
      return
    }

    // A create request may already be building a resource that is not yet in
    // #resources. Keep listeners alive until every admitted request settles,
    // then post drops for the complete ownership set. New work is rejected by
    // #requestId while #disposing is true.
    await this.#waitForPendingDrain()
    const drops = [...this.#resources].map((resourceId) =>
      this.#dropDuringDispose(resourceId),
    )
    await Promise.allSettled(drops)
    this.#disposed = true
    this.#worker.removeEventListener('message', this.#onMessage)
    this.#worker.removeEventListener('messageerror', this.#onMessageError)
    this.#worker.removeEventListener('error', this.#onError)
    this.#rejectAll(new Error('MeshQuery worker client was disposed'))
    this.#resources.clear()
  }

  async #dropDuringDispose(resourceId: MeshQueryResourceId): Promise<void> {
    const event = await this.#request(
      {
        type: 'mesh-query-drop',
        requestId: this.#requestId(true),
        resourceId,
      },
      'mesh-query-dropped',
    )
    if (event.type !== 'mesh-query-dropped') throw protocolTypeError(event.type)
    this.#resources.delete(resourceId)
  }

  #closestPointsTransformed(
    resourceId: MeshQueryResourceId,
    transform: Float32Array,
    points: Float32Array,
  ): Promise<MeshQueryClosestPointsResult> {
    return this.#request(
      {
        type: 'mesh-query-closest-points-transformed',
        requestId: this.#requestId(),
        resourceId,
        transform,
        points,
      },
      'mesh-query-closest-points-result',
      transferBuffers(transform, points),
    ).then(closestResult)
  }

  #requestId(duringDispose = false): number {
    if (this.#disposed) throw new Error('MeshQuery worker client is disposed')
    if (this.#disposing && !duringDispose) {
      throw new Error('MeshQuery worker client is disposing')
    }
    if (this.#failure) throw this.#failure
    if (nextRequestId > Number.MAX_SAFE_INTEGER) {
      throw new Error('MeshQuery worker request ID space exhausted')
    }
    return nextRequestId++
  }

  #request(
    command: MeshQueryCommand,
    expected: QuerySuccessType,
    transfer: Transferable[] = [],
  ): Promise<QuerySuccessEvent> {
    return new Promise((resolve, reject) => {
      this.#pending.set(command.requestId, { expected, resolve, reject })
      try {
        this.#worker.postMessage(command, transfer)
      } catch (error) {
        this.#pending.delete(command.requestId)
        this.#notifyPendingDrained()
        reject(error instanceof Error ? error : new Error(String(error)))
      }
    })
  }

  #rejectAll(error: Error): void {
    for (const pending of this.#pending.values()) pending.reject(error)
    this.#pending.clear()
    this.#notifyPendingDrained()
  }

  #fail(error: Error): void {
    this.#failure ??= error
    this.#rejectAll(this.#failure)
  }

  #waitForPendingDrain(): Promise<void> {
    if (this.#pending.size === 0) return Promise.resolve()
    return new Promise((resolve) => this.#pendingDrainWaiters.add(resolve))
  }

  #notifyPendingDrained(): void {
    if (this.#pending.size !== 0) return
    for (const resolve of this.#pendingDrainWaiters) resolve()
    this.#pendingDrainWaiters.clear()
  }
}

function transferBuffers(...views: ArrayBufferView<ArrayBufferLike>[]): Transferable[] {
  const buffers: ArrayBuffer[] = []
  const seen = new Set<ArrayBuffer>()
  for (const view of views) {
    const buffer = view.buffer
    if (!(buffer instanceof ArrayBuffer)) {
      throw new TypeError('MeshQuery worker inputs cannot use SharedArrayBuffer')
    }
    if (view.byteOffset !== 0 || view.byteLength !== buffer.byteLength) {
      throw new TypeError('MeshQuery worker inputs must own their complete ArrayBuffer')
    }
    if (seen.has(buffer)) {
      throw new TypeError('MeshQuery worker inputs must not share an ArrayBuffer')
    }
    seen.add(buffer)
    buffers.push(buffer)
  }
  return buffers
}

function isMeshQueryEvent(event: WorkerEvent): event is MeshQueryEvent {
  return event.type.startsWith('mesh-query-')
}

function closestResult(event: QuerySuccessEvent): MeshQueryClosestPointsResult {
  if (event.type !== 'mesh-query-closest-points-result') throw protocolTypeError(event.type)
  return event
}

function raycastResult(event: QuerySuccessEvent): MeshQueryRaycastBatchResult {
  if (event.type !== 'mesh-query-raycast-batch-result') throw protocolTypeError(event.type)
  return event
}

function floatValuesResult(event: QuerySuccessEvent): Float32Array {
  if (event.type !== 'mesh-query-signed-distances-result') throw protocolTypeError(event.type)
  return event.values
}

function byteValuesResult(event: QuerySuccessEvent): Uint8Array {
  if (
    event.type !== 'mesh-query-contains-points-result' &&
    event.type !== 'mesh-query-classify-points-result'
  ) {
    throw protocolTypeError(event.type)
  }
  return event.values
}

function protocolTypeError(received: string): Error {
  return new Error(`unexpected MeshQuery worker response: ${received}`)
}
