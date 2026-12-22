import type {
  MeshResourceCommand,
  MeshResourceErrorCode,
  MeshResourceErrorDetails,
  MeshResourceEvent,
  MeshResourceId,
  MeshResourceInputBuffers,
  MeshResourceBuffers,
  MeshResourceRegistryMetrics,
  WorkerEvent,
} from '../types'
import {
  createBooleanWorker,
  getSharedBooleanWorker,
} from '../worker/sharedBooleanWorker'

export interface PreparedMeshResource extends MeshResourceRegistryMetrics {
  resourceId: MeshResourceId
  vertexCount: number
  triangleCount: number
  channelMask: number
  retainedBytes: number
  peakWorkspaceBytes: number
}

export class MeshResourceWorkerError extends Error {
  readonly code: MeshResourceErrorCode
  readonly stage: MeshResourceErrorDetails['stage']
  readonly resource?: string
  readonly required?: number
  readonly limit?: number
  readonly sourceIndex?: number

  constructor(details: MeshResourceErrorDetails) {
    super(details.message)
    this.name = 'MeshResourceWorkerError'
    this.code = details.code
    this.stage = details.stage
    this.resource = details.resource
    this.required = details.required
    this.limit = details.limit
    this.sourceIndex = details.sourceIndex
  }
}

type MeshResourceSuccessEvent = Exclude<
  MeshResourceEvent,
  { type: 'mesh-resource-error' }
>
type MeshResourceSuccessType = MeshResourceSuccessEvent['type']
type PendingRequest = {
  expected: MeshResourceSuccessType
  resolve: (event: MeshResourceSuccessEvent) => void
  reject: (reason: Error) => void
}

let nextMeshResourceRequestId = 1

/**
 * Promise API for complete indexed meshes retained by a worker.
 *
 * Creation inputs and transforms are consumed: every supplied typed array
 * must own its full `ArrayBuffer`, which is transferred and detached. Mesh
 * downloads are fresh caller-owned buffers and do not invalidate the retained
 * worker resource.
 */
export class MeshResourceWorkerClient {
  readonly #worker: Worker
  readonly #terminateOnDispose: boolean
  readonly #pending = new Map<number, PendingRequest>()
  readonly #pendingDrainWaiters = new Set<() => void>()
  readonly #resources = new Set<MeshResourceId>()
  #disposed = false
  #disposing = false
  #disposePromise: Promise<void> | undefined
  #failure: Error | undefined

  readonly #onMessage = (event: MessageEvent<WorkerEvent>): void => {
    const message = event.data
    if (!isMeshResourceEvent(message)) return
    const pending = this.#pending.get(message.requestId)
    if (!pending) return
    this.#pending.delete(message.requestId)
    if (message.type === 'mesh-resource-error') {
      pending.reject(new MeshResourceWorkerError(message.error))
      this.#notifyPendingDrained()
      return
    }
    if (message.type !== pending.expected) {
      pending.reject(
        new Error(
          `mesh resource worker protocol mismatch: expected ${pending.expected}, received ${message.type}`,
        ),
      )
      this.#notifyPendingDrained()
      return
    }
    pending.resolve(message)
    this.#notifyPendingDrained()
  }

  readonly #onMessageError = (): void => {
    this.#fail(new Error('mesh resource worker returned an unreadable message'))
  }

  readonly #onError = (event: ErrorEvent): void => {
    this.#fail(new Error(event.message || 'mesh resource worker failed'))
  }

  constructor(worker: Worker = getSharedBooleanWorker(), terminateOnDispose = false) {
    this.#worker = worker
    this.#terminateOnDispose = terminateOnDispose
    worker.addEventListener('message', this.#onMessage)
    worker.addEventListener('messageerror', this.#onMessageError)
    worker.addEventListener('error', this.#onError)
  }

  static createDedicated(): MeshResourceWorkerClient {
    return new MeshResourceWorkerClient(createBooleanWorker('boolcompute-mesh-resource'), true)
  }

  create(buffers: MeshResourceInputBuffers): Promise<PreparedMeshResource> {
    const normalized = completeMeshResourceBuffers(buffers)
    return this.#request(
      {
        type: 'mesh-resource-create',
        requestId: this.#requestId(),
        buffers: normalized,
      },
      'mesh-resource-created',
      transferInputBuffers(buffers),
    ).then((event) => {
      if (event.type !== 'mesh-resource-created') throw protocolTypeError(event.type)
      this.#resources.add(event.resourceId)
      return preparedResource(event)
    })
  }

  transform(
    resourceId: MeshResourceId,
    transform: Float32Array,
  ): Promise<PreparedMeshResource> {
    return this.#request(
      {
        type: 'mesh-resource-transform',
        requestId: this.#requestId(),
        resourceId,
        transform,
      },
      'mesh-resource-transformed',
      transferBuffers(transform),
    ).then((event) => {
      if (event.type !== 'mesh-resource-transformed') throw protocolTypeError(event.type)
      this.#resources.add(event.resourceId)
      return preparedResource(event)
    })
  }

  download(resourceId: MeshResourceId): Promise<MeshResourceBuffers> {
    return this.#request(
      {
        type: 'mesh-resource-download',
        requestId: this.#requestId(),
        resourceId,
      },
      'mesh-resource-downloaded',
    ).then((event) => {
      if (event.type !== 'mesh-resource-downloaded') throw protocolTypeError(event.type)
      return event.buffers
    })
  }

  async drop(resourceId: MeshResourceId): Promise<MeshResourceRegistryMetrics> {
    const event = await this.#request(
      { type: 'mesh-resource-drop', requestId: this.#requestId(), resourceId },
      'mesh-resource-dropped',
    )
    if (event.type !== 'mesh-resource-dropped') throw protocolTypeError(event.type)
    this.#resources.delete(resourceId)
    return {
      registryRetainedBytes: event.registryRetainedBytes,
      registryBudgetBytes: event.registryBudgetBytes,
    }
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
      this.#removeListeners()
      this.#worker.terminate()
      this.#rejectAll(new Error('mesh resource worker client was disposed'))
      this.#resources.clear()
      return
    }
    await this.#waitForPendingDrain()
    await Promise.allSettled(
      [...this.#resources].map((resourceId) => this.#dropDuringDispose(resourceId)),
    )
    this.#disposed = true
    this.#removeListeners()
    this.#rejectAll(new Error('mesh resource worker client was disposed'))
    this.#resources.clear()
  }

  async #dropDuringDispose(resourceId: MeshResourceId): Promise<void> {
    const event = await this.#request(
      {
        type: 'mesh-resource-drop',
        requestId: this.#requestId(true),
        resourceId,
      },
      'mesh-resource-dropped',
    )
    if (event.type !== 'mesh-resource-dropped') throw protocolTypeError(event.type)
    this.#resources.delete(resourceId)
  }

  #requestId(duringDispose = false): number {
    if (this.#disposed) throw new Error('mesh resource worker client is disposed')
    if (this.#disposing && !duringDispose) {
      throw new Error('mesh resource worker client is disposing')
    }
    if (this.#failure) throw this.#failure
    if (nextMeshResourceRequestId > Number.MAX_SAFE_INTEGER) {
      throw new Error('mesh resource worker request ID space exhausted')
    }
    return nextMeshResourceRequestId++
  }

  #request(
    command: MeshResourceCommand,
    expected: MeshResourceSuccessType,
    transfer: Transferable[] = [],
  ): Promise<MeshResourceSuccessEvent> {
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

  #removeListeners(): void {
    this.#worker.removeEventListener('message', this.#onMessage)
    this.#worker.removeEventListener('messageerror', this.#onMessageError)
    this.#worker.removeEventListener('error', this.#onError)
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

function completeMeshResourceBuffers(input: MeshResourceInputBuffers): MeshResourceBuffers {
  return {
    positions: input.positions,
    indices: input.indices,
    normals: input.normals ?? new Float32Array(),
    tangents: input.tangents ?? new Float32Array(),
    texCoords0: input.texCoords0 ?? new Float32Array(),
    colors0: input.colors0 ?? new Float32Array(),
    triangleMaterials: input.triangleMaterials ?? new Uint32Array(),
  }
}

function transferInputBuffers(input: MeshResourceInputBuffers): Transferable[] {
  return transferBuffers(
    input.positions,
    input.indices,
    ...(input.normals ? [input.normals] : []),
    ...(input.tangents ? [input.tangents] : []),
    ...(input.texCoords0 ? [input.texCoords0] : []),
    ...(input.colors0 ? [input.colors0] : []),
    ...(input.triangleMaterials ? [input.triangleMaterials] : []),
  )
}

function transferBuffers(...views: ArrayBufferView<ArrayBufferLike>[]): Transferable[] {
  const buffers: ArrayBuffer[] = []
  const seen = new Set<ArrayBuffer>()
  for (const view of views) {
    const buffer = view.buffer
    if (!(buffer instanceof ArrayBuffer)) {
      throw new TypeError('mesh resource worker inputs cannot use SharedArrayBuffer')
    }
    if (view.byteOffset !== 0 || view.byteLength !== buffer.byteLength) {
      throw new TypeError('mesh resource worker inputs must own their complete ArrayBuffer')
    }
    if (seen.has(buffer)) {
      throw new TypeError('mesh resource worker inputs must not share an ArrayBuffer')
    }
    seen.add(buffer)
    buffers.push(buffer)
  }
  return buffers
}

function preparedResource(
  event: Extract<
    MeshResourceSuccessEvent,
    { type: 'mesh-resource-created' | 'mesh-resource-transformed' }
  >,
): PreparedMeshResource {
  return {
    resourceId: event.resourceId,
    vertexCount: event.vertexCount,
    triangleCount: event.triangleCount,
    channelMask: event.channelMask,
    retainedBytes: event.retainedBytes,
    peakWorkspaceBytes: event.peakWorkspaceBytes,
    registryRetainedBytes: event.registryRetainedBytes,
    registryBudgetBytes: event.registryBudgetBytes,
  }
}

function isMeshResourceEvent(event: WorkerEvent): event is MeshResourceEvent {
  return event.type.startsWith('mesh-resource-')
}

function protocolTypeError(received: string): Error {
  return new Error(`unexpected mesh resource worker response: ${received}`)
}
