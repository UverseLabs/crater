let sharedBooleanWorker: Worker | undefined

export function createBooleanWorker(name = 'boolcompute-webgpu'): Worker {
  return new Worker(new URL('./boolean.worker.ts', import.meta.url), {
    type: 'module',
    name,
  })
}

/**
 * One worker owns the demo engine and any prepared query resources. Clients
 * multiplex through request IDs and do not acquire ownership of DemoEngine.
 */
export function getSharedBooleanWorker(): Worker {
  sharedBooleanWorker ??= createBooleanWorker()
  return sharedBooleanWorker
}
