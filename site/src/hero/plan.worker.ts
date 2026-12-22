/// <reference lib="webworker" />
// The GPU lane's planner: a helper worker that the hero worker starts. It
// runs Crater's exact Boolean plan (the CPU engine: broad phase, contacts,
// splitting, classification) for body − tool and hands the plan back packed
// in u32 words. The hero worker, which draws the GPU lane, only has the GPU
// assemble that plan into its render buffers, so its drawing never waits
// on the Boolean's host work.
/* eslint-disable @typescript-eslint/no-explicit-any */
let wasm: any;
let craters: any = null;

export type PlanRequest =
  /** Loads the engine with the body the hero worker draws (the same mesh). */
  | { op: 'open'; pkg: string; positions: Float32Array; indices: Uint32Array }
  /** Another body (a detail level change). */
  | { op: 'body'; positions: Float32Array; indices: Uint32Array }
  /** The plan of body − tool. */
  | { op: 'plan'; positions: Float32Array; indices: Uint32Array };

async function handle(req: PlanRequest): Promise<{ value: unknown; transfer?: Transferable[] }> {
  switch (req.op) {
    case 'open':
      if (!wasm) {
        wasm = await import(/* @vite-ignore */ `${req.pkg}crater_wasm.js`);
        await wasm.default({ module_or_path: `${req.pkg}crater_wasm_bg.wasm` });
      }
      craters?.free?.();
      craters = await wasm.SiteCraters.create(req.positions, req.indices, false);
      return { value: true };
    case 'body':
      craters.setBody(req.positions, req.indices);
      return { value: true };
    case 'plan': {
      const t0 = performance.now();
      const plan: Uint32Array = craters.plan(req.positions, req.indices);
      return { value: { plan, ms: performance.now() - t0 }, transfer: [plan.buffer] };
    }
  }
}

let queue = Promise.resolve();
self.onmessage = (event: MessageEvent<{ id: number; req: PlanRequest }>) => {
  const { id, req } = event.data;
  queue = queue.then(async () => {
    try {
      const { value, transfer } = await handle(req);
      (self as DedicatedWorkerGlobalScope).postMessage({ id, ok: true, value }, transfer ?? []);
    } catch (error) {
      (self as DedicatedWorkerGlobalScope).postMessage({ id, ok: false, error: String((error as Error)?.message ?? error) });
    }
  });
};
