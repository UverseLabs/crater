// The page's side of the Crater worker. One worker serves every live plate;
// it starts (and the wasm loads, about 2 MB gzipped) only when the first plate goes live.
import { loadCMesh } from '../lib/cmesh';
import type { GpuCall, InitResult, Request, Response } from './protocol';

export interface Reply<T> {
  value: T;
  /** Crater's own time for the call, measured in the worker. */
  ms: number;
}

const pkgBase = () => new URL('../live/pkg/', document.baseURI).href;

let available: Promise<boolean> | undefined;

/** True when the wasm package was built into this site (`npm run wasm`). */
export function wasmAvailable(): Promise<boolean> {
  available ??= fetch(`${pkgBase()}crater_wasm.js`, { method: 'HEAD' })
    .then((r) => r.ok)
    .catch(() => false);
  return available;
}

class CraterClient extends EventTarget {
  private worker = new Worker(new URL('./crater.worker.ts', import.meta.url), { type: 'module' });
  private next = 1;
  private pending = new Map<number, { resolve: (r: Reply<unknown>) => void; reject: (e: Error) => void }>();
  private registered = new Set<string>();
  private readonly initialized: Promise<InitResult>;
  deviceLost = false;

  get ready(): Promise<InitResult> {
    return this.deviceLost ? Promise.resolve({ adapter: null, gpuIssue: 'lost' }) : this.initialized;
  }

  constructor() {
    super();
    this.worker.onmessage = (event: MessageEvent<Response>) => {
      const reply = event.data;
      // Request IDs start at one. Zero is reserved for asynchronous device loss.
      if (reply.id === 0 && !reply.ok) {
        this.deviceLost = true;
        this.dispatchEvent(new Event('devicelost'));
        return;
      }
      const entry = this.pending.get(reply.id);
      if (!entry) return;
      this.pending.delete(reply.id);
      if (reply.ok) entry.resolve({ value: reply.value, ms: reply.ms });
      else {
        if (/GPU device is unavailable: device lost/i.test(reply.error)) this.deviceLost = true;
        entry.reject(new Error(reply.error));
      }
    };
    this.initialized = this.call<InitResult>({ op: 'init', pkg: pkgBase() }).then((r) => r.value);
  }

  call<T>(req: Request, transfer: Transferable[] = []): Promise<Reply<T>> {
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (r: Reply<unknown>) => void, reject });
      this.worker.postMessage({ id, req }, transfer);
    });
  }

  /** Registers mesh arrays made on the page (a tool, a generated shape) once. */
  async registerArrays(name: string, positions: Float32Array, indices: Uint32Array): Promise<void> {
    if (this.registered.has(name)) return;
    this.registered.add(name);
    await this.call({ op: 'mesh', name, positions: positions.slice(), indices: indices.slice() });
  }

  /** A SiteMesh method on a registered mesh; resolves to Crater's result and time. */
  site<T>(name: string, call: string, ...args: unknown[]): Promise<Reply<T>> {
    return this.call<T>({ op: 'site', name, call, args });
  }

  /** A free site_ops function. */
  siteFn<T>(call: string, ...args: unknown[]): Promise<Reply<T>> {
    return this.call<T>({ op: 'site-fn', call, args });
  }

  /** The GPU → CPU form of a preview's call on a registered mesh (needs WebGPU). */
  gpu<T>(name: string, call: GpuCall, ...args: unknown[]): Promise<Reply<T>> {
    return this.call<T>({ op: 'gpu', name, call, args });
  }

  /** Sends a baked mesh (decoded positions, model units of the .cmesh) once. */
  async registerMesh(name: string, meshBase: string): Promise<void> {
    if (this.registered.has(name)) return;
    this.registered.add(name);
    const { positions, indices } = await meshArrays(name, meshBase);
    await this.call({ op: 'mesh', name, positions, indices });
  }
}

let client: CraterClient | undefined;
export function crater(): CraterClient {
  client ??= new CraterClient();
  return client;
}

/** Positions and indices of a baked mesh, in the plate's model space. */
export async function meshArrays(name: string, meshBase: string): Promise<{ positions: Float32Array; indices: Uint32Array }> {
  const mesh = await loadCMesh(`${meshBase}${name}.cmesh`);
  const geometry = mesh.geometry!;
  const attribute = geometry.getAttribute('position');
  const positions = new Float32Array(attribute.count * 3);
  for (let i = 0; i < attribute.count; i++) {
    positions[i * 3] = attribute.getX(i);
    positions[i * 3 + 1] = attribute.getY(i);
    positions[i * 3 + 2] = attribute.getZ(i);
  }
  const indices = new Uint32Array(geometry.getIndex()!.array as ArrayLike<number>);
  return { positions, indices };
}
