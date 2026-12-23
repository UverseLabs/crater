// The page's side of the geometry worker: promises, mesh reuse and cancelling.
import type { CallName, Calls, MeshData } from './types';
import type { WorkerReply } from './geometry.worker';

/** Mesh bytes the worker keeps between calls. */
const KEEP = 256 * 1024 * 1024;
const bytes = (m: MeshData) => m.positions.byteLength + m.indices.byteLength;

export class Cancelled extends Error {}

class Engine {
  private worker?: Worker;
  private pending = new Map<number, { resolve: (r: never) => void; reject: (e: Error) => void }>();
  private nextId = 1;
  private keys = new WeakMap<MeshData, number>();
  /** Meshes the worker holds, the one used last at the end. */
  private held = new Map<number, number>();

  private start(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('./geometry.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }: MessageEvent<WorkerReply>) => {
      const entry = this.pending.get(data.id);
      this.pending.delete(data.id);
      if ('error' in data) entry?.reject(new Error(data.error));
      else entry?.resolve({ value: data.value, ms: data.ms } as never);
    };
    worker.onerror = () => this.stop(new Error('The mesh engine could not start in this browser.'));
    return (this.worker = worker);
  }

  private stop(reason: Error) {
    this.worker?.terminate();
    this.worker = undefined;
    this.held.clear();
    for (const entry of this.pending.values()) entry.reject(reason);
    this.pending.clear();
  }

  /** Ends whatever runs; the next call starts a fresh worker. */
  cancel() {
    if (this.pending.size) this.stop(new Cancelled('Stopped.'));
  }

  private send(worker: Worker, mesh: MeshData): number {
    let key = this.keys.get(mesh);
    if (key === undefined) this.keys.set(mesh, (key = this.nextId++));
    if (!this.held.has(key)) worker.postMessage({ kind: 'mesh', key, mesh });
    this.held.delete(key);
    this.held.set(key, bytes(mesh));
    return key;
  }

  private trim(worker: Worker, used: Set<number>) {
    let total = [...this.held.values()].reduce((a, b) => a + b, 0);
    const drop: number[] = [];
    for (const [key, size] of this.held) {
      if (total <= KEEP) break;
      if (used.has(key)) continue;
      drop.push(key);
      total -= size;
    }
    for (const key of drop) this.held.delete(key);
    if (drop.length) worker.postMessage({ kind: 'drop', keys: drop });
  }

  call<K extends CallName>(name: K, args: Calls[K][0]): Promise<{ value: Calls[K][1]; ms: number }> {
    const worker = this.start();
    const sent: Record<string, unknown> = { ...args };
    const used = new Set<number>();
    for (const field of ['mesh', 'tool', 'target']) {
      if (!sent[field]) continue;
      const key = this.send(worker, sent[field] as MeshData);
      sent[field] = key;
      used.add(key);
    }
    this.trim(worker, used);
    const id = this.nextId++;
    const pkg = new URL('live/pkg/', document.baseURI).href;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as never, reject });
      worker.postMessage({ kind: 'call', id, pkg, name, args: sent });
    });
  }
}

export const engine = new Engine();

/** An error in words a visitor can act on. */
export function friendly(error: unknown, fileSize = Infinity): string {
  const message = error instanceof Error ? error.message : String(error);
  // A damaged file can claim billions of triangles; only a large file is truly too large.
  if (fileSize < 20 * 1024 * 1024 && /limit|format|parse|truncated|expected|invalid|detect|token|json/i.test(message)) return 'This file could not be read as a 3D model.';
  if (/limit|too large|memory|unreachable|allocation/i.test(message)) return 'This model is too large for the browser. The Rust library handles it.';
  if (/closed|watertight|boundary|manifold|orient|self.?intersect|embed/i.test(message)) return 'This needs a watertight model. Try Make watertight first.';
  return message.charAt(0).toUpperCase() + message.slice(1);
}
