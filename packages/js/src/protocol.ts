import type { CraterErrorCode, LoadOptions, MeshData } from './types.ts';

/** A mesh on its way to the worker: the arrays go along the first time only. */
export interface MeshRef {
  $mesh: number;
  data?: MeshData;
}

export type Request =
  | { load: { wasm?: string | BufferSource | WebAssembly.Module } }
  | { id: number; method: string; args: unknown[] }
  | { forget: number };

export type Reply =
  | { ready: true }
  | { failed: string }
  | { id: number; value: unknown }
  | { id: number; error: { message: string; code: CraterErrorCode } };

/** An address relative to the page means something else inside the worker. */
export const forWorker = ({ wasm }: LoadOptions) => ({
  wasm: typeof wasm === 'string' || wasm instanceof URL ? new URL(wasm, globalThis.document?.baseURI ?? globalThis.location?.href).href : wasm,
});

/** Replaces every mesh in the arguments. */
export function mapMeshes(value: unknown, change: (value: object) => unknown): unknown {
  if (typeof value !== 'object' || value === null || ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return value;
  const changed = change(value);
  if (changed !== undefined) return changed;
  if (Array.isArray(value)) return value.map((item) => mapMeshes(item, change));
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, mapMeshes(item, change)]));
}

/** The buffers of a result, to hand over instead of copying. */
export function buffersOf(value: unknown, found = new Set<ArrayBuffer>()): Set<ArrayBuffer> {
  if (ArrayBuffer.isView(value)) {
    if (value.buffer instanceof ArrayBuffer) found.add(value.buffer);
  } else if (typeof value === 'object' && value !== null) {
    for (const item of Object.values(value)) buffersOf(item, found);
  }
  return found;
}
