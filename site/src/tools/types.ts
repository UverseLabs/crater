export interface MeshData {
  positions: Float32Array;
  indices: Uint32Array;
}

/** What the page says about a mesh: edges that break it, its size and volume. */
export interface Facts {
  openEdges: number;
  nonManifoldEdges: number;
  /** Edges whose two faces disagree about which side is out. */
  flippedEdges: number;
  volume: number;
  area: number;
  min: [number, number, number];
  max: [number, number, number];
}

export const isClosed = (f: Facts) => f.openEdges === 0 && f.nonManifoldEdges === 0 && f.flippedEdges === 0;
export const triangles = (m: MeshData) => m.indices.length / 3;

import type { Look } from './look';

/** Every call the worker answers: the arguments and the reply of each. */
export interface Calls {
  open: [{ bytes: Uint8Array }, MeshData & { format: string }];
  weld: [{ mesh: MeshData }, MeshData];
  facts: [{ mesh: MeshData }, Facts];
  problems: [{ mesh: MeshData }, { edges: Uint32Array }];
  repair: [{ mesh: MeshData }, MeshData & { holesFilled: number; duplicatesRemoved: number; flipped: number }];
  /** Repair, then every other hole too. `rims` are the edges around what was closed. */
  seal: [{ mesh: MeshData }, MeshData & { holes: number; removed: number; flipped: number; rims: Uint32Array }];
  orient: [{ mesh: MeshData }, MeshData & { flipped: number }];
  simplify: [{ mesh: MeshData; ratio: number; fitted: boolean }, MeshData];
  remesh: [{ mesh: MeshData; edge: number; iterations: number }, MeshData];
  subdivide: [{ mesh: MeshData; levels: number; smooth: boolean }, MeshData];
  smooth: [{ mesh: MeshData; iterations: number }, MeshData];
  offset: [{ mesh: MeshData; distance: number }, MeshData & { embedded: boolean }];
  hollow: [{ mesh: MeshData; thickness: number }, MeshData & { embedded: boolean }];
  split: [{ mesh: MeshData; point: number[]; normal: number[]; cap: boolean }, { negative: MeshData; positive: MeshData }];
  components: [{ mesh: MeshData }, { ids: Uint32Array; count: number }];
  segment: [{ mesh: MeshData; angle: number }, { ids: Uint32Array; count: number }];
  /** What the view draws for a mesh. */
  look: [{ mesh: MeshData }, Look];
  /** `matrix` places the tool; the same tool elsewhere is much faster than another one. */
  boolean: [{ mesh: MeshData; tool: MeshData; operation: string; matrix?: number[] }, MeshData & { tool: Uint8Array }];
  hull: [{ mesh: MeshData }, MeshData];
  minkowski: [{ mesh: MeshData; tool: MeshData }, MeshData];
  align: [{ mesh: MeshData; target: MeshData; iterations: number }, { pose: Float32Array; iterations: number }];
  curvature: [{ mesh: MeshData }, { values: Float32Array }];
  creases: [{ mesh: MeshData; angle: number }, { edges: Uint32Array }];
  compare: [{ mesh: MeshData; target: MeshData }, { values: Float32Array }];
  slice: [{ mesh: MeshData; point: number[]; normal: number[] }, { segments: Float32Array }];
  primitive: [{ shape: Shape; size: number; detail: number }, MeshData];
  export: [{ mesh: MeshData; format: string }, { bytes: Uint8Array }];
}
export type CallName = keyof Calls;
export type Shape = 'cube' | 'sphere' | 'cylinder' | 'cone' | 'torus' | 'capsule' | 'plane';
