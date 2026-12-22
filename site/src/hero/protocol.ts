// Messages between the hero and its worker (src/hero/hero.worker.ts).
import type { InitResult } from '../live/protocol';

/** Light bounced inside craters, as a fraction of the sun on the surface
 * around them (both renderers). */
export const BOUNCE = 0.14;

/** Where the Boolean's result goes: `resident` keeps it in GPU buffers and
 * draws it there; `gpu` reads it back; `cpu` runs on the CPU engine. */
export type HeroLane = 'resident' | 'gpu' | 'cpu';

/** One impactor as the Boolean cut it: the shape, its frame and its depth. */
export interface ResidentImpactor {
  code: number;
  size: number;
  centre: [number, number, number];
  /** Body space to shape frame, rows x, y (the surface normal), z. */
  rot: number[];
  /** Surface height on the axis, and the deepest point's height. */
  rim: number;
  floor: number;
  /** The visitor's morph parameters (e1, e2, taper), else zeros. */
  params: number[];
  /** 1: the visitor's tool (the cursor or a shape it placed), whose walls
   * open onto the Moon's interior (src/hero/interior.ts); 0: an automatic
   * crater, whose walls keep the surface's albedo. */
  core: number;
}

export interface GhostShape {
  code: number;
  data: Float32Array;
  indices: Uint32Array;
}

export interface GhostState {
  code: number;
  size: number;
  centre: [number, number, number];
  rot: number[];
  strength: number;
}

/** What the resident renderer needs to draw one frame, from the page. */
export interface FrameState {
  width: number;
  height: number;
  /** three.js matrices (column-major, GL clip depth). */
  view: number[];
  proj: number[];
  model: number[];
  camera: [number, number, number];
  sun: [number, number, number];
  time: number;
  grain: number;
  ghosts: GhostState[];
}

export interface RenderSettings {
  samples: number;
  ao: boolean;
  shadowMap: number;
  search: number;
  filter: number;
  octaves: number;
}

export type HeroRequest =
  /** `planner`: the resident lane plans in a helper worker (default; QA can
   * turn it off with ?heroPlanner=0 to compare). */
  | { op: 'open'; pkg: string; gpu: boolean; level: number; planner?: boolean }
  /** Rebuilds the body at another subdivision level (the engines stay). */
  | { op: 'level'; level: number }
  /** Hands the worker the canvas the resident lane draws into. */
  | { op: 'attach'; canvas: OffscreenCanvas; settings: RenderSettings }
  /** New render settings (a quality tier change). */
  | { op: 'settings'; settings: RenderSettings }
  /** The Moon's baked albedo map (src/hero/body.ts, `moonMap`), off the page's thread. */
  | { op: 'moon' }
  /** One Boolean: the body minus the tool mesh (the impactors' shells). */
  | {
      op: 'carve';
      positions: Float32Array;
      indices: Uint32Array;
      /** First tool triangle of each impactor, and the total at the end. */
      triangleStart: Uint32Array;
      impactors: ResidentImpactor[];
      lane: HeroLane;
      /** When the page took this cut (its pose sampled), absolute ms
       * (performance.timeOrigin + now): the start of the uniform clock. */
      sampled: number;
      /** Visitor shapes not sent before, for their ghosts on the GPU lane:
       * ghost code, interleaved unit-frame positions and normals, indices. */
      shapes?: GhostShape[];
    };

export interface OpenResult extends InitResult {
  bodyTriangles: number;
  level: number;
}

export interface CarveResult {
  /** Empty for the resident lane: the mesh stays on the GPU. */
  positions: Float32Array;
  normals: Float32Array;
  /** Occlusion per vertex, 0..255. */
  ao: Uint8Array;
  /** Crater walls (255) take light bounced inside the crater. */
  bounce: Uint8Array;
  indices: Uint32Array;
  triangles: number;
  /** Crater's work in the worker: the Boolean call alone; for the resident
   * lane, the plan (in its helper worker) and the GPU assembly's submission.
   * It steers the body's detail level. The readout shows the uniform clock
   * instead (cut taken to result on screen, src/hero/scene.ts). */
  ms: number;
  /** The worker's shading pass (normals, occlusion); not Crater's time. */
  shadeMs: number;
  /** Resident lane: the longest the Boolean held the worker (its drawing
   * waits that long). */
  blockMs?: number;
  /** Resident lane: the plan's own time in the helper worker. */
  planMs?: number;
  /** Resident lane: frames skipped so far because the GPU had its fill. */
  skipped?: number;
  level: number;
  lane: HeroLane;
}

export type HeroResponse = { id: number; ok: true; value: unknown } | { id: number; ok: false; error: string };

/** Unnumbered messages: frames to draw, and frames drawn. */
export type HeroFrameMessage = { frame: FrameState };
/** `presented`: when a frame went to the GPU (the worker's clock); `gpuMs`:
 * the GPU's time for an earlier frame, submission to completion (0: not
 * timed), for the quality governor. */
export type HeroPresented =
  | { presented: number; gpuMs: number }
  /** A resident result's first frame is on screen at `shown`; its cut was
   * taken at `sampled` (both absolute ms). `workMs`, `blockMs` and `planMs`
   * are that result's own times (trace only). With `fence` the worker has no
   * animation frames: `shown` is only when the GPU finished that frame, and
   * the page takes the stamp at its own next animation frame instead. */
  | { shown: number; sampled: number; workMs: number; blockMs: number; planMs: number; fence?: boolean }
  | { renderError: string; deviceLost?: boolean };
