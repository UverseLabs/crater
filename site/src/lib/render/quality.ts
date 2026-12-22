// Quality tiers for every render on the site, and the frame-time governor
// that moves between them.
//
//   high    desktop GPUs: 4x MSAA, screen-space occlusion, big shadow maps,
//           wide soft-shadow kernels, film grain.
//   medium  laptops, tablets, phones with headroom: 4x MSAA (cheap on tiled mobile GPUs), occlusion at half
//           resolution, smaller maps and kernels, pixel ratio capped at 1.5.
//   low     slow devices: no post-processing, the renderer tone-maps
//           directly, pixel ratio 1.
//
// The start tier is a guess from the device. The governor watches what the
// GPU spends on a frame (timer queries, where the browser offers them), so a
// busy main thread (a Boolean landing, a worker stall, wasm start-up) cannot
// push a Mac down to "low". Without timer queries (Safari) it watches the
// frame interval, and ignores any stretch in which the main thread had long
// tasks. It steps down only after several slow stretches in a row, and steps
// back up when the GPU has headroom again (or, without timers, by retrying
// after a cooldown that doubles each time the retry fails).

import type { WebGLRenderer } from 'three';

export type Tier = 'high' | 'medium' | 'low';

export interface TierSettings {
  /** Device pixel ratio cap. */
  pixelRatio: number;
  /** MSAA samples of the beauty pass (0: none). */
  samples: number;
  /** Screen-space ambient occlusion. */
  ao: boolean;
  /** Post-processing at all (tone mapping in a final pass, grain, AO). */
  post: boolean;
  /** Shadow-map edge in texels for plates and for the hero. */
  shadowMap: number;
  heroShadowMap: number;
  /** Soft shadows: blocker-search and filter taps. */
  shadowSearch: number;
  shadowFilter: number;
  /** Film grain amount in display units. */
  grain: number;
}

const SETTINGS: Record<Tier, TierSettings> = {
  high: { pixelRatio: 2, samples: 4, ao: true, post: true, shadowMap: 2048, heroShadowMap: 4096, shadowSearch: 16, shadowFilter: 32, grain: 0.022 },
  medium: { pixelRatio: 1.5, samples: 4, ao: true, post: true, shadowMap: 1024, heroShadowMap: 2048, shadowSearch: 8, shadowFilter: 16, grain: 0.018 },
  low: { pixelRatio: 1, samples: 0, ao: false, post: false, shadowMap: 1024, heroShadowMap: 1024, shadowSearch: 4, shadowFilter: 8, grain: 0 },
};

const ORDER: Tier[] = ['low', 'medium', 'high'];

/** `?quality=high|medium|low` pins a tier (and turns the governor off). */
function forcedTier(): Tier | null {
  const forced = new URLSearchParams(location.search).get('quality');
  return forced === 'high' || forced === 'medium' || forced === 'low' ? forced : null;
}

function guessTier(): Tier {
  const forced = forcedTier();
  if (forced) return forced;
  const coarse = matchMedia('(pointer: coarse)').matches;
  const narrow = matchMedia('(max-width: 900px)').matches;
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
  const cores = navigator.hardwareConcurrency ?? 8;
  if (memory <= 2 || cores <= 2) return 'low';
  if (coarse || narrow || memory <= 4 || cores <= 4) return 'medium';
  return 'high';
}

type Listener = (tier: Tier) => void;

/** GPU frame budget: 60 fps leaves 16.7 ms; the rest is the browser's. */
const GPU_SLOW_MS = 14;
/** A tier above must have this much headroom to be tried again (its cost is higher). */
const GPU_HEADROOM_MS = 6;
const WINDOW = 90;
const GPU_WINDOW = 60;
const SLOW_WINDOWS = 3;
const FAST_WINDOWS = 6;

class Governor {
  tier: Tier = guessTier();
  /** The best tier this device has shown it can hold; the start guess at first. */
  private ceiling: Tier = this.tier;
  private pinned = forcedTier() !== null;
  private listeners = new Set<Listener>();
  private window: number[] = [];
  private slowRuns = 0;
  private fastRuns = 0;
  /** Shader compiles, wasm start-up and first uploads stall the first frames. */
  private warmUntil = performance.now() + 6000;
  private changedAt = 0;
  private retryDelay = 30000;
  private failedRetries = 0;
  private probationUntil = 0;
  /** GPU ms accumulated since the last animated frame, and when a timer last reported. */
  private gpuAcc = 0;
  private gpuSeen = 0;
  /** Main-thread long tasks (ms) in the current window. */
  private longTaskMs = 0;
  private windowStart = performance.now();

  constructor() {
    try {
      new PerformanceObserver((list) => {
        for (const e of list.getEntries()) this.longTaskMs += e.duration;
      }).observe({ entryTypes: ['longtask'] });
    } catch {
      /* not supported (Safari, Firefox): the interval path has no such filter */
    }
  }

  get settings(): TierSettings {
    return SETTINGS[this.tier];
  }

  /** The settings the shaders were compiled for (they do not change later). */
  readonly compiled: TierSettings = SETTINGS[this.tier];

  onChange(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** GPU time of one draw, from a timer query (see `gpuTimer`). */
  addGpu(ms: number) {
    this.gpuAcc += ms;
    this.gpuSeen = performance.now();
  }

  /** One animated frame's interval in ms (rAF to rAF). Call once per frame. */
  sample(ms: number) {
    if (!(ms > 0) || ms > 250) return; // tab switches, debugger pauses
    if (performance.now() < this.warmUntil || this.pinned) {
      this.gpuAcc = 0;
      return;
    }
    const timed = performance.now() - this.gpuSeen < 1000;
    // With timer queries the measure is the GPU's own time for the frame.
    if (timed) {
      if (this.gpuAcc > 0) this.window.push(this.gpuAcc);
      this.gpuAcc = 0;
    } else this.window.push(ms);
    if (this.window.length < (timed ? GPU_WINDOW : WINDOW)) return;
    const sorted = [...this.window].sort((a, b) => a - b);
    this.window = [];
    const now = performance.now();
    const span = now - this.windowStart;
    this.windowStart = now;
    const busy = this.longTaskMs;
    this.longTaskMs = 0;
    let slow: boolean;
    let headroom = false;
    if (timed) {
      const median = sorted[sorted.length >> 1];
      slow = median > GPU_SLOW_MS;
      headroom = median < GPU_HEADROOM_MS;
    } else {
      // The 25th percentile: a few long frames are fine; a slow floor is not.
      // A stretch with main-thread long tasks says nothing about the GPU.
      if (busy > span * 0.1) return;
      slow = sorted[Math.floor(sorted.length * 0.25)] > 21;
    }
    if (slow) {
      this.fastRuns = 0;
      if (++this.slowRuns >= SLOW_WINDOWS) this.stepDown(timed);
      return;
    }
    this.slowRuns = 0;
    this.fastRuns++;
    if (this.tier === this.ceiling || now - this.changedAt < 15000) return;
    if (timed ? headroom && this.fastRuns >= FAST_WINDOWS : now - this.changedAt > this.retryDelay) this.stepUp();
  }

  private stepDown(timed: boolean) {
    this.slowRuns = 0;
    const index = ORDER.indexOf(this.tier);
    if (index === 0) return;
    if (performance.now() < this.probationUntil) {
      // The tier we just tried again did not hold: wait longer before the
      // next try, and stop trying after a few such failures.
      this.failedRetries++;
      this.retryDelay = Math.min(300000, this.retryDelay * 2);
      if (this.failedRetries >= 3) this.ceiling = ORDER[index - 1];
    }
    const why = timed ? `${GPU_SLOW_MS} ms of GPU time` : '21 ms';
    this.change(ORDER[index - 1], `frames on this device stay over ${why} at ${this.tier}`);
  }

  private stepUp() {
    this.fastRuns = 0;
    const next = ORDER[ORDER.indexOf(this.tier) + 1];
    if (!next || ORDER.indexOf(next) > ORDER.indexOf(this.ceiling)) return;
    this.probationUntil = performance.now() + 12000;
    this.change(next, 'frames have recovered');
  }

  private change(next: Tier, why: string) {
    console.info(`Crater renders at ${next} quality: ${why}`);
    this.tier = next;
    this.changedAt = performance.now();
    this.window = [];
    this.slowRuns = 0;
    for (const listener of this.listeners) listener(next);
  }
}

export const quality = new Governor();

/** A GPU timer on one WebGL context (EXT_disjoint_timer_query_webgl2). */
class GpuTimer {
  private pending: WebGLQuery[] = [];
  private active: WebGLQuery | null = null;
  constructor(
    private gl: WebGL2RenderingContext,
    private ext: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number },
  ) {}

  begin() {
    if (this.active || this.pending.length > 6) return;
    const query = this.gl.createQuery();
    if (!query) return;
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, query);
    this.active = query;
  }

  end() {
    const gl = this.gl;
    if (this.active) {
      gl.endQuery(this.ext.TIME_ELAPSED_EXT);
      this.pending.push(this.active);
      this.active = null;
    }
    while (this.pending.length) {
      const query = this.pending[0];
      if (!gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE)) break;
      this.pending.shift();
      if (!gl.getParameter(this.ext.GPU_DISJOINT_EXT)) quality.addGpu(Number(gl.getQueryParameter(query, gl.QUERY_RESULT)) / 1e6);
      gl.deleteQuery(query);
    }
  }
}

const timers = new WeakMap<WebGLRenderer, GpuTimer | null>();

/** The renderer's GPU timer, or null where the browser has no timer queries. */
export function gpuTimer(renderer: WebGLRenderer): GpuTimer | null {
  let timer = timers.get(renderer);
  if (timer === undefined) {
    const gl = renderer.getContext() as WebGL2RenderingContext;
    const ext = gl.getExtension?.('EXT_disjoint_timer_query_webgl2');
    timer = ext ? new GpuTimer(gl, ext) : null;
    timers.set(renderer, timer);
  }
  return timer;
}
