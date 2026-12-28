// A live plate: Crater recomputes an operation every frame while its input
// animates, and the plate draws the result.
//
// - Autoplays when the tile scrolls into view; pauses off screen and when
//   the tab is hidden. The wasm loads only then.
// - Options (real API options of the operation, `params`) animate on their
//   own; under the docs preview they are controls, and hovering the preview
//   or the controls (a tap on touch) eases the animation to a stop and hands
//   them to the visitor. Only position-based operations (`pointer`) follow
//   the pointer; a drag turns the model.
// - Reduced motion: one still frame and a Play button.
// - Phones start on the baked plate with a "Run live" button.
// - Budget, in order: if a frame's compute misses it, the driver lowers its
//   resolution or sample count; then the plate recomputes only every 2nd, then
//   every 3rd frame (still rendering continuously); only past that, the
//   baked plate comes back, and the plate tries live again every few
//   seconds and resumes by itself when frames recover.
// - A small readout: time, mode, how far light travels meanwhile, "your device".
import type { Group } from 'three';
import type { Plate } from '../lib/plate';
import { timing } from './timing';
import { crater, wasmAvailable } from './client';
import { GPU_CUT_DECLINED, GPU_NO_DEFORMATION, LANE_NAMES, type GpuIssue, type Lane } from './protocol';
import { modePicker } from './modes';
import { ParamModel, ParamPanel, type ParamSpec, type ParamValues } from './params';

/** Pointer position over the tile, -1..1 on both axes, y up. A demo turns it
 * into a place on the model with `aim.ts`, because the view can be orbited. */
export interface PointerInput {
  x: number;
  y: number;
}

export interface LiveContext {
  plate: Plate;
  /** The tile or preview frame. */
  host: HTMLElement;
  /** The plate model's space (the .cmesh units); overlays go here. */
  model: Group;
  meshBase: string;
  gpu: boolean;
}

export interface LiveDriver {
  /** Modes this operation can draw live; GPU modes need WebGPU. */
  lanes: Lane[];
  /** Mode shown first when WebGPU is available. */
  preferred: Lane;
  /** Why GPU modes are unavailable for this model, if the browser supports WebGPU. */
  gpuHint?: string;
  /** A temporary restriction for the current settings, such as a capped split. */
  gpuBlocked?(params: ParamValues): string | undefined;
  resetView?(): void;
  open(ctx: LiveContext): Promise<void>;
  /** One animation step at time `t` (s) with the current option values;
   * pointer is null while autoplaying (and always for operations without
   * `pointer`). Returns Crater's ms for a new computation, 'cached' to keep
   * the current readout, cachedMs to restore a saved result, or null for animation. */
  step(t: number, lane: Lane, pointer: PointerInput | null, params: ParamValues): Promise<number | 'cached' | { cachedMs: number } | null>;
  /** The operation's options, shown as controls under the docs preview. */
  params?: ParamSpec[];
  /** Allow a compute-heavy GPU operation to start with a single solve. */
  pauseOnGpu?: boolean;
  timingHint?: string;
  /** Position is the point of the operation (a cutter, a ray, a probe): the
   * input follows the pointer. Otherwise the pointer only takes the controls. */
  pointer?: boolean;
  /** 'frame': recomputed every frame. 'cycle': once per loop of a one-shot
   * operation (cleanup, orientation …), with a new input each loop. */
  cadence?: 'frame' | 'cycle';
  /** Median compute budget in ms before degrading (default 12). */
  budget?: number;
  /** A click on the plate: perturb the input and run again. */
  poke?(): void;
  /** Animation time of the reduced-motion still frame (a loop's settled result). */
  stillTime?: number;
  /** Lowers per-frame work after a budget miss; false when it cannot. */
  degrade?(): boolean;
  /** Output mesh size, or the input surface size for a query. Excludes overlays. */
  triangleCount?: number;
  /** Additional details for this operation. */
  status?(): string;
  /** Turns the model on drag (tiles without orbit controls). */
  rotate?(radians: number): void;
  close(): void;
}

function triangleLabel(n: number): string {
  return `${n.toLocaleString('en-US')} ${n === 1 ? 'triangle' : 'triangles'}`;
}

/** Per-frame compute budget before the driver degrades (ms, median). */
const BUDGET: Record<Lane, number> = { cpu: 12, emit: 12, resident: 12 };
/** Seconds for playback to ease from still to full speed, and back. */
const RAMP = 0.8;
const smoothstep = (x: number) => x * x * (3 - 2 * x);
const SAMPLES = 15;
/** The update rate drops to every 2nd, then every 3rd frame before a replay. */
const MAX_SKIP = 3;
/** A replay (the last resort) tries live again after this long, then backs off. */
const PROBE_FIRST = 4000;
const PROBE_MAX = 30000;
const PROBE_FRAMES = 6;
/** Frames averaged in the readout, so it does not flicker. */
const SHOWN = 30;

/**
 * Every visible live plate and the hero share one frame budget: the Crater
 * compute (ms) they ask for per rendered frame, summed. When the sum is over,
 * the plate asking for the most gives way first - a coarser mesh or fewer
 * samples, then a lower update rate - and only past twice the budget does the
 * most expensive one show its replay. Off-screen plates are not running, so
 * they cost nothing.
 */
export const FRAME_BUDGET = 30;
const running = new Set<LivePlate>();
/** Loads from outside the plates (the hero's carve), ms per rendered frame. */
export const externalLoad = new Map<string, number>();
let lastRebalance = 0;

function totalLoad(): number {
  let sum = 0;
  for (const plate of running) sum += plate.load();
  for (const ms of externalLoad.values()) sum += ms;
  return sum;
}

/** The shared limit: never tighter than the budget of the heaviest plate running alone. */
function poolLimit(): number {
  let limit = FRAME_BUDGET * budgetScale();
  for (const plate of running) limit = Math.max(limit, plate.budgetMs());
  return limit;
}

function rebalance() {
  const now = performance.now();
  if (now - lastRebalance < 1200) return;
  const total = totalLoad();
  if (total <= poolLimit()) return;
  lastRebalance = now;
  const ranked = [...running].filter((p) => p.load() > 0).sort((a, b) => b.load() - a.load());
  for (const plate of ranked) if (plate.shed()) return;
  if (total > poolLimit() * 2 && ranked[0]) ranked[0].giveUp();
}

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const phone = matchMedia('(max-width: 640px), (pointer: coarse)');

/** QA: scales every budget (`?budgetScale=0.1` or `craterBudgetScale` at runtime) to exercise the degrade steps and the replay on a fast host. */
const budgetScale = (): number =>
  (globalThis as { craterBudgetScale?: number }).craterBudgetScale ?? (Number(new URLSearchParams(location.search).get('budgetScale')) || 1);

const ordinal = (n: number) => (n === 2 ? '2nd' : '3rd');

export interface LiveOptions {
  meshBase: string;
  /** Tiles turn the model on drag; the docs preview has orbit controls. */
  dragRotates: boolean;
  /** Home cards: still until hovered (or tapped), then playback eases in; leaving eases it out and holds. */
  hoverToPlay?: boolean;
  /** Where the option controls go (the docs preview); without it they animate unseen. */
  controls?: HTMLElement;
  viewer?: { modes: HTMLElement; status: HTMLElement };
  /** Shown at the top of the Options panel (the model picker); kept across driver swaps. */
  header?: HTMLElement;
  /** Called when the plate goes live (true) or shows the baked plate (false). */
  onLive?: (live: boolean) => void;
}

/** Seconds for the options' animation to ease to a stop under the pointer, and back. */
const HAND_OVER = 0.6;

export class LivePlate {
  private ui: HTMLElement;
  private readout: HTMLElement;
  private shownTriangles?: number;
  private lanesEl: HTMLElement;
  private button: HTMLButtonElement;
  private observer: IntersectionObserver;
  private inView = false;
  private state: 'idle' | 'opening' | 'live' | 'baked' | 'replay' = 'idle';
  /** Recompute every `skip`-th frame (1 = every frame); raised when over budget. */
  private skip = 1;
  private frames = 0;
  private probeTimer = 0;
  private probeDelay = PROBE_FIRST;
  private gpu = false;
  private gpuIssue?: GpuIssue;
  /** Hover-to-play: eased progress 0..1 (rate = smoothstep), where it is heading, the raw pointer. */
  private ramp = 0;
  private target = 0;
  private pointerRaw: PointerInput | null = null;
  private pointerAt = 0;
  private touchOn = false;
  private lastMs = 0;
  private runs = 0;
  private running = false;
  private paused = false;
  private pendingFrame = false;
  private busy = false;
  private rate = 0;
  private raf = 0;
  private last = 0;
  private t = 0;
  private lane: Lane = 'cpu';
  private lanes: Lane[] = [];
  private optionBlock?: string;
  private declinedAt = -1;
  private declineReason = '';
  private samples: number[] = [];
  /** Display window: compute ms and completion times of the last frames. */
  private shown: number[] = [];
  private stamps: number[] = [];
  private shownAt = 0;
  private pointer: PointerInput | null = null;
  private hoverTimer = 0;
  private dragging = false;
  private dragX = 0;
  private downX = 0;
  private downY = 0;
  private optedIn = false;
  private disposed = false;
  private cleanup: (() => void)[] = [];
  /** The options: values and their animation, and the docs controls. */
  private params: ParamModel;
  private panel: ParamPanel | undefined;
  /** Options animation, eased: 1 animates, 0 hands the controls over. */
  private auto = 1;
  private overHost = false;
  private overPanel = false;
  private manualTap = false;
  private computedVersion = -1;
  /** Driver swaps run one after another. */
  private swapping: Promise<void> = Promise.resolve();

  constructor(
    private host: HTMLElement,
    private plate: Plate,
    private driver: LiveDriver,
    private options: LiveOptions,
  ) {
    this.ui = document.createElement('div');
    this.ui.className = 'live-ui';
    this.ui.innerHTML = `
      <div class="live-lanes" role="group" aria-label="Mode" hidden></div>
      <button type="button" class="live-play" hidden></button>
      <p class="live-readout" aria-live="off" tabindex="0"></p>`;
    host.appendChild(this.ui);
    this.lanesEl = this.ui.querySelector('.live-lanes')!;
    this.readout = this.ui.querySelector('.live-readout')!;
    this.readout.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        this.readout.classList.add('tip-dismissed');
        event.stopPropagation();
        event.preventDefault();
      }
    });
    const reveal = () => this.readout.classList.remove('tip-dismissed');
    this.readout.addEventListener('pointerenter', reveal);
    this.readout.addEventListener('focus', reveal);
    this.button = this.ui.querySelector('.live-play')!;
    this.button.addEventListener('click', () => this.onButton());
    if (options.viewer) {
      options.viewer.modes.replaceChildren(this.lanesEl);
      options.viewer.status.replaceChildren(this.button, this.readout);
    }

    this.observer = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          this.inView = e.isIntersecting;
          this.update();
        }
      },
      { threshold: 0.2 },
    );
    this.params = new ParamModel(driver.params ?? []);
    this.mountPanel();
    this.observer.observe(host);
    const onVisibility = () => this.update();
    document.addEventListener('visibilitychange', onVisibility);
    this.cleanup.push(() => document.removeEventListener('visibilitychange', onVisibility));
    this.bindPointer();
  }

  /** The Options panel under the docs preview: the header (model picker) and one row per option. */
  private mountPanel() {
    const { controls, header } = this.options;
    const old = this.panel;
    this.panel = undefined;
    if (!controls || (!this.driver.params?.length && !header)) {
      old?.dispose();
      if (controls && old) controls.hidden = true;
      return;
    }
    this.panel = new ParamPanel(this.params, () => this.onParamInput(), header);
    if (old) {
      old.el.replaceWith(this.panel.el);
      old.dispose();
    } else controls.appendChild(this.panel.el);
    controls.hidden = false;
    const panelEl = this.panel.el;
    const enter = (e: PointerEvent) => {
      if (e.pointerType === 'mouse') this.overPanel = true;
      else this.manualTap = true;
      this.syncManual();
    };
    const leave = (e: PointerEvent) => {
      if (e.pointerType === 'mouse') this.overPanel = false;
      this.syncManual();
    };
    panelEl.addEventListener('pointerenter', enter);
    panelEl.addEventListener('pointerdown', enter);
    panelEl.addEventListener('pointerleave', leave);
    panelEl.addEventListener('focusin', () => this.syncManual());
    panelEl.addEventListener('focusout', () => setTimeout(() => this.syncManual()));
    this.syncManual();
  }

  /**
   * Another driver for the same operation (the visitor picked another
   * model): the clock, the mode and the option values carry over where the
   * options match, and the animation continues.
   */
  swapDriver(next: LiveDriver): Promise<void> {
    this.swapping = this.swapping.then(() => this.swap(next));
    return this.swapping;
  }

  private async swap(next: LiveDriver) {
    while (!this.disposed && (this.busy || this.state === 'opening')) await new Promise((r) => setTimeout(r, 16));
    if (this.disposed) return;
    const live = this.state === 'live';
    this.busy = true;
    try {
      if (live) {
        this.driver.close();
        this.readout.textContent = 'Loading…';
        this.readout.removeAttribute('aria-description');
      }
      this.driver = next;
      this.shownTriangles = undefined;
      this.declinedAt = -1;
      this.adoptParams(next.params ?? []);
      this.samples = [];
      this.shown = [];
      this.stamps = [];
      this.skip = 1;
      this.runs = 0;
      if (live) {
        await this.openDriver();
        const lanes = next.lanes.filter((l) => l === 'cpu' || this.gpu);
        if (!lanes.length) throw new Error('needs WebGPU');
        this.lanes = lanes;
        if (!lanes.includes(this.lane)) this.lane = this.gpu && lanes.includes(next.preferred) ? next.preferred : lanes[0];
        if (this.disposed) {
          next.close();
          return;
        }
        this.lanesEl.hidden = true;
        this.renderLanes();
      }
    } catch (error) {
      console.info('Crater live preview stays baked:', (error as Error).message);
      this.busy = false;
      this.fallBack();
      return;
    } finally {
      this.busy = false;
    }
    this.computedVersion = -1;
    if (live && !this.running && !this.disposed) void this.compute(this.t);
  }

  /** New option specs: keep the model when the keys match, else carry the shared values over. */
  private adoptParams(specs: ParamSpec[]) {
    const same = specs.length === this.params.specs.length && specs.every((s, i) => s.key === this.params.specs[i].key && s.period === this.params.specs[i].period);
    if (same) return;
    const old = this.params.values;
    this.params = new ParamModel(specs);
    for (const s of specs) if (s.key in old && typeof old[s.key] === typeof s.value) this.params.set(s.key, old[s.key]);
    this.mountPanel();
  }

  private setLive(on: boolean) {
    this.host.classList.toggle('is-live', on);
    this.options.onLive?.(on);
  }

  // ------------------------------------------------------------- lifecycle

  private async update() {
    if (this.disposed) return;
    const visible = this.inView && !document.hidden;
    if (!visible) {
      clearTimeout(this.probeTimer);
      return this.stop();
    }
    if (this.state === 'replay') return this.scheduleProbe();
    if (this.state === 'idle') {
      if (phone.matches && !this.optedIn && !this.options.hoverToPlay && !this.options.viewer) {
        this.showReplay();
        return this.showButton('Run live');
      }
      await this.open();
    }
    if (this.state !== 'live') return;
    if (this.options.hoverToPlay) {
      if (!this.running) this.rest(true);
      // The pointer was already over the card while it opened: play.
      if (this.host.matches(':hover')) this.setTarget(1);
      return;
    }
    if (this.paused) return;
    if (reducedMotion.matches && !this.optedIn) {
      this.showButton('Play');
      return this.still();
    }
    this.start();
  }

  private readonly handleDeviceLoss = () => {
    if (this.disposed) return;
    this.gpu = false;
    this.gpuIssue = 'lost';
    if (this.state !== 'live' || !this.lanes.includes('cpu')) return;
    this.lanes = ['cpu'];
    if (this.lane !== 'cpu') this.selectLane('cpu');
    this.renderLanes();
  };

  private async open() {
    this.state = 'opening';
    if (!(await wasmAvailable())) {
      this.state = 'baked';
      this.showReplay();
      return;
    }
    try {
      const client = crater();
      const { adapter, gpuIssue } = await client.ready;
      if (this.disposed) return;
      client.addEventListener('devicelost', this.handleDeviceLoss);
      const gpu = adapter !== null && !client.deviceLost;
      this.gpu = gpu;
      this.gpuIssue = gpuIssue;
      // A driver may only know the available modes after inspecting the chosen mesh.
      await this.openDriver();
      this.lanes = this.driver.lanes.filter((l) => l === 'cpu' || this.gpu);
      if (!this.lanes.length) throw new Error('needs WebGPU');
      this.lane = gpu && this.lanes.includes(this.driver.preferred) ? this.driver.preferred : this.lanes[0];
      if (this.disposed) {
        // Disposed while opening (the visitor moved on): undo the driver's scene changes.
        this.driver.close();
        return;
      }
      this.state = 'live';
      this.renderLanes();
      this.setLive(true);
    } catch (error) {
      console.info('Crater live preview stays baked:', (error as Error).message);
      this.fallBack();
    }
  }

  private async openDriver() {
    const { group } = await this.plate.model;
    if (this.disposed) return;
    await this.driver.open({ plate: this.plate, host: this.host, model: group, meshBase: this.options.meshBase, gpu: this.gpu });
  }

  /**
   * Last resort: even degraded, every 3rd frame is over budget. Show the
   * baked plate, labelled, and try live again later (see `probe`).
   */
  private replay() {
    this.state = 'replay';
    this.stop();
    try {
      this.driver.close();
    } catch {
      /* already closed */
    }
    this.setLive(false);
    this.showReplay();
    this.plate.setTurntable(true);
    this.scheduleProbe();
  }

  private scheduleProbe() {
    if (this.state !== 'replay' || this.disposed) return;
    clearTimeout(this.probeTimer);
    this.probeTimer = window.setTimeout(() => void this.probe(), this.probeDelay);
  }

  /** Opens the driver again and times a few frames; live resumes when they fit. */
  private async probe() {
    if (this.state !== 'replay' || this.disposed || !this.inView || document.hidden) return;
    this.state = 'opening';
    const times: number[] = [];
    try {
      await this.openDriver();
      // Reopening can change the available renderer, even on the same model.
      this.lanes = this.driver.lanes.filter(l => l === 'cpu' || this.gpu);
      if (!this.lanes.length) throw new Error('needs WebGPU');
      if (!this.lanes.includes(this.lane)) this.lane = this.lanes[0];
      if (this.gpuBlock()) this.lane = 'cpu';
      for (let i = 0; i < PROBE_FRAMES && !this.disposed; i++) {
        const ms = await this.driver.step(this.t + i * 0.033, this.lane, null, this.params.values);
        if (typeof ms === 'number') times.push(ms);
      }
    } catch (error) {
      console.info('Crater live probe failed:', (error as Error).message);
    }
    if (this.disposed) {
      try {
        this.driver.close();
      } catch {
        /* closed */
      }
      return;
    }
    const sorted = times.sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1] ?? Infinity;
    const limit = this.budgetMs() * MAX_SKIP;
    if (median <= limit) {
      console.info(`Crater live preview resumes: ${median.toFixed(1)} ms per frame`);
      this.state = 'live';
      this.skip = MAX_SKIP;
      this.samples = [];
      this.shown = [];
      this.stamps = [];
      this.probeDelay = PROBE_FIRST;
      this.renderLanes();
      this.setLive(true);
      void this.update();
      return;
    }
    try {
      this.driver.close();
    } catch {
      /* closed */
    }
    this.state = 'replay';
    this.probeDelay = Math.min(PROBE_MAX, this.probeDelay * 2);
    this.scheduleProbe();
  }

  private fallBack() {
    this.state = 'baked';
    this.stop();
    try {
      this.driver.close();
    } catch {
      /* already closed */
    }
    this.setLive(false);
    this.showReplay();
    this.lanesEl.hidden = true;
    this.button.hidden = true;
    this.plate.setTurntable(true);
  }

  /** The baked plate is playing: say so, and never show a timing for it. */
  private showReplay() {
    this.lanesEl.hidden = true;
    this.button.hidden = true;
    this.readout.innerHTML =
      '<span class="live-figures">replay</span><span class="live-context">Crater’s output, baked natively · no timing</span>';
    this.readout.setAttribute('aria-description', 'A recording of Crater’s output. No live calculation is running.');
  }

  private start() {
    if (this.running || this.state !== 'live') return;
    this.running = true;
    running.add(this);
    this.button.hidden = this.options.hoverToPlay || !(this.options.viewer || reducedMotion.matches || phone.matches);
    if (!this.button.hidden) this.showButton('Pause');
    this.plate.setIdle(false);
    this.plate.setTurntable(!this.pointer);
    this.last = 0;
    this.stamps = [];
    this.raf = requestAnimationFrame((n) => this.tick(n));
  }

  private stop() {
    this.running = false;
    running.delete(this);
    cancelAnimationFrame(this.raf);
  }

  /** Reduced motion: one recompute, no animation. */
  private still() {
    this.plate.setTurntable(false);
    this.t = this.driver.stillTime ?? 0;
    this.requestFrame();
  }

  // ------------------------------------------------------ hover to play

  /** The card at rest: the first frame, drawn once, nothing running. */
  private rest(first = false) {
    this.stop();
    this.plate.setTurntable(false);
    this.plate.setTurntableRate(0);
    this.plate.setIdle(true);
    this.rate = 0;
    this.host.dataset.rate = '0.00';
    if (first && this.runs === 0 && !this.busy) {
      this.t = this.driver.stillTime ?? 0;
      void this.compute(this.t);
    }
    this.idleReadout();
  }

  private idleReadout() {
    if (this.runs) return this.showReadout(true);
    const verb = phone.matches || matchMedia('(pointer: coarse)').matches ? 'tap' : 'hover';
    this.readout.innerHTML =
      `<span class="live-figures">${verb} to run</span>` +
      `<span class="live-context">${LANE_NAMES[this.lane]} · live in your browser</span>`;
    this.readout.classList.add('is-idle');
  }

  /** Hover or tap: ease playback in (1) or out (0). */
  private setTarget(goal: 0 | 1) {
    if (this.state !== 'live' || this.target === goal) return;
    this.target = goal;
    if (reducedMotion.matches) {
      // No motion: a static before / after, no ramp.
      if (this.driver.stillTime !== undefined) void this.compute(goal ? this.driver.stillTime : 0);
      return;
    }
    if (goal === 0 && this.pointer) {
      // Steered by the pointer: the input already stands still, so hold here.
      this.ramp = 0;
      this.pointer = null;
      this.pointerRaw = null;
      this.rest();
      return;
    }
    if (goal === 1) this.readout.classList.remove('is-idle');
    if (!this.running && this.state === 'live') {
      this.plate.setIdle(false);
      this.start();
    }
  }

  private onButton() {
    if (this.running) {
      this.pause();
      // A control may have changed while the previous frame was computing.
      if (this.computedVersion !== this.params.version) this.requestFrame();
      return;
    }
    this.paused = false;
    this.optedIn = true;
    this.manualTap = false;
    this.syncManual();
    void this.update();
  }

  private showButton(label: string) {
    this.button.hidden = false;
    this.button.dataset.playing = String(label === 'Pause');
    this.button.textContent = label;
  }

  // ------------------------------------------------------------- frames

  private tick(now: number) {
    if (!this.running) return;
    const dt = this.last ? Math.min(0.05, (now - this.last) / 1000) : 0;
    // The eases (hover to play, the hand-over) run on wall-clock time, so a
    // slow device still stops and resumes within their stated seconds; only
    // the animation clock is clamped per frame.
    const wall = this.last ? Math.min(0.25, (now - this.last) / 1000) : 0;
    this.last = now;
    let stride = 1;
    if (this.options.hoverToPlay) {
      // Eased: the clock runs at smoothstep(ramp) of full speed; at low rates
      // the compute updates less often. Fully eased out, the card holds.
      const step = wall / RAMP;
      this.ramp = this.target ? Math.min(1, this.ramp + step) : Math.max(0, this.ramp - step);
      this.rate = smoothstep(this.ramp);
      this.plate.setTurntableRate(this.rate);
      this.host.dataset.rate = this.rate.toFixed(2); // read by QA
      // Once at full speed the pointer steers while it moves; held still, the card keeps playing.
      this.pointer = this.target && this.ramp >= 1 && performance.now() - this.pointerAt < 900 ? this.pointerRaw : null;
      this.plate.setTurntable(!this.pointer);
      if (!this.target && this.ramp === 0) {
        this.rest();
        return;
      }
      if (!this.pointer) this.t += dt * this.rate;
      this.params.advance(dt * this.rate);
      stride = this.rate < 0.35 ? 3 : this.rate < 0.7 ? 2 : 1;
    } else {
      if (!this.pointer) this.t += dt;
      // Hovered: the options' animation eases to a stop; it resumes the same way.
      const goal = this.manual() ? 0 : 1;
      this.auto = goal ? Math.min(1, this.auto + wall / HAND_OVER) : Math.max(0, this.auto - wall / HAND_OVER);
      this.host.dataset.auto = this.auto.toFixed(2); // read by QA
      this.params.advance(dt * smoothstep(this.auto));
    }
    this.panel?.sync();
    this.syncLaneOptions();
    // Over budget: recompute only every `skip`-th frame; the rest still render.
    if (!this.busy && this.frames++ % (this.skip * stride) === 0) void this.compute(this.t);
    this.raf = requestAnimationFrame((n) => this.tick(n));
  }

  private async compute(t: number) {
    if (this.busy) {
      this.pendingFrame = true;
      return;
    }
    this.busy = true;
    const lane = this.lane;
    try {
      this.computedVersion = this.params.version;
      const ms = await this.driver.step(t, lane, this.driver.pointer ? this.pointer : null, this.params.values);
      if (this.disposed || this.state !== 'live' || lane !== this.lane) return;
      this.plate.invalidate();
      if (ms == null || ms === 'cached') {
        // A before/after animation can swap meshes without another timed solve.
        this.refreshCount();
        return;
      }
      if (typeof ms === 'object') {
        this.runs++;
        this.lastMs = ms.cachedMs;
        return this.showReadout(true);
      }
      this.lastMs = ms;
      this.runs++;
      if (this.driver.cadence === 'cycle' || (this.options.hoverToPlay && !this.running)) return this.showReadout(true);
      this.samples.push(ms);
      if (this.samples.length > SAMPLES) this.samples.shift();
      this.shown.push(ms);
      this.stamps.push(performance.now());
      if (this.shown.length > SHOWN) this.shown.shift();
      if (this.stamps.length > SHOWN + 1) this.stamps.shift();
      this.showReadout();
      this.checkBudget();
    } catch (error) {
      if (this.disposed || lane !== this.lane) return;
      if (lane !== 'cpu' && this.lanes.includes('cpu')) {
        // Zero displacement is input-specific. Keep the device available as the handles move.
        if ((error as Error).message === GPU_NO_DEFORMATION) {
          this.selectLane('cpu');
          this.renderLanes();
          return;
        }
        const message = (error as Error).message ?? '';
        const prefix = 'GPU preview unavailable: ';
        if (message === GPU_CUT_DECLINED || message.startsWith(prefix)) {
          this.declineReason = message === GPU_CUT_DECLINED ? message : message.slice(prefix.length);
          this.declinedAt = this.computedVersion;
          this.selectLane('cpu');
          this.renderLanes();
          return;
        }
        // A failed direct renderer need not disable GPU readback.
        if (crater().deviceLost) {
          this.gpu = false;
          this.gpuIssue = 'lost';
          this.lanes = ['cpu'];
        } else {
          this.lanes = this.lanes.filter(l => l !== lane);
        }
        this.selectLane('cpu');
        this.renderLanes(this.driver.lanes.includes('resident') ? this.driver.gpuHint : undefined);
        console.info('Crater switched to CPU:', (error as Error).message);
      } else {
        console.info('Crater live preview stays baked:', (error as Error).message);
        this.fallBack();
      }
    } finally {
      this.busy = false;
      if (this.pendingFrame) {
        this.pendingFrame = false;
        this.requestFrame();
      }
    }
  }

  /** Crater ms this plate asks of each rendered frame (median over its update rate). */
  load(): number {
    return this.running && this.samples.length >= 3 ? this.median() / this.skip : 0;
  }

  /** One step of relief for the shared budget; false when nothing is left to give. */
  shed(): boolean {
    if (this.state !== 'live') return false;
    if (this.driver.degrade?.()) {
      console.info('Crater live preview lowers its resolution: the visible plates are over the shared frame budget');
      this.samples = [];
      return true;
    }
    if (this.skip < MAX_SKIP) {
      this.skip++;
      console.info(`Crater live preview updates every ${ordinal(this.skip)} frame: the visible plates are over the shared frame budget`);
      this.samples = [];
      return true;
    }
    return false;
  }

  /** Everything is already lowered and the sum is still far over: replay this one. */
  giveUp() {
    if (this.state !== 'live') return;
    if (this.lane === 'cpu' && this.lanes.length > 1) return;
    console.info('Crater live preview replays: the visible plates are far over the shared frame budget');
    this.replay();
  }

  budgetMs(): number {
    return (this.driver.budget ?? BUDGET[this.lane]) * budgetScale();
  }

  private median(): number {
    const sorted = [...this.samples].sort((a, b) => a - b);
    return sorted[sorted.length >> 1] ?? 0;
  }

  private checkBudget() {
    if (this.samples.length < SAMPLES) return;
    rebalance();
    const budget = this.budgetMs();
    const median = this.median();
    // At a lower update rate each compute may take correspondingly longer.
    if (median <= budget * this.skip) {
      // Frames recovered (a loaded host calmed down): update more often again,
      // if the shared budget has room for it.
      const room = totalLoad() + median / (this.skip - 1) - median / this.skip <= poolLimit();
      if (this.skip > 1 && median <= budget * (this.skip - 1) * 0.6 && room) {
        this.skip--;
        this.samples = [];
      }
      return;
    }
    // 1. Less work per frame: a coarser mesh or fewer samples.
    if (this.driver.degrade?.()) {
      console.info(`Crater live preview lowers its resolution: ${median.toFixed(1)} ms per frame`);
      this.samples = [];
      return;
    }
    // 2. A lower update rate, still rendering continuously.
    if (this.skip < MAX_SKIP) {
      this.skip++;
      console.info(`Crater live preview updates every ${ordinal(this.skip)} frame: ${median.toFixed(1)} ms per frame`);
      this.samples = [];
      return;
    }
    // The CPU mode is the slowest one by design; when a GPU mode exists the
    // visitor chose CPU on purpose, so keep it (the readout tells the time).
    if (this.lane === 'cpu' && this.lanes.length > 1) return;
    // 3. Last resort: the replay, and live again when frames recover.
    console.info(`Crater live preview replays: ${median.toFixed(1)} ms per frame is over this device's budget`);
    this.replay();
  }

  private describeMesh(): string {
    const n = this.driver.triangleCount;
    this.shownTriangles = n;
    const count = n == null ? '' : triangleLabel(n);
    const idle = this.options.hoverToPlay && !this.running;
    const verb = idle && (phone.matches || matchMedia('(pointer: coarse)').matches) ? 'Tap' : 'Hover';
    const detail = idle ? `${verb} to run` : this.driver.status?.() ?? '';
    if (count) return detail ? `${count} · ${detail}` : count;
    if (this.options.viewer) return detail;
    return idle ? `${detail} · ${LANE_NAMES[this.lane]}` : detail || LANE_NAMES[this.lane];
  }

  private refreshCount() {
    if (!this.runs) {
      // Before a cycle's first solve, only the source size is known.
      const n = this.driver.triangleCount;
      if (this.driver.cadence !== 'cycle' || n == null || n === this.shownTriangles) return;
      const size = document.createElement('span');
      size.className = 'live-context';
      size.textContent = triangleLabel(n);
      this.shownTriangles = n;
      this.readout.replaceChildren(size);
      return;
    }
    // Some operations describe two counts together, such as both sides of a split.
    if (this.shownTriangles != null && this.shownTriangles === this.driver.triangleCount) return;
    const context = this.readout.querySelector('.live-context');
    if (!context) return;
    const detail = this.describeMesh();
    if (context.textContent !== detail) context.textContent = detail;
  }

  private showReadout(force = false) {
    const now = performance.now();
    if (this.running && !force && now - this.shownAt < 250 && this.shown.length > 1) return this.refreshCount();
    this.shownAt = now;
    const mean = this.shown.length ? this.shown.reduce((a, b) => a + b, 0) / this.shown.length : this.lastMs;
    const span = this.stamps.length > 1 ? this.stamps.at(-1)! - this.stamps[0] : 0;
    const rate = this.running && span > 0 ? (this.stamps.length - 1) * 1000 / span : 0;
    const { text, hint } = timing(mean, rate);
    const figures = document.createElement('span');
    figures.className = 'live-figures';
    figures.textContent = `Live · ${text}`;
    const context = document.createElement('span');
    context.className = 'live-context';
    context.textContent = this.describeMesh();
    this.readout.replaceChildren(figures, context);
    const operation = this.driver.timingHint ?? (this.shown.length ? 'Mean compute time.' : 'Original run time.');
    this.readout.setAttribute('aria-description', `${LANE_NAMES[this.lane]} · ${operation} ${hint}`);
  }

  private gpuBlock() {
    if (this.lanes.length < 2 || !this.lanes.includes('cpu')) return;
    return this.driver.gpuBlocked?.(this.params.values)
      ?? (this.declinedAt === this.params.version ? this.declineReason : undefined);
  }

  private syncLaneOptions() {
    if (this.state === 'live' && this.optionBlock !== this.gpuBlock()) this.renderLanes();
  }

  private renderLanes(failure?: string) {
    this.optionBlock = this.gpuBlock();
    // Never change the requested cut. Recompute and reset its timing as CPU.
    if (this.optionBlock && this.lane !== 'cpu') this.selectLane('cpu');
    const available: Lane[] = this.optionBlock ? ['cpu'] : this.lanes;
    modePicker(this.lanesEl, this.lane, available, {
      supported: this.driver.lanes,
      issue: this.gpuIssue,
      hint: this.driver.gpuHint,
      blocked: this.optionBlock ?? failure,
    }, (lane) => this.selectLane(lane));
  }

  private selectLane(lane: Lane) {
    if (this.disposed || this.state !== 'live' || !this.lanes.includes(lane)) return;
    this.lane = lane;
    this.samples = [];
    this.shown = [];
    this.stamps = [];
    this.shownAt = this.runs = 0;
    this.skip = 1;
    // Changing modes must never relabel an in-flight result or reuse its clock.
    this.readout.removeAttribute('aria-description');
    this.readout.textContent = `Running ${LANE_NAMES[lane]}…`;
    if (this.driver.pauseOnGpu && this.options.viewer && lane !== 'cpu') this.pause();
    this.requestFrame();
  }

  private requestFrame() {
    if (this.disposed || this.state !== 'live') return;
    if (this.busy) this.pendingFrame = true;
    else void this.compute(this.t);
  }

  private pause() {
    this.stop();
    this.paused = true;
    this.plate.setTurntable(false);
    this.plate.setIdle(true);
    this.showButton('Play');
    if (this.runs) this.showReadout(true);
  }

  resetView() {
    this.driver.resetView?.();
    this.pointer = null;
    this.requestFrame();
  }

  // ------------------------------------------------------------- pointer

  private bindPointer() {
    const host = this.host;
    const toInput = (e: PointerEvent): PointerInput => {
      const r = host.getBoundingClientRect();
      return { x: ((e.clientX - r.left) / r.width) * 2 - 1, y: 1 - ((e.clientY - r.top) / r.height) * 2 };
    };
    const steer = (e: PointerEvent) => {
      if (this.state !== 'live') return;
      if (this.options.hoverToPlay) {
        // The card plays first; the pointer steers once it is at full speed.
        this.pointerRaw = toInput(e);
        this.pointerAt = performance.now();
        if (e.pointerType === 'mouse') this.setTarget(1);
        return;
      }
      if (!this.driver.pointer) return;
      clearTimeout(this.hoverTimer);
      this.pointer = toInput(e);
      // A pointer-driven cut or collision now has a different input pose.
      if (this.declinedAt !== -1) {
        this.declinedAt = -1;
        this.syncLaneOptions();
      }
      this.plate.setTurntable(false);
      if (!this.running) this.requestFrame();
    };
    const release = () => {
      if (this.options.hoverToPlay) return;
      clearTimeout(this.hoverTimer);
      this.hoverTimer = window.setTimeout(() => {
        this.pointer = null;
        if (this.running) this.plate.setTurntable(true);
      }, 900);
    };
    const on = <K extends keyof HTMLElementEventMap>(type: K, fn: (e: HTMLElementEventMap[K]) => void) => {
      host.addEventListener(type, fn as EventListener);
      this.cleanup.push(() => host.removeEventListener(type, fn as EventListener));
    };
    on('pointerdown', (e) => {
      if ((e.target as HTMLElement).closest('button, .live-readout')) return;
      if (this.state === 'live') {
        e.preventDefault();
        window.getSelection()?.removeAllRanges();
        document.documentElement.classList.add('is-dragging-plate');
      }
      this.dragging = true;
      this.dragX = e.clientX;
      this.downX = e.clientX;
      this.downY = e.clientY;
      if (e.pointerType !== 'mouse') steer(e);
    });
    on('pointermove', (e) => {
      if (e.pointerType === 'mouse') {
        if (this.dragging && (this.options.dragRotates || this.driver.rotate)) {
          const dx = e.clientX - this.dragX;
          this.dragX = e.clientX;
          if (this.driver.rotate) {
            this.driver.rotate(dx * 0.01);
            if (!this.running) this.requestFrame();
          } else this.plate.rotateBy(dx * 0.01);
          return;
        }
        // Also while orbiting: the input stays under the pointer as the view turns.
        steer(e);
      } else if (this.dragging) {
        steer(e);
      }
    });
    on('pointerup', (e) => {
      document.documentElement.classList.remove('is-dragging-plate');
      const moved = Math.abs(e.clientX - this.downX) + Math.abs(e.clientY - this.downY);
      this.dragging = false;
      if ((e.target as Element).closest('button, .live-readout')) return;
      if (this.options.hoverToPlay && e.pointerType !== 'mouse' && moved < 5 && this.state === 'live') {
        // Touch: a tap toggles play, eased in and out.
        this.touchOn = !this.touchOn;
        if (!this.touchOn) this.pointerRaw = null;
        this.setTarget(this.touchOn ? 1 : 0);
        return;
      }
      if (this.panel && e.pointerType !== 'mouse' && moved < 5 && this.state === 'live') {
        // Touch has no hover: a tap on the preview takes the controls, another gives them back.
        this.manualTap = !this.manualTap;
        this.syncManual();
        return;
      }
      if (moved < 5 && this.state === 'live' && this.driver.pointer && this.driver.poke && !(e.target as HTMLElement).closest('button')) {
        this.driver.poke();
        if (!this.running) this.requestFrame();
      }
    });
    on('pointercancel', () => {
      this.dragging = false;
      document.documentElement.classList.remove('is-dragging-plate');
    });
    on('pointerenter', (e) => {
      if (e.pointerType !== 'mouse') return;
      this.overHost = true;
      this.syncManual();
    });
    on('pointerleave', (e) => {
      this.dragging = false;
      if (e.pointerType === 'mouse') {
        this.overHost = false;
        this.syncManual();
      }
      if (this.options.hoverToPlay && e.pointerType === 'mouse') {
        this.pointerRaw = null;
        this.setTarget(0);
      }
      document.documentElement.classList.remove('is-dragging-plate');
      release();
    });
  }

  // ------------------------------------------------------------- options

  /** The controls are the visitor's: hovered, focused, or taken by a tap. */
  private manual(): boolean {
    if (!this.panel) return false;
    // Keyboard focus holds them too; a mouse drag leaves focus behind, which does not.
    return this.overHost || this.overPanel || this.manualTap || !!this.panel.el.querySelector(':focus-visible');
  }

  private syncManual() {
    const manual = this.manual();
    this.host.classList.toggle('is-manual', manual);
  }

  /** A control moved: show it at once, and recompute when nothing is running. */
  private onParamInput() {
    this.syncManual();
    this.syncLaneOptions();
    if (this.state === 'live' && !this.running && this.computedVersion !== this.params.version) this.requestFrame();
  }

  dispose() {
    this.disposed = true;
    if (this.gpu || this.gpuIssue) crater().removeEventListener('devicelost', this.handleDeviceLoss);
    this.panel?.dispose();
    if (this.options.controls) this.options.controls.hidden = true;
    this.stop();
    this.observer.disconnect();
    for (const fn of this.cleanup) fn();
    clearTimeout(this.hoverTimer);
    if (this.state === 'live') this.driver.close();
    this.lanesEl.remove();
    this.button.remove();
    this.readout.remove();
    this.ui.remove();
    this.setLive(false);
    this.plate.setIdle(false);
    this.plate.setTurntable(true);
  }
}
