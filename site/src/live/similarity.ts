// Similarity registration, live every frame: each loop a new scan (surface
// samples with a fresh seed) starts out of place and at the wrong size;
// every frame Crater registers it again with one more iteration allowed, so
// the ink points walk onto the surface and grow or shrink to fit, one real
// iteration at a time. Options: the iteration cap, how far the scan starts
// out of place, and the size it starts at; the fitted scale is its inverse.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { Cycle, LivePoints, LiveSurface, pose, rng, takeOver, transformPoints } from './kit';
import { useMesh } from './models';
import { SimplifiedView } from './resident-canvas';

/** Scan sizes, largest first; the driver steps down when frames run long. */
const COUNTS = [500, 300, 160];
const MAX_ITERATIONS = 24;
/** Misplacement at its largest: the rotation (degrees) and the shift that goes with it. */
const MAX_TURN = 35;
const MAX_SHIFT = 0.25;

export function similarityDriver(meshName = 'bell'): LiveDriver {
  const canvas = typeof HTMLCanvasElement !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let surface: LiveSurface | undefined;
  let points: LivePoints | undefined;
  let restore = () => {};
  const cycle = new Cycle(7, 0.08);
  let loop = -1;
  /** This loop's clean samples and the misplacement's direction. */
  let samples: Float32Array = new Float32Array(0);
  let direction = [0, 0, 0, 0, 0];
  let iterations = 0;
  let cap = MAX_ITERATIONS;
  let startScale = 1;
  let fitted: number | undefined = 1;
  /** Set when Crater returned no fit for this frame (its error, as reported). */
  let rejected = '';
  let level = 0;
  const identity = pose(0, 0, 0, 0, 0);

  /** The scan as it starts: scaled about the origin, turned by `turn` degrees and shifted with it. */
  function scanOf(turn: number, scale: number): Float32Array {
    const a = (turn * Math.PI) / 180;
    const s = (turn / MAX_TURN) * MAX_SHIFT;
    const [yaw, pitch, x, y, z] = direction;
    return transformPoints(pose(yaw * a, pitch * a, x * s, y * s, z * s, scale), samples);
  }

  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the result directly on the GPU.',
    timingHint: 'Similarity ICP with the current scan. Sample generation is excluded.',
    preferred: 'cpu',
    budget: 60,
    stillTime: 7 * 0.7,
    params: [
      { kind: 'range', key: 'iterations', label: 'Max iterations', hint: 'maximum_iterations: the scan stops where they run out.', min: 1, max: MAX_ITERATIONS, value: 16, step: 1, sweep: [0.08, 1], period: 13 },
      { kind: 'range', key: 'misplace', label: 'Misplacement', hint: 'How far the scan starts out of place: its turn, with a matching shift.', min: 0, max: MAX_TURN, value: 18, step: 1, unit: '°', sweep: [0.2, 1], period: 17 },
      { kind: 'range', key: 'scale', label: 'Scan size', hint: 'The size the scan starts at. Crater solves for the one uniform scale that undoes it.', min: 0.7, max: 1.35, value: 0.82, step: 0.01, unit: '×', period: 21 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions, indices } = await useMesh(meshName, ctx.meshBase);
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setFaces(positions, indices);
      points = new LivePoints(ctx.model, 2.2);
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      const phase = cycle.phase(t, null);
      if (phase.loop !== loop) {
        loop = phase.loop;
        const reply = await crater().site<Float32Array>(meshName, 'sample', COUNTS[level], loop + 23);
        if (ctx !== context) return null;
        samples = reply.value;
        const r = rng(loop + 5);
        // A random turn axis (mostly about y) and shift direction for this loop.
        const yaw = r() < 0.5 ? -1 : 1;
        const pitch = (r() - 0.5) * 1.2;
        const shift = [r() - 0.5, (r() - 0.5) * 0.8, r() - 0.5];
        const len = Math.hypot(shift[0], shift[1], shift[2]) || 1;
        direction = [yaw, pitch, shift[0] / len, shift[1] / len, shift[2] / len];
      }
      cap = params.iterations as number;
      startScale = params.scale as number;
      const scan = scanOf(params.misplace as number, startScale);
      const k = Math.max(1, Math.min(cap, Math.round(phase.progress * MAX_ITERATIONS)));
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present<number>({
          op: 'alignment-resident', name: meshName, call: 'similarityIcp', scan, initial: identity, cap: k,
          ratio: Math.min(2, devicePixelRatio),
        });
        if (ctx !== context) return null;
        if (points) points.points.visible = false;
        iterations = reply.value;
        fitted = undefined;
        rejected = '';
        return reply.ms;
      }
      const t0 = performance.now();
      try {
        const reply = lane === 'cpu'
          ? await crater().site<Float32Array>(meshName, 'similarityIcp', scan, identity, k)
          : await crater().gpu<Float32Array>(meshName, 'similarityIcp', scan, identity, k);
        if (ctx !== context) return null;
        direct?.hide();
        if (points) points.points.visible = true;
        iterations = reply.value[16];
        fitted = reply.value[17];
        rejected = '';
        points?.set(transformPoints(reply.value, scan));
        return reply.ms;
      } catch (error) {
        if (lane !== 'cpu') throw error;
        // Crater returns a typed error rather than a guessed fit: the scan
        // stays where it started, and the readout carries the reason.
        rejected = (error as Error).message;
        if (/not registered|is not a function/.test(rejected)) throw error;
        if (ctx !== context) return null;
        direct?.hide();
        if (points) points.points.visible = true;
        points?.set(scan);
        return performance.now() - t0;
      }
    },
    degrade() {
      if (level + 1 >= COUNTS.length) return false;
      level++;
      loop = -1; // a smaller scan, drawn again from the start of the loop
      return true;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () =>
      rejected
        ? `no fit: ${rejected} · ${fmt(COUNTS[level])} points`
        : `iteration ${iterations} of ${cap} · scan ×${startScale.toFixed(2)}${fitted === undefined ? '' : `, fitted scale ×${fitted.toFixed(3)}`} · ${fmt(COUNTS[level])} points`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      points?.dispose();
      restore();
    },
  };
}
