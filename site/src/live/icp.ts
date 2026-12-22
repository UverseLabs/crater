// Rigid ICP, live every frame: each loop a new scan (surface samples with a
// fresh seed) starts out of place; every frame Crater registers it again with
// one more iteration allowed, so the ink points walk onto the surface one
// real iteration at a time. Options: the iteration cap (the API's maximum
// iterations; the walk stops there), how far the scan starts out of place,
// and the scan's noise.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { Cycle, LivePoints, LiveSurface, pose, rng, takeOver, transformPoints } from './kit';
import { useMesh } from './models';
import { SimplifiedView } from './resident-canvas';

/** Scan sizes, largest first; the driver steps down when frames run long. */
const COUNTS = [500, 300, 160];
const MAX_ITERATIONS = 24;
/** Misplacement at its largest: the rotation (degrees) and the shift that goes with it. */
const MAX_TURN = 45;
const MAX_SHIFT = 0.32;
/** Point-to-plane is a local refinement: its trust region (a 0.5 rad step at
 * most) rejects most starts turned much past 20°, so its slider ends there. */
const MAX_TURN_PLANE = 20;

/** `call`: 'icp' (point-to-surface) or 'icpPlane' (point-to-plane). */
export function icpDriver(meshName = 'csg', call: 'icp' | 'icpPlane' = 'icp'): LiveDriver {
  const canvas = typeof HTMLCanvasElement !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let surface: LiveSurface | undefined;
  let points: LivePoints | undefined;
  let restore = () => {};
  const cycle = new Cycle(7, 0.08);
  let loop = -1;
  /** This loop's clean samples, a unit jitter per sample, and the misplacement's direction. */
  let samples: Float32Array = new Float32Array(0);
  let jitter: Float32Array = new Float32Array(0);
  let direction = [0, 0, 0, 0, 0];
  let iterations = 0;
  let target = 'CPU';
  let cap = MAX_ITERATIONS;
  /** Set when Crater rejected this frame's fit (the update left the trust region). */
  let rejected = '';
  let level = 0;
  const maxTurn = call === 'icpPlane' ? MAX_TURN_PLANE : MAX_TURN;
  const identity = pose(0, 0, 0, 0, 0);

  /** The scan as it starts: noisy samples, turned by `turn` degrees and shifted with it. */
  function scanOf(turn: number, noise: number): Float32Array {
    const noisy = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) noisy[i] = samples[i] + jitter[i] * noise;
    const a = (turn * Math.PI) / 180;
    const s = (turn / MAX_TURN) * MAX_SHIFT;
    const [yaw, pitch, x, y, z] = direction;
    return transformPoints(pose(yaw * a, pitch * a, x * s, y * s, z * s), noisy);
  }

  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the result directly on the GPU.',
    preferred: 'cpu',
    timingHint: 'ICP with the current scan. Sample generation is excluded.',
    budget: 60,
    stillTime: 7 * 0.7,
    params: [
      { kind: 'range', key: 'iterations', label: 'Max iterations', hint: 'The most ICP iterations allowed; the scan stops where they run out.', min: 1, max: MAX_ITERATIONS, value: 16, step: 1, sweep: [0.08, 1], period: 13 },
      { kind: 'range', key: 'misplace', label: 'Misplacement', hint: 'How far the scan starts out of place: its turn, with a matching shift.', min: 0, max: maxTurn, value: Math.round(maxTurn * 0.55), step: 1, unit: '°', sweep: [0.2, 1], period: 17 },
      { kind: 'range', key: 'noise', label: 'Scan noise', hint: 'Random jitter on every scanned point.', min: 0, max: 0.06, value: 0.01, step: 0.002, period: 11 },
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
        const reply = await crater().site<Float32Array>(meshName, 'sample', COUNTS[level], loop + 11);
        // The CPU-generated scan is shared by both modes.
        if (ctx !== context) return null;
        samples = reply.value;
        const r = rng(loop + 7);
        // A random turn axis (mostly about y) and shift direction for this loop.
        const yaw = r() < 0.5 ? -1 : 1;
        const pitch = (r() - 0.5) * 1.2;
        const shift = [r() - 0.5, (r() - 0.5) * 0.8, r() - 0.5];
        const len = Math.hypot(shift[0], shift[1], shift[2]) || 1;
        direction = [yaw, pitch, shift[0] / len, shift[1] / len, shift[2] / len];
        jitter = new Float32Array(samples.length);
        for (let i = 0; i < jitter.length; i++) jitter[i] = (r() + r() + r() - 1.5) * 1.15;
      }
      cap = params.iterations as number;
      const scan = scanOf(params.misplace as number, params.noise as number);
      const k = Math.max(1, Math.min(cap, Math.round(phase.progress * MAX_ITERATIONS)));
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present<number>({
          op: 'alignment-resident', name: meshName, call, scan, initial: identity, cap: k,
          ratio: Math.min(2, devicePixelRatio),
        });
        if (ctx !== context) return null;
        if (points) points.points.visible = false;
        iterations = reply.value;
        target = 'GPU';
        rejected = '';
        return reply.ms;
      }
      const t0 = performance.now();
      try {
        const reply = lane === 'cpu'
          ? await crater().site<Float32Array>(meshName, call, scan, identity, k)
          : await crater().gpu<Float32Array>(meshName, call, scan, identity, k);
        target = lane === 'cpu' ? 'CPU' : 'GPU';
        if (ctx !== context) return null;
        direct?.hide();
        if (points) points.points.visible = true;
        iterations = reply.value[16];
        rejected = '';
        points?.set(transformPoints(reply.value, scan));
        return reply.ms;
      } catch (error) {
        // Crater refuses an update that leaves the trust region rather than
        // guess: the scan stays where it started, and the readout says why.
        const message = (error as Error).message;
        if (lane !== 'cpu' || !/trust region/.test(message)) throw error;
        rejected = message;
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
        ? `no fit: ${rejected} · ${COUNTS[level].toLocaleString('en-US')} points`
        : `iteration ${iterations} of ${cap} · ${COUNTS[level].toLocaleString('en-US')} points · prepared ${target} target`,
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
