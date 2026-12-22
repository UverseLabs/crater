// Offset check, a looping before → after: each loop Crater offsets the part
// along its normals by the offset distance (the option: inwards below zero,
// outwards above) and runs the exact embedding check; the surface glides to
// its offset position. A new distance applies from the next loop. The
// readout gives the check's verdict: exactly embedded, or the number of
// intersecting triangle pairs, with the exact pair tests it ran.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { Cycle, LiveSurface, LiveWire, sectionWire, takeOver } from './kit';
import { useMesh } from './models';
import type { Lane } from './protocol';

interface Offset {
  positions: Float32Array;
  indices: Uint32Array;
  pairs: Uint32Array;
  embedded: boolean;
  tests: number;
  degenerate: number;
}

export function offsetDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let mesh: { positions: Float32Array; indices: Uint32Array } | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  /** The part before the offset, a subtle wire the surface glides away from. */
  let before: LiveWire | undefined;
  const cycle = new Cycle(6.5, 0.3);
  let loop = -1;
  let distance = 0.01;
  let moved: Float32Array | null = null;
  let pairs = 0;
  let embedded = true;
  let tests = 0;
  let shown = -1;
  let previousLane: Lane = 'cpu';
  let previousTime = -1;
  return {
    lanes: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? undefined : 'This browser cannot draw the GPU mesh directly.',
    gpuBlocked: (params) => Math.abs(params.distance as number) > 1 / 32
      ? 'Set Distance between −0.031 and +0.031 for GPU modes.'
      : undefined,
    preferred: 'cpu',
    cadence: 'cycle',
    stillTime: 6.5 * 0.7,
    params: [
      // A slow sweep: consecutive loops land on clearly different distances.
      { kind: 'range', key: 'distance', label: 'Distance', hint: 'How far every vertex moves along its normal; below zero moves inwards.', min: -0.08, max: 0.08, value: 0.01, step: 0.001, digits: 3, sweep: [0.31, 0.69], period: 26 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      mesh = await useMesh(meshName, ctx.meshBase);
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setFaces(mesh.positions, mesh.indices);
      // The part before, as plane sections: whole contour rings (a smooth
      // part has no creases to draw, and a subset of its edges is broken
      // texture). The surface starts on this wire and ends at most 0.08
      // from it: within that the wire draws in front (else it flips between
      // its visible and occluded passes, a shimmer of dashes).
      before = new LiveWire(ctx.model, sectionWire(mesh.positions, mesh.indices), 0.34);
      before.slack(0.1);
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      const phase = cycle.phase(t, null);
      let ms: number | null = null;
      // A mode change must do a fresh solve even if this loop already ran.
      const refresh = lane !== previousLane || (t === previousTime && distance !== params.distance);
      previousLane = lane;
      previousTime = t;
      if (phase.loop !== loop || refresh) {
        loop = phase.loop;
        distance = params.distance as number;
        moved = null;
        shown = -1;
      }
      if (lane === 'resident' && context) {
        const key = Math.round(phase.progress * 200);
        const solve = phase.runDue || refresh || !direct;
        if (!solve && key === shown) return null;
        direct ??= new SimplifiedView(context);
        if (solve) {
          const reply = await direct.present<{ tests: number; pairs: number }>({
            op: 'offset-resident', name: meshName, distance, progress: phase.progress,
          });
          cycle.markRan(phase.loop);
          pairs = reply.value.pairs;
          embedded = pairs === 0;
          tests = reply.value.tests;
          ms = reply.ms;
        } else {
          await direct.present<null>({ op: 'offset-frame', progress: phase.progress });
        }
        shown = key;
        if (surface) surface.visible = false;
        return ms;
      }
      direct?.hide();
      if (surface) surface.visible = true;
      if (phase.runDue || refresh) {
        const reply = lane === 'cpu'
          ? await crater().site<Offset>(meshName, 'offset', distance)
          : await crater().gpu<Offset>(meshName, 'offset', distance);
        cycle.markRan(phase.loop);
        // A surface offset keeps every vertex and triangle: positions glide.
        moved = reply.value.positions;
        pairs = reply.value.pairs.length / 2;
        embedded = reply.value.embedded;
        tests = reply.value.tests;
        ms = reply.ms;
      }
      const p = moved ? phase.progress : 0;
      const key = Math.round(p * 200);
      if (key !== shown && mesh) {
        shown = key;
        const from = mesh.positions;
        const at = new Float32Array(from.length);
        for (let i = 0; i < at.length; i++) at[i] = moved ? from[i] + (moved[i] - from[i]) * p : from[i];
        surface?.setFaces(at, mesh.indices);
      }
      return ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () =>
      `offset ${distance >= 0 ? '+' : ''}${distance.toFixed(3)} · ${embedded ? 'exactly embedded' : `${pairs.toLocaleString('en-US')} intersecting pairs`} · ${tests.toLocaleString('en-US')} exact tests`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      before?.dispose();
      surface?.dispose();
      restore();
    },
  };
}
