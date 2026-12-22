// Isotropic remeshing, a looping before → after: the rounded hull's uneven
// triangles in ink, then Crater remeshes it and the even triangulation fades
// in over the old one. Its options are isotropic_remesh's own: the target
// edge length and the split / collapse / flip / relax iterations. Each loop
// runs with the current values; a value changed after the run remeshes again
// (at most every 1.5 s), so the result follows the controls.
import { crater } from './client';
import type { Lane } from './protocol';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { Cycle, LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

function wire(indices: Uint32Array): Uint32Array {
  const pairs = new Uint32Array(indices.length * 2);
  for (let f = 0; f < indices.length; f += 3) {
    pairs.set([indices[f], indices[f + 1], indices[f + 1], indices[f + 2], indices[f + 2], indices[f]], f * 2);
  }
  return pairs;
}

export function remeshDriver(meshName = 'minkowski'): LiveDriver {
  let surface: LiveSurface | undefined;
  let source: LiveLines | undefined;
  let result: LiveLines | undefined;
  let restore = () => {};
  const cycle = new Cycle(7, 0.3);
  let target = 0.12;
  let iterations = 3;
  let outputTriangles: number | undefined;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let previousLane: Lane = 'cpu';
  let previousTime = -1;
  const canvas = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  /** The values and time of the last run, so a change after it runs again. */
  let ran = '';
  let ranAt = 0; // ms, wall clock: a still (reduced-motion) frame has no time
  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the remeshed surface directly on the GPU.',
    timingHint: 'GPU modes use CPU topology and projection, then resolve the final simultaneous vertex moves on the GPU.',
    preferred: 'cpu',
    cadence: 'cycle',
    stillTime: 7 * 0.7,
    params: [
      { kind: 'range', key: 'target', label: 'Target edge', hint: 'target_edge_length: the edge length the remesher aims for.', min: 0.1, max: 0.2, value: 0.13, step: 0.005, digits: 3, period: 15 },
      { kind: 'stepper', key: 'iterations', label: 'Iterations', hint: 'iterations: split, collapse, flip and relax cycles.', min: 1, max: 4, value: 3, period: 7 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions, indices } = await useMesh(meshName, ctx.meshBase);
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setFaces(positions, indices);
      source = new LiveLines(ctx.model, 0.4, 'mesh');
      source.setEdges(positions, wire(indices));
      result = new LiveLines(ctx.model, 0, 'mesh');
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      const phase = cycle.phase(t, null);
      let ms: number | null = null;
      const values = `${params.target}:${params.iterations}`;
      // A mode change always computes a fresh result, including mid-loop.
      const refresh = previousLane !== lane || (previousTime === t && values !== ran) || (!ran && phase.progress > 0);
      previousLane = lane;
      previousTime = t;
      if (phase.runDue || refresh || (ran && values !== ran && phase.progress > 0 && performance.now() - ranAt >= 1500)) {
        ranAt = performance.now();
        target = params.target as number;
        iterations = params.iterations as number;
        if (lane === 'resident') {
          direct ??= new SimplifiedView(ctx);
          direct.opacity = phase.progress;
          const reply = await direct.present({ op: 'remesh-resident', name: meshName, target, iterations });
          if (ctx !== context) return null;
          outputTriangles = reply.value;
          ms = reply.ms;
        } else {
          type Output = { positions: Float32Array; indices: Uint32Array };
          const reply = lane === 'cpu'
            ? await crater().site<Output>(meshName, 'remesh', target, iterations)
            : await crater().call<Output>({ op: 'remesh-emit', name: meshName, target, iterations });
          if (ctx !== context) return null;
          direct?.hide();
          outputTriangles = reply.value.indices.length / 3;
          result?.setEdges(reply.value.positions, wire(reply.value.indices));
          ms = reply.ms;
        }
        cycle.markRan(phase.loop);
        ran = values;
      }
      // During the fade, count the more visible wireframe.
      this.triangleCount = phase.progress >= 0.5 && outputTriangles != null ? outputTriangles : surface?.triangleCount;
      if (source) source.opacity = 0.4 * (1 - phase.progress);
      if (result) result.opacity = lane === 'resident' ? 0 : 0.45 * phase.progress;
      if (lane === 'resident' && direct) direct.opacity = phase.progress;
      return ms;
    },
    status: () => `target edge ${target.toFixed(3)} · ${iterations} iterations`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      previousTime = -1;
      previousLane = 'cpu';
      outputTriangles = undefined;
      ran = '';
      surface?.dispose();
      source?.dispose();
      result?.dispose();
      restore();
    },
  };
}
