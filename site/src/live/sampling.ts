// Surface sampling, live every frame: Crater draws area-weighted samples of
// the part, shown as ink points. Its options are SurfaceSamplingOptions' own:
// the sample count, which breathes, and the seed, which steps on; the same
// count and seed always give the same samples.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { LivePoints, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';
import { SimplifiedView } from './resident-canvas';

export function samplingDriver(meshName = 'csg'): LiveDriver {
  const canvas = typeof HTMLCanvasElement !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let surface: LiveSurface | undefined;
  let points: LivePoints | undefined;
  let restore = () => {};
  let count = 0;
  let seed = 1;
  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw samples directly on the GPU.',
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'count', label: 'Count', hint: 'count: how many samples are drawn over the surface.', min: 200, max: 8000, value: 2400, step: 50, unit: 'samples', period: 10 },
      { kind: 'stepper', key: 'seed', label: 'Seed', hint: 'seed: the same seed draws the same samples.', min: 1, max: 8, value: 1, period: 0.8 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions, indices } = await useMesh(meshName, ctx.meshBase);
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setFaces(positions, indices);
      points = new LivePoints(ctx.model, 1.8);
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      count = params.count as number;
      seed = params.seed as number;
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({
          op: 'sampling-resident', name: meshName, count, seed, ratio: Math.min(2, devicePixelRatio),
        });
        if (ctx !== context) return null;
        if (points) points.points.visible = false;
        return reply.ms;
      }
      const reply = lane === 'emit'
        ? await crater().gpu<Float32Array>(meshName, 'sample', count, seed)
        : await crater().site<Float32Array>(meshName, 'sample', count, seed);
      if (lane === 'emit' && (reply.value.length !== 3 * count || !reply.value.every(Number.isFinite))) {
        throw new Error('Invalid GPU samples.');
      }
      if (ctx !== context) return null;
      direct?.hide();
      if (points) points.points.visible = true;
      points?.set(reply.value);
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${count.toLocaleString('en-US')} samples · seed ${seed}`,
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
