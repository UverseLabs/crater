// Point-cloud outliers, live every frame: stray samples drift around a
// rock's cloud and Crater flags the outliers, drawn large and faint. Options:
// the filter (statistical: a sample's mean distance to its 8 nearest
// neighbours against the cloud's mean and spread; radius: too few neighbours
// within a radius) and each filter's threshold, the deviation multiplier and
// the radius.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { fmt, split, surfaceSamples } from './filters';
import { LivePoints, rng, takeOver } from './kit';
import { useMesh } from './models';

const K = 8;
const MIN_NEIGHBOURS = 6;

/** `initial` is the filter the preview starts on (the radius page starts on the radius filter). */
export function outliersDriver(meshName = 'rock', samples = 6000, strays = 320, initial: 'statistical' | 'radius' = 'statistical'): LiveDriver {
  let inliers: LivePoints | undefined;
  let outliers: LivePoints | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let surface: Float32Array = new Float32Array(0);
  let seeds: Float32Array = new Float32Array(0);
  let filter: string = initial;
  let deviations = 1;
  let radius = 0.1;
  let flagged = 0;

  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw the point cloud directly on the GPU.',
    pauseOnGpu: true,
    preferred: 'cpu',
    budget: 30,
    params: [
      {
        kind: 'choice',
        key: 'filter',
        label: 'Filter',
        hint: 'Statistical: far from its neighbours. Radius: too few neighbours close by.',
        options: [
          { value: 'statistical', label: 'Statistical' },
          { value: 'radius', label: 'Radius' },
        ],
        value: initial,
        // The radius page stays on its filter; the outliers page alternates between the two.
        period: initial === 'radius' ? 0 : 9,
      },
      { kind: 'range', key: 'deviations', label: 'Deviations', hint: `Statistical: σ above the mean ${K}-neighbour distance that counts as far.`, min: 0, max: 3, value: 1, step: 0.05, unit: 'σ', period: 10 },
      { kind: 'range', key: 'radius', label: 'Radius', hint: `Radius: fewer than ${MIN_NEIGHBOURS} neighbours this close flags a sample.`, min: 0.04, max: 0.3, value: 0.1, step: 0.005, digits: 3, period: 12 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      surface = surfaceSamples(mesh.positions, mesh.indices, samples, 47);
      // Strays: a direction, a radius and a phase each.
      const r = rng(5);
      seeds = new Float32Array(strays * 4);
      for (let i = 0; i < strays; i++) {
        seeds.set([r() * Math.PI * 2, Math.acos(2 * r() - 1), 1.08 + r() * 0.5, r() * Math.PI * 2], i * 4);
      }
      inliers = new LivePoints(ctx.model, 1.9);
      outliers = new LivePoints(ctx.model, 5);
      outliers.opacity = 0.45;
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      filter = params.filter as string;
      deviations = params.deviations as number;
      radius = params.radius as number;
      const n = surface.length / 3;
      const cloud = new Float32Array((n + strays) * 3);
      cloud.set(surface);
      for (let i = 0; i < strays; i++) {
        const [az, pol, rad, ph] = seeds.subarray(i * 4, i * 4 + 4);
        const a = az + t * 0.25 + 0.3 * Math.sin(t * 0.7 + ph);
        const rr = rad + 0.12 * Math.sin(t * 1.3 + ph);
        cloud.set([rr * Math.sin(pol) * Math.cos(a), rr * Math.cos(pol) * 0.8, rr * Math.sin(pol) * Math.sin(a)], (n + i) * 3);
      }
      const call = filter === 'radius' ? 'radiusOutliers' : 'statisticalOutliers';
      const [a, b] = call === 'radiusOutliers' ? [radius, MIN_NEIGHBOURS] : [K, deviations];
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'cloud-resident', name: meshName, call, points: cloud, a, b, ratio: Math.min(2, devicePixelRatio),
        });
        if (!context) return null;
        flagged = reply.value;
        if (inliers) inliers.points.visible = false;
        if (outliers) outliers.points.visible = false;
        return reply.ms;
      }
      const args = [cloud, a, b];
      const reply = lane === 'cpu'
        ? await crater().siteFn<Uint32Array>(call, ...args)
        : await crater().gpu<Uint32Array>(meshName, call, ...args);
      const mask = new Uint8Array(n + strays);
      for (const i of reply.value) mask[i] = 1;
      flagged = reply.value.length;
      const [keep, drop] = split(cloud, mask);
      direct?.hide();
      if (inliers) inliers.points.visible = true;
      if (outliers) outliers.points.visible = true;
      inliers?.set(keep);
      outliers?.set(drop);
      return reply.ms;
    },
    status: () =>
      `${fmt(flagged)} of ${fmt(surface.length / 3 + strays)} samples flagged · ${
        filter === 'radius' ? `fewer than ${MIN_NEIGHBOURS} within ${radius.toFixed(3)}` : `k = ${K}, ${deviations.toFixed(2)}σ`
      }`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      inliers?.dispose();
      outliers?.dispose();
      restore();
    },
  };
}
