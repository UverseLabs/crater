// Exact duplicate consolidation, live every frame: overlapping scan patches
// turn around a bell; where they overlap the samples arrive twice, exactly.
// Crater consolidates the exact duplicates every frame; merged samples are
// drawn large. Its options shape the scan it is given: how many patches
// there are and how far each overlaps its neighbours.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { fmt, split, surfaceSamples } from './filters';
import { LivePoints, takeOver } from './kit';
import { useMesh } from './models';

type Duplicates = { unique: number; sourceToOutput: Uint32Array };

export function duplicatesDriver(meshName = 'bell', samples = 4500): LiveDriver {
  let single: LivePoints | undefined;
  let merged: LivePoints | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let base: Float32Array = new Float32Array(0);
  let angle: Float32Array = new Float32Array(0);
  let incoming = 0;
  let unique = 0;

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the point cloud directly on the GPU.',
    pauseOnGpu: true,
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'overlap', label: 'Patch overlap', hint: 'How much wider each patch is than its share; overlaps arrive twice.', min: 0, max: 60, value: 27, step: 1, unit: '%', sweep: [0.05, 1] },
      { kind: 'stepper', key: 'patches', label: 'Scan patches', hint: 'How many patches scan the bell from around it.', min: 2, max: 5, value: 3, period: 4 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      base = surfaceSamples(mesh.positions, mesh.indices, samples, 33);
      angle = new Float32Array(samples);
      for (let i = 0; i < samples; i++) angle[i] = Math.atan2(base[i * 3 + 2], base[i * 3]);
      single = new LivePoints(ctx.model, 1.6);
      single.opacity = 0.55;
      merged = new LivePoints(ctx.model, 3.8);
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      // The patches, evenly spaced, each wider than its share by the overlap:
      // where they overlap the samples arrive twice.
      const count = params.patches as number;
      const turn = t * 0.5;
      const half = (Math.PI / count) * (1 + (params.overlap as number) / 100);
      const members: number[] = [];
      for (let k = 0; k < count; k++) {
        const centre = turn + (k * 2 * Math.PI) / count;
        for (let i = 0; i < angle.length; i++) {
          const d = Math.abs(((angle[i] - centre + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
          if (d <= half) members.push(i);
        }
      }
      const cloud = new Float32Array(members.length * 3);
      members.forEach((i, j) => cloud.set(base.subarray(i * 3, i * 3 + 3), j * 3));
      incoming = members.length;
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'point-groups-resident', call: 'exactDuplicates', points: cloud, ratio: Math.min(2, devicePixelRatio),
        });
        if (!context) return null;
        unique = reply.value;
        if (single) single.points.visible = false;
        if (merged) merged.points.visible = false;
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().siteFn<Duplicates>('siteDuplicates', cloud)
        : await crater().gpu<Duplicates>(meshName, 'exactDuplicates', cloud);
      unique = reply.value.unique;
      // Copies per consolidated sample: drawn once, large where merged.
      const copies = new Uint8Array(unique);
      const first = new Int32Array(unique).fill(-1);
      reply.value.sourceToOutput.forEach((o, s) => {
        copies[o] = Math.min(255, copies[o] + 1);
        if (first[o] < 0) first[o] = s;
      });
      const points = new Float32Array(unique * 3);
      const mask = new Uint8Array(unique);
      for (let o = 0; o < unique; o++) {
        points.set(cloud.subarray(first[o] * 3, first[o] * 3 + 3), o * 3);
        mask[o] = copies[o] > 1 ? 1 : 0;
      }
      const [once, twice] = split(points, mask);
      direct?.hide();
      if (single) single.points.visible = true;
      if (merged) merged.points.visible = true;
      single?.set(once);
      merged?.set(twice);
      return reply.ms;
    },
    status: () => `${fmt(incoming)} samples · ${fmt(incoming - unique)} exact duplicates merged → ${fmt(unique)}`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      single?.dispose();
      merged?.dispose();
      restore();
    },
  };
}
