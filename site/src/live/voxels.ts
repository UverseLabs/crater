// Voxel downsampling, live every frame: a pawn sampled as a dense cloud
// (the same samples every load); Crater voxel-downsamples it again every
// frame. The raw samples stay faint, the voxel centroids are drawn in ink.
// Its options: the voxel size (VoxelDownsampleOptions::voxel_size) and how
// many of the cloud's samples go in.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { fmt, surfaceSamples } from './filters';
import { LivePoints, takeOver } from './kit';
import { useMesh } from './models';

type Voxels = { points: Float32Array; sourceToOutput: Uint32Array };

export function voxelsDriver(meshName = 'pawn', samples = 12000): LiveDriver {
  let raw: LivePoints | undefined;
  let centroids: LivePoints | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let cloud: Float32Array = new Float32Array(0);
  /** The samples the frame budget allows (degrade lowers it). */
  let cap = samples;
  let used = 0;
  let size = 0.1;
  let kept = 0;

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the point cloud directly on the GPU.',
    pauseOnGpu: true,
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'size', label: 'Voxel size', hint: 'voxel_size: one centroid per occupied cube of this edge.', min: 0.03, max: 0.24, value: 0.1, step: 0.005, digits: 3, period: 7 },
      { kind: 'range', key: 'samples', label: 'Input', hint: 'How many of the cloud’s samples are downsampled.', min: 1000, max: samples, value: samples, step: 500, unit: 'samples', sweep: [0.2, 1], period: 19 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      cloud = surfaceSamples(mesh.positions, mesh.indices, samples, 21);
      raw = new LivePoints(ctx.model, 1.3);
      raw.opacity = 0.25;
      centroids = new LivePoints(ctx.model, 4.2);
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      size = params.size as number;
      // The samples are in random order: any prefix covers the whole pawn.
      const n = Math.min(cap, params.samples as number);
      const input = cloud.subarray(0, n * 3);
      if (n !== used) {
        used = n;
        raw?.set(input);
      }
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'point-groups-resident', call: 'voxelCentroids', points: input, size, ratio: Math.min(2, devicePixelRatio),
        });
        if (!context) return null;
        kept = reply.value;
        if (centroids) centroids.points.visible = false;
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().siteFn<Voxels>('siteVoxels', input, size)
        : await crater().gpu<Voxels>(meshName, 'voxelCentroids', input, size);
      kept = reply.value.points.length / 3;
      direct?.hide();
      if (centroids) centroids.points.visible = true;
      centroids?.set(reply.value.points);
      return reply.ms;
    },
    degrade() {
      if (cap <= 2000) return false;
      cap = Math.max(2000, Math.floor(cap / 2));
      return true;
    },
    status: () => `${fmt(used)} samples → ${fmt(kept)} voxel centroids · voxel ${size.toFixed(3)}`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      raw?.dispose();
      centroids?.dispose();
      restore();
    },
  };
}
