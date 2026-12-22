// Point normals, live every frame: a cloud of surface samples ripples, and
// every frame Crater indexes the moved cloud and fits a PCA plane to each
// sample's k nearest neighbours; the normals are drawn as short ink strokes
// through every sample. Options: k (the API's neighbour count) and the
// scan's noise; on a noisy cloud a small k gives ragged normals and a larger
// one smooths them.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import { bounds } from './closest';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LivePoints, rng } from './kit';
import { showModel, useMesh } from './models';

const COUNTS = [2400, 1600, 1000];

export function normalsDriver(meshName = 'csg'): LiveDriver {
  let strokes: LiveLines | undefined;
  let dots: LivePoints | undefined;
  let base: Float32Array = new Float32Array(0);
  let undo = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let box = { c: [0, 0, 0] as [number, number, number], r: 1 };
  let level = 0;
  let k = 16;
  /** A fixed unit jitter per sample, scaled by the noise option. */
  let jitter: Float32Array = new Float32Array(0);

  function ripple(t: number, noise: number): Float32Array {
    const out = new Float32Array(base.length);
    const [cx, cy, cz] = box.c;
    for (let i = 0; i < base.length; i += 3) {
      const x = base[i] - cx;
      const y = base[i + 1] - cy;
      const z = base[i + 2] - cz;
      // A slow radial wave, about 6% of the radius.
      const s = 1 + 0.06 * Math.sin((y / box.r) * 6 - t * 1.8) * Math.cos((z / box.r) * 3 + t * 0.5);
      out[i] = cx + x * s + jitter[i] * noise;
      out[i + 1] = cy + y * s + jitter[i + 1] * noise;
      out[i + 2] = cz + z * s + jitter[i + 2] * noise;
    }
    return out;
  }

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the point cloud directly on the GPU.',
    pauseOnGpu: true,
    preferred: 'cpu',
    // The GPU kNN query reserves one of its 32 slots for the sample itself.
    gpuBlocked: (params) => Number(params.k) > 31 ? 'Choose k ≤ 31 to estimate normals on the GPU.' : undefined,
    budget: 30,
    params: [
      { kind: 'range', key: 'k', label: 'k', hint: 'Neighbours in each sample’s PCA plane fit.', min: 3, max: 32, value: 16, step: 1, sweep: [0, 0.8], period: 10 },
      { kind: 'range', key: 'noise', label: 'Scan noise', hint: 'Random jitter on every sample, as a share of the part’s size.', min: 0, max: 3, value: 0.8, step: 0.05, unit: '%', period: 13 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions, indices } = await useMesh(meshName, ctx.meshBase);
      this.triangleCount = indices.length / 3;
      undo = await showModel(ctx, meshName);
      box = bounds(positions);
      strokes = new LiveLines(ctx.model, 0.85, 'helper');
      dots = new LivePoints(ctx.model, 1.6);
    },
    async step(t, lane, _pointer, params) {
      if (base.length !== COUNTS[level] * 3) {
        base = (await crater().site<Float32Array>(meshName, 'sample', COUNTS[level], 5)).value;
        const r = rng(9);
        jitter = new Float32Array(base.length);
        for (let i = 0; i < jitter.length; i++) jitter[i] = (r() + r() + r() - 1.5) * 1.15;
      }
      k = params.k as number;
      const moved = ripple(t, ((params.noise as number) / 100) * box.r);
      const h = box.r * 0.035;
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'point-normals-resident', name: meshName, points: moved, k, length: h,
        });
        if (!context) return null;
        if (strokes) strokes.visible = false;
        dots?.set(moved);
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Float32Array>(meshName, 'normals', moved, k)
        : await crater().gpu<Float32Array>(meshName, 'pointNormals', moved, k);
      const nrm = reply.value;
      const n = moved.length / 3;
      const segments = new Float32Array(n * 6);
      for (let i = 0; i < n; i++) {
        for (let a = 0; a < 3; a++) {
          segments[i * 6 + a] = moved[i * 3 + a] - nrm[i * 3 + a] * h;
          segments[i * 6 + 3 + a] = moved[i * 3 + a] + nrm[i * 3 + a] * h;
        }
      }
      direct?.hide();
      if (strokes) strokes.visible = true;
      strokes?.setSegments(segments);
      dots?.set(moved);
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= COUNTS.length) return false;
      level++;
      return true;
    },
    status: () => `${COUNTS[level].toLocaleString('en-US')} samples · k = ${k} · index + PCA normals`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      undo();
      strokes?.dispose();
      dots?.dispose();
    },
  };
}
