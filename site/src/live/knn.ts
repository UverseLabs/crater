// k nearest neighbours, live every frame: Crater indexes a cloud of surface
// samples once; every frame a ring of probes drifts through it and Crater
// returns each probe's k nearest samples, drawn as ink ties. Options: k (the
// API's neighbour count) and the ring's radius. The probes' position is the
// point here, so the pointer turns and tilts the ring.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import { bounds } from './closest';
import { aimAt, levelFrame, type Vec3 } from './aim';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { LiveLines, LivePoints, takeOver } from './kit';
import { useMesh } from './models';

const PROBES = [64, 40, 24];
const CLOUD = 4000;

export function knnDriver(meshName = 'csg'): LiveDriver {
  let cloudPoints: LivePoints | undefined;
  let found: LivePoints | undefined;
  let probes: LivePoints | undefined;
  let ties: LiveLines | undefined;
  let cloud: Float32Array = new Float32Array(0);
  let box = { c: [0, 0, 0] as [number, number, number], r: 1 };
  let level = 0;
  let k = 8;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw the point cloud directly on the GPU.',
    preferred: 'cpu',
    pointer: true,
    params: [
      { kind: 'range', key: 'k', label: 'k', hint: 'How many nearest samples each probe gets back.', min: 1, max: 24, value: 8, step: 1, period: 10 },
      { kind: 'range', key: 'radius', label: 'Ring radius', hint: 'Where the probes sit: near the axis or out past the surface.', min: 0.2, max: 1.1, value: 0.55, step: 0.01, unit: '×', period: 13 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions } = await useMesh(meshName, ctx.meshBase);
      box = bounds(positions);
      cloud = (await crater().site<Float32Array>(meshName, 'sample', CLOUD, 11)).value;
      await crater().site(meshName, 'setCloud', cloud);
      // The cloud alone stands for the part, so probes inside it stay visible.
      restore = takeOver(ctx.plate);
      cloudPoints = new LivePoints(ctx.model, 1.5);
      cloudPoints.opacity = 0.45;
      cloudPoints.set(cloud);
      ties = new LiveLines(ctx.model, 0.7, 'helper');
      found = new LivePoints(ctx.model, 2.4);
      probes = new LivePoints(ctx.model, 3);
    },
    async step(t: number, lane, pointer: PointerInput | null, params) {
      const n = PROBES[level];
      k = params.k as number;
      const ring = params.radius as number;
      // With the pointer, the ring's near side follows it, however the view is turned.
      const view = pointer && context ? levelFrame(aimAt(context, pointer)) : undefined;
      const right: Vec3 = view?.right ?? [1, 0, 0];
      const near: Vec3 = view?.near ?? [0, 0, 1];
      const spin = pointer ? -pointer.x * Math.PI : t * 0.4;
      const tilt = pointer ? -pointer.y * 1.2 : 0.5 + 0.4 * Math.sin(t * 0.27);
      const [cx, cy, cz] = box.c;
      const q = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        // A ring through the part, its radius rippling with the angle.
        const a = (i / n) * Math.PI * 2;
        const r = box.r * (ring + 0.1 * Math.sin(a * 4 - t * 1.1));
        const x = Math.cos(a + spin) * r;
        const z = Math.sin(a + spin) * r;
        const y = box.r * 0.15 * Math.sin(a * 3 + t * 0.7);
        const out = y * Math.sin(tilt) + z * Math.cos(tilt);
        q[i * 3] = cx + right[0] * x + near[0] * out;
        q[i * 3 + 1] = cy + y * Math.cos(tilt) - z * Math.sin(tilt);
        q[i * 3 + 2] = cz + right[2] * x + near[2] * out;
      }
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'cloud-resident', name: meshName, call: 'knn', points: q, a: k, b: 0, ratio: Math.min(2, devicePixelRatio),
        });
        if (!context) return null;
        if (ties) ties.visible = false;
        if (found) found.points.visible = false;
        if (probes) probes.points.visible = false;
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Uint32Array>(meshName, 'knn', q, k)
        : await crater().gpu<Uint32Array>(meshName, 'knn', q, k);
      const rows = reply.value;
      const segments = new Float32Array(n * k * 6);
      const hits = new Float32Array(n * k * 3);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < k; j++) {
          const s = rows[i * k + j];
          if (s === 0xffffffff) continue;
          const at = (i * k + j) * 6;
          segments.set(q.subarray(i * 3, i * 3 + 3), at);
          segments.set(cloud.subarray(s * 3, s * 3 + 3), at + 3);
          hits.set(cloud.subarray(s * 3, s * 3 + 3), (i * k + j) * 3);
        }
      }
      direct?.hide();
      if (ties) ties.visible = true;
      if (found) found.points.visible = true;
      if (probes) probes.points.visible = true;
      ties?.setSegments(segments);
      found?.set(hits);
      probes?.set(q);
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= PROBES.length) return false;
      level++;
      return true;
    },
    status: () => `${PROBES[level]} probes · k = ${k} · ${CLOUD.toLocaleString('en-US')} samples`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      cloudPoints?.dispose();
      found?.dispose();
      probes?.dispose();
      ties?.dispose();
      restore();
    },
  };
}
