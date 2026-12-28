// Closest point, live every frame: a tilted ring of query points orbits the
// part, and every frame Crater finds the closest surface point of each one,
// drawn as an ink tie from query to surface. Its options are the queries it
// is given: how many points the ring holds and how far out it runs. Position
// is the point here: the pointer turns and tilts the ring.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import { aimAt, levelFrame, type Vec3 } from './aim';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { LiveLines, LivePoints } from './kit';
import { showModel, useMesh } from './models';

/** Most query points per frame, by degrade level. */
const COUNTS = [180, 120, 72];

/** Centre and radius of a position array's bounding box. */
export function bounds(positions: Float32Array): { c: [number, number, number]; r: number } {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], positions[i + k]);
      hi[k] = Math.max(hi[k], positions[i + k]);
    }
  }
  const c: [number, number, number] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  return { c, r: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 };
}

export function closestDriver(meshName = 'csg'): LiveDriver {
  let ties: LiveLines | undefined;
  let queries: LivePoints | undefined;
  let feet: LivePoints | undefined;
  let undo = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  const showHost = (visible: boolean) => {
    if (ties) ties.visible = visible;
    if (queries) queries.points.visible = visible;
    if (feet) feet.points.visible = visible;
  };
  let box = { c: [0, 0, 0] as [number, number, number], r: 1 };
  let level = 0;
  let count = 0;
  let mean = 0;
  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw the queries directly on the GPU.',
    preferred: 'cpu',
    pointer: true,
    params: [
      { kind: 'range', key: 'queries', label: 'Query points', hint: 'Points sent to the closest-point query each frame.', min: 12, max: 180, value: 120, step: 12, sweep: [0.1, 1] },
      { kind: 'range', key: 'spread', label: 'Ring radius', hint: 'How far out the query ring runs, in part radii.', min: 0.45, max: 1.2, value: 0.82, step: 0.01, unit: '×', period: 11 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions, indices } = await useMesh(meshName, ctx.meshBase);
      this.triangleCount = indices.length / 3;
      undo = await showModel(ctx, meshName);
      box = bounds(positions);
      ties = new LiveLines(ctx.model, 0.8, 'helper');
      queries = new LivePoints(ctx.model, 2.4);
      feet = new LivePoints(ctx.model, 1.6);
    },
    async step(t: number, lane, pointer: PointerInput | null, params) {
      const n = Math.min(COUNTS[level], params.queries as number);
      const spread = params.spread as number;
      count = n;
      // With the pointer, the ring's near side follows it, however the view is turned.
      const view = pointer && context ? levelFrame(aimAt(context, pointer)) : undefined;
      const right: Vec3 = view?.right ?? [1, 0, 0];
      const near: Vec3 = view?.near ?? [0, 0, 1];
      const spin = pointer ? -pointer.x * Math.PI : t * 0.5;
      const tilt = pointer ? -pointer.y * 1.2 : 0.55 + 0.35 * Math.sin(t * 0.31);
      const points = new Float32Array(n * 3);
      const [cx, cy, cz] = box.c;
      for (let i = 0; i < n; i++) {
        // A wavy ring: radius and height ripple with the angle.
        const a = (i / n) * Math.PI * 2;
        const r = box.r * (spread + 0.08 * Math.sin(a * 5 + t * 1.3));
        const x = Math.cos(a + spin) * r;
        const z = Math.sin(a + spin) * r;
        const y = box.r * 0.25 * Math.sin(a * 3 - t * 0.9);
        const out = y * Math.sin(tilt) + z * Math.cos(tilt);
        points[i * 3] = cx + right[0] * x + near[0] * out;
        points[i * 3 + 1] = cy + y * Math.cos(tilt) - z * Math.sin(tilt);
        points[i * 3 + 2] = cz + right[2] * x + near[2] * out;
      }
      if (lane === 'resident') {
        const ctx = context;
        if (!ctx) return null;
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({
          op: 'projection-resident', name: meshName, call: 'closest', points, band: 0, ratio: Math.min(2, devicePixelRatio),
        });
        if (ctx !== context) return null;
        mean = reply.value;
        showHost(false);
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Float32Array>(meshName, 'closest', points)
        : await crater().gpu<Float32Array>(meshName, 'closest', points);
      direct?.hide();
      showHost(true);
      const hits = reply.value;
      const segments = new Float32Array(n * 6);
      const foot = new Float32Array(n * 3);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        segments.set(points.subarray(i * 3, i * 3 + 3), i * 6);
        segments.set(hits.subarray(i * 4, i * 4 + 3), i * 6 + 3);
        foot.set(hits.subarray(i * 4, i * 4 + 3), i * 3);
        sum += hits[i * 4 + 3];
      }
      mean = sum / n;
      ties?.setSegments(segments);
      queries?.set(points);
      feet?.set(foot);
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= COUNTS.length) return false;
      level++;
      return true;
    },
    status: () => `${count.toLocaleString('en-US')} queries · mean distance ${(mean / box.r).toFixed(2)} R`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      undo();
      ties?.dispose();
      queries?.dispose();
      feet?.dispose();
    },
  };
}
