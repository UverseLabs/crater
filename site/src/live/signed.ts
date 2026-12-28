// Signed distance, live every frame: a sheet of query points sweeps through
// the part, and every frame Crater signs each one inside or outside and
// measures its distance. Points inside are ink; outside, a faint grey for
// those within the distance band. The pointer moves and tilts the sheet (the
// probe's position is the point here). Its options: the probes per side of
// the sheet (the query count) and the outside distance band shown.
import type { PointsMaterial } from 'three';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import { bounds } from './closest';
import { aimAt, alongAxis, clamp, levelFrame, type Vec3 } from './aim';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { LivePoints } from './kit';
import { showModel, useMesh } from './models';

/** The most probes per side the frame budget allows, finest first. */
const GRIDS = [56, 44, 32];

export function signedDriver(meshName = 'csg'): LiveDriver {
  let inside: LivePoints | undefined;
  let near: LivePoints | undefined;
  let undo = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  const showHost = (visible: boolean) => {
    if (inside) inside.points.visible = visible;
    if (near) near.points.visible = visible;
  };
  let box = { c: [0, 0, 0] as [number, number, number], r: 1 };
  /** Half the part's height: the sheet sweeps through it, not the bounding sphere. */
  let halfHeight = 1;
  let level = 0;
  let counts = { inside: 0, near: 0, all: 0 };
  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw the queries directly on the GPU.',
    preferred: 'cpu',
    pointer: true,
    params: [
      { kind: 'range', key: 'grid', label: 'Probes', hint: 'Query points per side of the sheet; each one is signed and measured.', min: 12, max: 56, value: 40, step: 2, unit: 'per side', period: 12 },
      { kind: 'range', key: 'band', label: 'Distance band', hint: 'Outside points closer than this share of the part’s radius are drawn.', min: 0, max: 60, value: 30, step: 1, unit: '%', period: 9 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions, indices } = await useMesh(meshName, ctx.meshBase);
      this.triangleCount = indices.length / 3;
      undo = await showModel(ctx, meshName);
      box = bounds(positions);
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 1; i < positions.length; i += 3) {
        lo = Math.min(lo, positions[i]);
        hi = Math.max(hi, positions[i]);
      }
      halfHeight = (hi - lo) / 2 || box.r;
      inside = new LivePoints(ctx.model, 2.6);
      // Inside points sit under the surface: drawn through it.
      (inside.points.material as PointsMaterial).depthTest = false;
      inside.points.renderOrder = 2;
      near = new LivePoints(ctx.model, 1.6);
      near.opacity = 0.35;
    },
    async step(t: number, lane, pointer: PointerInput | null, params) {
      const n = Math.min(GRIDS[level], params.grid as number);
      const band = ((params.band as number) / 100) * box.r;
      // With the pointer, the sheet sits at its height and tips towards the viewer.
      const aim = pointer && context ? aimAt(context, pointer) : undefined;
      const view = aim && levelFrame(aim);
      const right: Vec3 = view?.right ?? [1, 0, 0];
      const front: Vec3 = view?.near ?? [0, 0, 1];
      const offset = aim ? clamp(alongAxis(aim, box.c, [0, 1, 0]) / halfHeight, -0.95, 0.95) : 0.85 * Math.sin(t * 0.45);
      const tilt = pointer ? pointer.x * 0.9 : 0.35 * Math.sin(t * 0.23);
      const [cx, cy, cz] = box.c;
      const half = box.r * 1.05;
      const points = new Float32Array(n * n * 3);
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          const u = ((i + 0.5) / n) * 2 - 1;
          const v = ((j + 0.5) / n) * 2 - 1;
          // A horizontal sheet, tilted about the view's level axis, moving up and down.
          const y = offset * halfHeight;
          const z = v * half;
          const k = (j * n + i) * 3;
          const out = aim ? z * Math.cos(tilt) : y * Math.sin(tilt) + z * Math.cos(tilt);
          points[k] = cx + right[0] * u * half + front[0] * out;
          points[k + 1] = cy + (aim ? y : y * Math.cos(tilt)) - z * Math.sin(tilt);
          points[k + 2] = cz + right[2] * u * half + front[2] * out;
        }
      }
      if (lane === 'resident') {
        const ctx = context;
        if (!ctx) return null;
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({
          op: 'projection-resident', name: meshName, call: 'signedDistances', points, band, ratio: Math.min(2, devicePixelRatio),
        });
        if (ctx !== context) return null;
        counts = { inside: reply.value & 0xffff, near: reply.value >>> 16, all: n * n };
        showHost(false);
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Float32Array>(meshName, 'signedDistances', points)
        : await crater().gpu<Float32Array>(meshName, 'signedDistances', points);
      direct?.hide();
      showHost(true);
      const d = reply.value;
      const ins: number[] = [];
      const out: number[] = [];
      for (let i = 0; i < d.length; i++) {
        const target = d[i] < 0 ? ins : d[i] < band ? out : null;
        if (target) target.push(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
      }
      counts = { inside: ins.length / 3, near: out.length / 3, all: d.length };
      inside?.set(new Float32Array(ins));
      near?.set(new Float32Array(out));
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= GRIDS.length) return false;
      level++;
      return true;
    },
    status: () =>
      `${counts.all.toLocaleString('en-US')} queries · ${counts.inside.toLocaleString('en-US')} inside · ${counts.near.toLocaleString('en-US')} in band`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      undo();
      inside?.dispose();
      near?.dispose();
    },
  };
}
