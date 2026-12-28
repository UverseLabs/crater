// Harmonic deformation, live every frame: one end of the part's long axis
// (its foot) is pinned, the other end (its top) is a handle that moves, and
// every frame Crater solves again for where every other vertex goes. The
// handle vertices are drawn in ink and land exactly on their targets; the
// part at rest stays as a faint wire. Position is the point here: the
// pointer carries the top handle. Options: how far the handle is pulled
// sideways, how far it is lifted along the axis, and how much of the part
// each handle holds.
import { aimAt, clamp, onFacingPlane, type Vec3 } from './aim';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { fmt } from './filters';
import { LivePoints, LiveSurface, LiveWire, sectionWire, takeOver } from './kit';
import { flatShaded, useMesh } from './models';
import type { Lane } from './protocol';

interface Deformed {
  positions: Float32Array;
  iterations: number;
  converged: boolean;
}

/**
 * The long axis of a vertex set (the dominant direction of its covariance,
 * pointing up; the y axis unless that direction is clearly longer) with two
 * unit directions across it.
 */
function longAxis(p: Float32Array): number[][] {
  const n = p.length / 3 || 1;
  const mean = [0, 0, 0];
  for (let v = 0; v < p.length; v++) mean[v % 3] += p[v] / n;
  const cov = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let v = 0; v < p.length; v += 3) {
    const d = [p[v] - mean[0], p[v + 1] - mean[1], p[v + 2] - mean[2]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i * 3 + j] += d[i] * d[j];
  }
  let axis = [0.3, 1, 0.2];
  for (let pass = 0; pass < 40; pass++) {
    const next = [0, 1, 2].map((i) => cov[i * 3] * axis[0] + cov[i * 3 + 1] * axis[1] + cov[i * 3 + 2] * axis[2]);
    const len = Math.hypot(next[0], next[1], next[2]) || 1;
    axis = next.map((x) => x / len);
  }
  // A part without a clearly longer direction stands on its y axis.
  const reach = (d: number[]) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (let v = 0; v < p.length; v += 3) {
      const s = p[v] * d[0] + p[v + 1] * d[1] + p[v + 2] * d[2];
      lo = Math.min(lo, s);
      hi = Math.max(hi, s);
    }
    return hi - lo;
  };
  if (reach(axis) < 1.25 * reach([0, 1, 0])) axis = [0, 1, 0];
  if (axis[1] < 0) axis = axis.map((x) => -x);
  const seed = Math.abs(axis[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
  const dot = seed[0] * axis[0] + seed[1] * axis[1] + seed[2] * axis[2];
  let u = seed.map((x, k) => x - dot * axis[k]);
  const ul = Math.hypot(u[0], u[1], u[2]);
  u = u.map((x) => x / ul);
  const w = [axis[1] * u[2] - axis[2] * u[1], axis[2] * u[0] - axis[0] * u[2], axis[0] * u[1] - axis[1] * u[0]];
  return [axis, u, w];
}

export function deformationDriver(meshName = 'pawn'): LiveDriver {
  let surface: LiveSurface | undefined;
  let marks: LivePoints | undefined;
  let wire: LiveWire | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let rest: Float32Array = new Float32Array(0);
  let indices: Uint32Array = new Uint32Array(0);
  /** The part's long axis and two directions across it; the foot and the top are its two ends. */
  let frame: number[][] = [[0, 1, 0], [1, 0, 0], [0, 0, 1]];
  /** Every vertex's coordinate along the axis, and its range. */
  let along: Float32Array = new Float32Array(0);
  let low = -1;
  let high = 1;
  /** The middle of the part's top, which the pointer carries. */
  let crown: Vec3 = [0, 1, 0];
  let handles = 0;
  type Report = Pick<Deformed, 'iterations' | 'converged'>;
  let last: Report | null = null;
  let flat = false;

  /** The top's offset along the axis and across it, held within what the part can follow. */
  function carried(to: Vec3): number[] {
    const [a, b, c] = frame.map((d) => d[0] * (to[0] - crown[0]) + d[1] * (to[1] - crown[1]) + d[2] * (to[2] - crown[2]));
    const across = Math.min(1, 0.6 / (Math.hypot(b, c) || 1));
    return [clamp(a, -0.35, 0.35), b * across, c * across];
  }

  return {
    lanes: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? undefined : 'This browser cannot draw the GPU mesh directly.',
    preferred: 'cpu',
    pointer: true,
    budget: 70,
    params: [
      { kind: 'range', key: 'pull', label: 'Pull', hint: 'How far the top handle is carried sideways, around the part.', min: 0, max: 0.5, value: 0.3, step: 0.01, sweep: [0.15, 1], period: 13 },
      { kind: 'range', key: 'lift', label: 'Lift', hint: 'How far the top handle is raised or pressed down.', min: -0.25, max: 0.35, value: 0.1, step: 0.01, period: 17 },
      { kind: 'range', key: 'grip', label: 'Handle size', hint: 'The share of the part’s height each handle holds: the pinned foot and the moved top.', min: 4, max: 16, value: 9, step: 1, unit: '%', period: 23 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      indices = mesh.indices;
      flat = await flatShaded(meshName, ctx.meshBase);
      frame = longAxis(rest);
      low = Infinity;
      high = -Infinity;
      along = new Float32Array(rest.length / 3);
      for (let v = 0; v < rest.length; v += 3) {
        const s = rest[v] * frame[0][0] + rest[v + 1] * frame[0][1] + rest[v + 2] * frame[0][2];
        along[v / 3] = s;
        low = Math.min(low, s);
        high = Math.max(high, s);
      }
      let topCount = 0;
      const sum: Vec3 = [0, 0, 0];
      for (let v = 0; v < rest.length; v += 3) {
        if (along[v / 3] < high - 0.09 * (high - low)) continue;
        for (let k = 0; k < 3; k++) sum[k] += rest[v + k];
        topCount++;
      }
      crown = [sum[0] / topCount, sum[1] / topCount, sum[2] / topCount];
      surface = new LiveSurface(ctx.plate, ctx.model);
      wire = new LiveWire(ctx.model, sectionWire(rest, indices, [5, 9, 5]));
      marks = new LivePoints(ctx.model, 3.2);
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane: Lane, pointer: PointerInput | null, params) {
      const grip = ((params.grip as number) / 100) * (high - low);
      const pull = params.pull as number;
      // Where the top handle goes: around the part's axis on its own, or with the pointer.
      const [axis, u, w] = frame;
      const [a, b, c] = pointer && context
        ? carried(onFacingPlane(aimAt(context, pointer), crown))
        : [(params.lift as number) + 0.05 * Math.sin(t * 1.9), pull * Math.cos(t * 0.8), pull * Math.sin(t * 0.8)];
      const offset = [0, 1, 2].map((k) => axis[k] * a + u[k] * b + w[k] * c);
      const ids: number[] = [];
      const targets: number[] = [];
      for (let v = 0; v < rest.length; v += 3) {
        const s = along[v / 3];
        const top = s >= high - grip;
        if (!top && s > low + grip) continue;
        ids.push(v / 3);
        targets.push(rest[v] + (top ? offset[0] : 0), rest[v + 1] + (top ? offset[1] : 0), rest[v + 2] + (top ? offset[2] : 0));
      }
      handles = ids.length;
      const handleIds = new Uint32Array(ids);
      const handleTargets = new Float32Array(targets);
      if (lane === 'resident' && context) {
        direct ??= new SimplifiedView(context);
        const reply = await direct.present<Report>({ op: 'deform-resident', name: meshName, handles: handleIds, targets: handleTargets });
        if (!context) return null;
        last = reply.value;
        if (surface) surface.visible = false;
        marks?.set(handleTargets);
        return reply.ms;
      }
      direct?.hide();
      if (surface) surface.visible = true;
      const reply =
        lane === 'cpu'
          ? await crater().site<Deformed>(meshName, 'deform', handleIds, handleTargets)
          : await crater().gpu<Deformed>(meshName, 'deform', handleIds, handleTargets);
      last = reply.value;
      if (flat) surface?.setFaces(reply.value.positions, indices);
      else surface?.setIndexed(reply.value.positions, indices);
      marks?.set(handleTargets);
      return reply.ms;
    },
    get triangleCount() { return indices.length / 3; },
    status: () => {
      if (!last) return '';
      const free = rest.length / 3 - handles;
      const solve = `${last.iterations} iterations${last.converged ? '' : ', limit reached'}`;
      return `${fmt(handles)} handle vertices · ${fmt(free)} free · ${solve}`;
    },
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      wire?.dispose();
      marks?.dispose();
      restore();
    },
  };
}
