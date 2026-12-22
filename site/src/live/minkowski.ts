// Minkowski sums, live every frame: a convex shape A turns, and Crater
// recomputes the convex hull of every pairwise sum of its corners and the
// points of a convex shape B each frame. A is a tetrahedron and B a ball by
// default; the docs preview lets the visitor pick other convex solids.
// Options: how many points sample the ball (a few give a faceted solid, many
// a rounded one) and B's radius.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LivePoints, LiveSurface, LiveWire, takeOver } from './kit';
import { useMesh } from './models';

const BALL = 420;
const S = 0.62;

/** `count` Fibonacci points on a sphere of radius `radius`, evenly spread. */
function ball(count: number, radius: number): Float32Array {
  const golden = Math.PI * (3 - Math.sqrt(5));
  const out = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const y = 1 - (2 * (i + 0.5)) / count;
    const r = Math.sqrt(1 - y * y);
    const a = i * golden;
    out.set([radius * r * Math.cos(a), radius * y, radius * r * Math.sin(a)], i * 3);
  }
  return out;
}

const PHI = (1 + Math.sqrt(5)) / 2;

/** Built-in convex solids, as corner lists with the longest half extent 1. */
export const CONVEX_SOLIDS: Record<string, { label: string; corners: () => number[] }> = {
  tetrahedron: { label: 'Tetrahedron', corners: () => [1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1] },
  cube: { label: 'Cube', corners: () => [-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1] },
  octahedron: { label: 'Octahedron', corners: () => [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1] },
  icosahedron: {
    label: 'Icosahedron',
    corners: () => {
      const out: number[] = [];
      for (const a of [-1, 1]) for (const b of [-PHI, PHI]) out.push(0, a, b, a, b, 0, b, 0, a);
      return out.map((v) => v / PHI);
    },
  },
  ball: { label: 'Ball', corners: () => Array.from(ball(60, 1)) },
};
export const BALL_SHAPE = 'ball';
export const TETRA_SHAPE = 'tetrahedron';

/** The convex shape's corners (a built-in solid, or a convex model's vertices), longest half extent 1. */
async function corners(name: string, meshBase: string): Promise<Float32Array> {
  const solid = CONVEX_SOLIDS[name];
  if (solid) return new Float32Array(solid.corners());
  const { positions } = await useMesh(name, meshBase);
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], positions[i]);
    hi[i % 3] = Math.max(hi[i % 3], positions[i]);
  }
  const c = lo.map((v, k) => (v + hi[k]) / 2);
  const r = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 || 1;
  const out = new Float32Array(positions.length);
  for (let i = 0; i < out.length; i++) out[i] = (positions[i] - c[i % 3]) / r;
  return out;
}

/** `base` (longest half extent 1) scaled by `size` and turned by yaw, then pitch. */
function turned(base: Float32Array, size: number, yaw: number, pitch: number): Float32Array {
  const out = new Float32Array(base.length);
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cx = Math.cos(pitch), sx = Math.sin(pitch);
  for (let i = 0; i < base.length; i += 3) {
    const x = base[i] * size, y = base[i + 1] * size, z = base[i + 2] * size;
    const y1 = y * cx - z * sx, z1 = y * sx + z * cx;
    out[i] = x * cy + z1 * sy;
    out[i + 1] = y1;
    out[i + 2] = -x * sy + z1 * cy;
  }
  return out;
}

/** A convex solid's edges from its corners: every pair at the shortest
 * corner distance (exact for the regular solids; a ball's nearest pairs). */
function solidWire(c: Float32Array): Float32Array {
  const n = c.length / 3;
  let min = Infinity;
  const d = (i: number, j: number) => Math.hypot(c[i * 3] - c[j * 3], c[i * 3 + 1] - c[j * 3 + 1], c[i * 3 + 2] - c[j * 3 + 2]);
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) min = Math.min(min, d(i, j));
  const limit = min * (n > 20 ? 1.6 : 1.02);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (d(i, j) <= limit) out.push(c[i * 3], c[i * 3 + 1], c[i * 3 + 2], c[j * 3], c[j * 3 + 1], c[j * 3 + 2]);
    }
  }
  return new Float32Array(out);
}

function tetra(yaw: number, pitch: number): Float32Array {
  const base = [S, S, S, S, -S, -S, -S, S, -S, -S, -S, S];
  const out = new Float32Array(12);
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cx = Math.cos(pitch), sx = Math.sin(pitch);
  for (let i = 0; i < 12; i += 3) {
    const x = base[i], y = base[i + 1], z = base[i + 2];
    const y1 = y * cx - z * sx, z1 = y * sx + z * cx;
    out[i] = x * cy + z1 * sy;
    out[i + 1] = y1;
    out[i + 2] = -x * sy + z1 * cy;
  }
  return out;
}

export function minkowskiDriver(aName = TETRA_SHAPE, bName = BALL_SHAPE): LiveDriver {
  let surface: LiveSurface | undefined;
  let edges: LiveLines | undefined;
  let stream: LivePoints | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let count = 0;
  let pairs = 0;
  let hullVertices = 0;
  let triangles = 0;
  let aBase: Float32Array | undefined;
  /** The operands as subtle wires: A at the origin, B at A's first corner. */
  let aWire: LiveWire | undefined;
  let bWire: LiveWire | undefined;
  let bBase: Float32Array | undefined;
  const isBall = bName === BALL_SHAPE;
  const bLabel = isBall ? 'ball' : (CONVEX_SOLIDS[bName]?.label.toLowerCase() ?? 'second shape');
  const aLabel = aName === TETRA_SHAPE ? 'the tetrahedron' : `the ${(CONVEX_SOLIDS[aName]?.label ?? 'first shape').toLowerCase()}`;
  return {
    lanes: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? undefined : 'This browser cannot draw the GPU mesh directly.',
    pauseOnGpu: true,
    gpuBlocked(params) {
      const a = aBase ? aBase.length / 3 : 4;
      const b = bBase ? bBase.length / 3 : params.points as number;
      if (a * b <= 512) {
        return isBall
          ? `Use at least ${Math.ceil(513 / a)} ball points for GPU modes.`
          : 'GPU modes need at least 513 point pairs.';
      }
      return undefined;
    },
    preferred: 'cpu',
    budget: 30,
    params: [
      ...(isBall
        ? [{ kind: 'range' as const, key: 'points', label: 'Ball points', hint: 'Points sampling the ball: few give facets, many a rounded solid.', min: 4, max: BALL, value: 160, step: 1, sweep: [(129 - 4) / (BALL - 4), 0.6] as [number, number], period: 12 }]
        : []),
      { kind: 'range', key: 'radius', label: isBall ? 'Ball radius' : 'B radius', hint: isBall ? `How far the ball rounds out ${aLabel}.` : `How far the ${bLabel} grows ${aLabel} outward.`, min: 0.06, max: 0.5, value: 0.3, step: 0.01, period: 10 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      if (aName !== TETRA_SHAPE) aBase = await corners(aName, ctx.meshBase);
      if (!isBall) bBase = await corners(bName, ctx.meshBase);
      surface = new LiveSurface(ctx.plate, ctx.model);
      aWire = new LiveWire(ctx.model, new Float32Array(0));
      bWire = new LiveWire(ctx.model, new Float32Array(0));
      edges = new LiveLines(ctx.model, 0.26, 'mesh');
      stream = new LivePoints(ctx.model, 2);
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      const yaw = t * 0.25, pitch = 0.3 * Math.sin(t * 0.2);
      const left = aBase ? turned(aBase, S, yaw, pitch) : tetra(yaw, pitch);
      const right = bBase ? turned(bBase, params.radius as number, 0, 0) : ball(params.points as number, params.radius as number);
      count = right.length / 3;
      pairs = (left.length / 3) * count;
      let ms: number;
      if (lane === 'resident' && context) {
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({ op: 'minkowski-resident', left, right });
        if (!context) return null;
        ms = reply.ms;
        triangles = reply.value;
        hullVertices = (triangles + 4) / 2;
        if (surface) surface.visible = false;
        if (edges) edges.visible = false;
      } else {
        type Sum = { positions: Float32Array; indices: Uint32Array };
        const reply = lane === 'cpu'
          ? await crater().siteFn<Sum>('minkowskiSum', left, right)
          : await crater().call<Sum>({ op: 'minkowski-emit', left, right });
        if (!context) return null;
        ms = reply.ms;
        direct?.hide();
        if (surface) surface.visible = true;
        if (edges) edges.visible = true;
        const { positions, indices } = reply.value;
        hullVertices = positions.length / 3;
        triangles = indices.length / 3;
        surface?.setFaces(positions, indices);
        const wire = new Uint32Array(indices.length * 2);
        for (let f = 0; f < indices.length; f += 3) {
          wire.set([indices[f], indices[f + 1], indices[f + 1], indices[f + 2], indices[f + 2], indices[f]], f * 2);
        }
        edges?.setEdges(positions, wire);
      }
      // The ball's points, around the tetrahedron's first corner.
      const shown = new Float32Array(right.length);
      for (let i = 0; i < right.length; i += 3) {
        shown[i] = right[i] + left[0];
        shown[i + 1] = right[i + 1] + left[1];
        shown[i + 2] = right[i + 2] + left[2];
      }
      stream?.set(shown);
      aWire?.set(solidWire(left));
      bWire?.set(solidWire(right));
      bWire?.at(left[0], left[1], left[2]);
      return ms;
    },
    get triangleCount() { return triangles; },
    status: () => `${pairs.toLocaleString('en-US')} pairs · ${hullVertices} hull vertices`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      edges?.dispose();
      aWire?.dispose();
      bWire?.dispose();
      stream?.dispose();
      restore();
    },
  };
}
