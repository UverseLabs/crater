// Edge-graph geodesics, live every frame: one source walks over the body
// while the others stay put; Crater recomputes the whole distance field (the
// distance to the nearest source) and the plate draws its isolines. Its
// options are the sources passed to the solve: how many there are, and the
// latitude the walking one follows. Position is the point here: the pointer
// places the walking source.
import { aimAt, vertexAt } from './aim';
import { BufferAttribute } from 'three';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

/**
 * A coarser copy of a mesh by vertex clustering: vertices in the same cell
 * merge into their mean, and the triangles that collapse or repeat go. Used
 * only when frames run long; Crater's own geodesic then walks fewer vertices.
 */
function cluster(positions: Float32Array, indices: Uint32Array, cell: number) {
  const key = new Map<string, number>();
  const remap = new Uint32Array(positions.length / 3);
  const sums: number[] = [];
  const counts: number[] = [];
  for (let v = 0; v < remap.length; v++) {
    const k = `${Math.floor(positions[v * 3] / cell)},${Math.floor(positions[v * 3 + 1] / cell)},${Math.floor(positions[v * 3 + 2] / cell)}`;
    let id = key.get(k);
    if (id === undefined) {
      id = counts.length;
      key.set(k, id);
      sums.push(0, 0, 0);
      counts.push(0);
    }
    remap[v] = id;
    sums[id * 3] += positions[v * 3];
    sums[id * 3 + 1] += positions[v * 3 + 1];
    sums[id * 3 + 2] += positions[v * 3 + 2];
    counts[id]++;
  }
  const out = new Float32Array(counts.length * 3);
  for (let i = 0; i < counts.length; i++) for (let k = 0; k < 3; k++) out[i * 3 + k] = sums[i * 3 + k] / counts[i];
  const seen = new Set<string>();
  const tris: number[] = [];
  for (let f = 0; f < indices.length; f += 3) {
    const a = remap[indices[f]];
    const b = remap[indices[f + 1]];
    const c = remap[indices[f + 2]];
    if (a === b || b === c || a === c) continue;
    const sorted = [a, b, c].sort((x, y) => x - y).join(',');
    if (seen.has(sorted)) continue;
    seen.add(sorted);
    tris.push(a, b, c);
  }
  return { positions: out, indices: new Uint32Array(tris) };
}

/** Mean edge length of a mesh. */
function meanEdge(positions: Float32Array, indices: Uint32Array): number {
  let sum = 0;
  let n = 0;
  for (let f = 0; f < indices.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[f + k] * 3;
      const b = indices[f + ((k + 1) % 3)] * 3;
      sum += Math.hypot(positions[a] - positions[b], positions[a + 1] - positions[b + 1], positions[a + 2] - positions[b + 2]);
      n++;
    }
  }
  return sum / Math.max(1, n);
}

/** Directions of the sources that stay put (the vertex furthest out towards each). */
const FIXED: [number, number, number][] = [
  [-0.4, -0.5, -0.77],
  [0.75, 0.35, -0.55],
  [-0.3, 0.85, 0.45],
];

export function geodesicDriver(meshName = 'geodesic'): LiveDriver {
  let surface: LiveSurface | undefined;
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let positions: Float32Array = new Float32Array(0);
  let indices: ArrayLike<number> = [];
  let field: BufferAttribute | undefined;
  let restore = () => {};
  let fixed: number[] = [];
  let sources = 0;
  // Degrade step: 1 runs on a clustered mesh. A multi-source solve costs about
  // what one source does (one search seeded at every source), so the sources
  // stay the visitor's.
  let level = 0;
  let applied = 0;
  let name = meshName;
  let source: { positions: Float32Array; indices: Uint32Array } | undefined;

  /** The vertex that sticks out furthest towards a direction. */
  function facing(x: number, y: number, z: number): number {
    let best = 0;
    let bestDot = -Infinity;
    for (let v = 0; v < positions.length; v += 3) {
      const d = positions[v] * x + positions[v + 1] * y + positions[v + 2] * z;
      if (d > bestDot) {
        bestDot = d;
        best = v / 3;
      }
    }
    return best;
  }

  /** Registers and draws the clustered mesh (about a quarter of the vertices). */
  async function coarser() {
    const base = source!;
    const coarse = cluster(base.positions, base.indices, meanEdge(base.positions, base.indices) * 2.1);
    name = `${meshName}-coarse`;
    await crater().registerArrays(name, coarse.positions, coarse.indices);
    positions = coarse.positions;
    indices = coarse.indices;
    field = new BufferAttribute(new Float32Array(positions.length / 3).fill(1), 1);
    surface!.setIndexed(positions, coarse.indices, { field });
    fixed = FIXED.map((d) => facing(...d));
  }

  return {
    lanes: ['cpu', 'emit', 'resident'],
    preferred: 'cpu',
    budget: 40,
    pointer: true,
    params: [
      { kind: 'stepper', key: 'sources', label: 'Sources', hint: 'Source vertices of the solve; the field is the distance to the nearest.', min: 1, max: 4, value: 2, period: 3.5 },
      { kind: 'range', key: 'height', label: 'Walker height', hint: 'Latitude of the path the walking source follows.', min: -60, max: 60, value: 0, step: 1, unit: '°', period: 10 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      source = mesh;
      name = meshName;
      applied = 0;
      positions = mesh.positions;
      indices = mesh.indices;
      field = new BufferAttribute(new Float32Array(positions.length / 3).fill(1), 1);
      surface = new LiveSurface(ctx.plate, ctx.model, { field: true });
      surface.setIndexed(positions, mesh.indices, { field });
      surface.uniforms.uIsoCount.value = 26;
      fixed = FIXED.map((d) => facing(...d));
      restore = takeOver(ctx.plate);
      if (level >= 1) await coarser();
      applied = level;
    },
    async step(t: number, lane, pointer: PointerInput | null, params) {
      const ctx = context;
      if (!ctx) return null;
      if (applied !== level) {
        applied = level;
        if (level >= 1) await coarser();
      }
      const az = t * 0.32;
      const el = ((params.height as number) * Math.PI) / 180;
      const walker = pointer ? vertexAt(aimAt(ctx, pointer), positions, indices) : facing(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
      const list = [walker, ...fixed.slice(0, (params.sources as number) - 1)];
      sources = list.length;
      const seeds = new Uint32Array(list);
      if (ctx !== context) return null;
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present<number>({
          op: 'geodesic-resident', name, sources: seeds, pixelRatio: Math.min(devicePixelRatio, 2),
        });
        if (ctx !== context) return null;
        if (surface) surface.visible = false;
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Float32Array>(name, 'geodesic', seeds)
        : await crater().gpu<Float32Array>(name, 'geodesic', seeds);
      if (ctx !== context) return null;
      direct?.hide();
      if (surface) surface.visible = true;
      const d = reply.value;
      let max = 0;
      for (let i = 0; i < d.length; i++) if (Number.isFinite(d[i]) && d[i] > max) max = d[i];
      const a = field!.array as Float32Array;
      for (let i = 0; i < d.length; i++) a[i] = Number.isFinite(d[i]) && max > 0 ? d[i] / max : 1;
      field!.needsUpdate = true;
      return reply.ms;
    },
    degrade() {
      if (level >= 1) return false;
      level++;
      return true;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${sources} source${sources === 1 ? '' : 's'} · edge-graph${level >= 1 ? ` · ${(positions.length / 3).toLocaleString('en-US')} vertices` : ''}`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      restore();
    },
  };
}
