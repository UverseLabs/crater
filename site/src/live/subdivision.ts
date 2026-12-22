// Subdivision, live every frame: a coarse cage (a low-poly model from
// data/models.json, or a ring-shaped torus cage without one) breathes and
// twists, and every frame Crater subdivides it again. Loop rounds the cage
// into a smooth surface; midpoint splits every triangle in four and keeps
// the facets (each page shows its own scheme). The cage is drawn in ink over
// the refined surface. Its options: the subdivision level (how many times
// subdivide_mesh runs, 0 → 3) and how far the cage twists.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';
import { SimplifiedView } from './resident-canvas';

type Refined = { positions: Float32Array; indices: Uint32Array };

const U = 12;
const V = 6;

/** Each edge of a triangle mesh once (an edge shared by two triangles is
 * drawn once: half the quads, and a translucent veil does not darken twice). */
function wire(indices: Uint32Array): Uint32Array {
  const seen = new Set<number>();
  let vertices = 0;
  for (let i = 0; i < indices.length; i++) vertices = Math.max(vertices, indices[i] + 1);
  const pairs = new Uint32Array(indices.length * 2);
  let n = 0;
  for (let f = 0; f < indices.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[f + k];
      const b = indices[f + ((k + 1) % 3)];
      const key = a < b ? a * vertices + b : b * vertices + a;
      if (seen.has(key)) continue;
      seen.add(key);
      pairs[n++] = a;
      pairs[n++] = b;
    }
  }
  return pairs.slice(0, n);
}

/** The refined wire per level, from a driver's own cache: a level's
 * topology is the same every frame (only positions move), so its edges are
 * found once. */
function refinedWire(cache: Map<string, Uint32Array>, level: number, indices: Uint32Array): Uint32Array {
  const key = `${level}:${indices.length}:${indices[0]}:${indices[indices.length - 1]}`;
  let pairs = cache.get(key);
  if (!pairs) {
    if (cache.size > 8) cache.clear();
    pairs = wire(indices);
    cache.set(key, pairs);
  }
  return pairs;
}

/** The procedural cage's name: a U × V torus grid generated here. */
export const TORUS_CAGE = 'torus-cage';

/** Indices of a U × V torus grid. */
function torusIndices(): Uint32Array {
  const out: number[] = [];
  for (let i = 0; i < U; i++) {
    for (let j = 0; j < V; j++) {
      const a = i * V + j;
      const b = ((i + 1) % U) * V + j;
      const c = ((i + 1) % U) * V + ((j + 1) % V);
      const d = i * V + ((j + 1) % V);
      out.push(a, c, b, a, d, c);
    }
  }
  return new Uint32Array(out);
}

export function subdivisionDriver(meshName = TORUS_CAGE, scheme: 'loop' | 'midpoint' = 'loop'): LiveDriver {
  const canvas = typeof HTMLCanvasElement !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let surface: LiveSurface | undefined;
  let cageLines: LiveLines | undefined;
  const refinedWires = new Map<string, Uint32Array>();
  let refined: LiveLines | undefined;
  let restore = () => {};
  const box = { c: [0, 0, 0] as [number, number, number], r: 1 };
  let indices = torusIndices();
  let pairs = wire(indices);
  /** A model cage at rest, or null for the procedural torus. */
  let rest: Float32Array | null = null;
  let maxLevel = 3;
  let level = 0;
  let triangles = indices.length / 3;

  /** The model cage twisted about the vertical axis (more with height) and breathing. */
  function modelCage(t: number, twistAmount: number): Float32Array {
    const src = rest!;
    const out = new Float32Array(src.length);
    const turn = twistAmount * Math.sin(t * 0.7);
    const breathe = 1 + 0.04 * Math.sin(t * 1.3);
    for (let v = 0; v < src.length; v += 3) {
      const x = src[v], y = src[v + 1], z = src[v + 2];
      const a = turn * y * 0.6;
      const c = Math.cos(a), s = Math.sin(a);
      out[v] = (x * c - z * s) * breathe;
      out[v + 1] = y;
      out[v + 2] = (x * s + z * c) * breathe;
    }
    return out;
  }

  function cage(t: number, twistAmount: number): Float32Array {
    if (rest) return modelCage(t, twistAmount);
    const out = new Float32Array(U * V * 3);
    const R = box.r * 0.5;
    const [cx, cy, cz] = box.c;
    for (let i = 0; i < U; i++) {
      const a = (i / U) * Math.PI * 2;
      // The tube breathes and twists as it goes round.
      const r = box.r * (0.24 + 0.06 * Math.sin(a * 3 + t * 1.2));
      const twist = twistAmount * Math.sin(t * 0.7) * Math.cos(a);
      for (let j = 0; j < V; j++) {
        const b = (j / V) * Math.PI * 2 + twist;
        const k = (i * V + j) * 3;
        const ring = R + r * Math.cos(b);
        out[k] = cx + Math.cos(a) * ring;
        out[k + 1] = cy + r * Math.sin(b) * 1.15;
        out[k + 2] = cz + Math.sin(a) * ring;
      }
    }
    return out;
  }

  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the GPU mesh directly.',
    gpuBlocked: (params) => params.level === 0 ? 'Choose level 1 or higher to subdivide on the GPU.' : undefined,
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'stepper', key: 'level', label: 'Level', hint: 'levels: each one splits every triangle in four.', min: 0, max: 3, value: 2, period: 1.6 },
      { kind: 'range', key: 'twist', label: 'Twist', hint: 'How far the cage twists about its axis as it moves (input).', min: 0, max: 60, value: 30, step: 1, unit: '°', period: 13 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      if (meshName !== TORUS_CAGE) {
        const mesh = await useMesh(meshName, ctx.meshBase);
        rest = mesh.positions;
        indices = mesh.indices;
        pairs = wire(indices);
        triangles = indices.length / 3;
      }
      surface = new LiveSurface(ctx.plate, ctx.model);
      // Each refined edge once now (was twice): the strength of two
      // overlapping 0.14 / 0.24 veils.
      refined = new LiveLines(ctx.model, scheme === 'loop' ? 0.26 : 0.42, 'mesh');
      cageLines = new LiveLines(ctx.model, 0.85, 'helper');
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      level = Math.min(maxLevel, params.level as number);
      const positions = cage(t, ((params.twist as number) * Math.PI) / 180);
      const args = { positions, indices, levels: level, loop: scheme === 'loop' };
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({ op: 'subdivision-resident', ...args });
        if (context !== ctx) return null;
        triangles = reply.value;
        surface!.visible = false;
        refined!.visible = false;
        cageLines?.setEdges(positions, pairs);
        return reply.ms;
      }
      const reply = lane === 'emit'
        ? await crater().call<Refined>({ op: 'subdivision-emit', ...args })
        : await crater().siteFn<Refined>('subdivide', positions, indices, level, args.loop);
      if (context !== ctx) return null;
      direct?.hide();
      surface!.visible = true;
      refined!.visible = true;
      const mesh = reply.value;
      triangles = mesh.indices.length / 3;
      surface?.setFaces(mesh.positions, mesh.indices);
      refined?.setEdges(mesh.positions, refinedWire(refinedWires, level, mesh.indices));
      cageLines?.setEdges(positions, pairs);
      return reply.ms;
    },
    degrade() {
      if (maxLevel <= 2) return false;
      maxLevel--;
      return true;
    },
    status: () => `${scheme === 'loop' ? 'Loop' : 'midpoint'} · level ${level} · ${triangles.toLocaleString('en-US')} triangles`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      cageLines?.dispose();
      refined?.dispose();
      restore();
    },
  };
}
