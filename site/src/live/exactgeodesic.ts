// Exact geodesic distance and path, live: on a pebble, Crater solves the
// exact polyhedral geodesic from a source vertex (window propagation in f64)
// and traces the exact shortest path to a target that orbits the body; the
// path crosses facets straight and is drawn in ink, the distance field as
// isolines. Its options pick the source vertex (each new source is a new
// exact solve; a new target only traces its path) and the height of the
// target's orbit. Position is the point here: the pointer steers the target.
import { aimAt, vertexAt } from './aim';
import { BufferAttribute } from 'three';
import { crater } from './client';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { LiveLines, LivePoints, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

/** Source vertices: the one sticking out furthest towards each direction. */
const SOURCES: Record<string, [number, number, number]> = {
  under: [-0.45, -0.55, -0.7],
  flank: [0.8, 0.3, -0.5],
  crown: [-0.2, 0.9, 0.35],
};

export function exactGeodesicDriver(meshName = 'blob'): LiveDriver {
  let surface: LiveSurface | undefined;
  let path: LiveLines | undefined;
  let ends: LivePoints | undefined;
  let field: BufferAttribute | undefined;
  let restore = () => {};
  let positions: Float32Array = new Float32Array(0);
  let indices: ArrayLike<number> = [];
  let context: LiveContext | undefined;
  let length = NaN;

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

  /** A polyline as segments, lifted a hair off the surface so it reads. */
  function segments(points: Float32Array): Float32Array {
    const lifted = new Float32Array(points.length);
    for (let i = 0; i < points.length; i++) lifted[i] = points[i] * 1.008;
    const n = lifted.length / 3;
    const out = new Float32Array(Math.max(0, n - 1) * 6);
    for (let i = 0; i + 1 < n; i++) out.set(lifted.subarray(i * 3, i * 3 + 6), i * 6);
    return out;
  }

  return {
    lanes: ['cpu'],
    preferred: 'cpu',
    budget: 60,
    pointer: true,
    params: [
      {
        kind: 'choice',
        key: 'source',
        label: 'Source',
        hint: 'The source vertex; a new one is a new exact solve.',
        options: [
          { value: 'under', label: 'Underside' },
          { value: 'flank', label: 'Flank' },
          { value: 'crown', label: 'Crown' },
        ],
        value: 'under',
        period: 4,
      },
      { kind: 'range', key: 'height', label: 'Target height', hint: 'Latitude of the orbit the target vertex follows.', min: -60, max: 60, value: 0, step: 1, unit: '°', period: 11 },
    ],
    async open(ctx: LiveContext) {
      const mesh = await useMesh(meshName, ctx.meshBase);
      context = ctx;
      positions = mesh.positions;
      indices = mesh.indices;
      field = new BufferAttribute(new Float32Array(positions.length / 3).fill(1), 1);
      surface = new LiveSurface(ctx.plate, ctx.model, { field: true });
      surface.setIndexed(positions, mesh.indices, { field });
      surface.uniforms.uIsoCount.value = 22;
      path = new LiveLines(ctx.model, 1);
      ends = new LivePoints(ctx.model, 7);
      restore = takeOver(ctx.plate);
    },
    async step(t: number, _lane, pointer: PointerInput | null, params) {
      const source = facing(...(SOURCES[params.source as string] ?? SOURCES.under));
      const az = t * 0.45;
      const el = ((params.height as number) * Math.PI) / 180;
      const target = pointer && context ? vertexAt(aimAt(context, pointer), positions, indices) : facing(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
      const reply = await crater().site<{ distances: Float32Array; path: Float32Array; length: number }>(meshName, 'exactGeodesic', source, target);
      const { distances, path: points } = reply.value;
      length = reply.value.length;
      let max = 0;
      for (const d of distances) if (Number.isFinite(d) && d > max) max = d;
      const a = field!.array as Float32Array;
      for (let i = 0; i < distances.length; i++) a[i] = Number.isFinite(distances[i]) && max > 0 ? distances[i] / max : 1;
      field!.needsUpdate = true;
      path?.setSegments(segments(points));
      const n = points.length / 3;
      ends?.set(n ? new Float32Array([...points.subarray(0, 3), ...points.subarray((n - 1) * 3, n * 3)].map((c) => c * 1.008)) : new Float32Array(0));
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `exact path ${Number.isFinite(length) ? length.toFixed(4) : '–'} · ${(positions.length / 3).toLocaleString('en-US')} vertices`,
    close() {
      context = undefined;
      surface?.dispose();
      path?.dispose();
      ends?.dispose();
      restore();
    },
  };
}
