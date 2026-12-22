// Convex hull, live every frame: a coil spring is squeezed, stretched and
// twisted, and Crater builds the exact convex hull of all its vertices again;
// the hull is drawn as an ink cage around the spring. The hull itself has no
// tuning, so its options are the input: how far the coil is squeezed along
// its axis and how far its axis bends; the twist turns on its own.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

type HullMesh = { positions: Float32Array; indices: Uint32Array };

/** The unique edges of a triangle list, as segment endpoints. */
function edges(positions: Float32Array, indices: Uint32Array): Float32Array {
  const seen = new Set<number>();
  const out: number[] = [];
  const n = positions.length / 3;
  for (let f = 0; f < indices.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[f + k];
      const b = indices[f + ((k + 1) % 3)];
      const key = Math.min(a, b) * n + Math.max(a, b);
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(positions[a * 3], positions[a * 3 + 1], positions[a * 3 + 2], positions[b * 3], positions[b * 3 + 1], positions[b * 3 + 2]);
    }
  }
  return new Float32Array(out);
}

export function hullDriver(meshName = 'spring'): LiveDriver {
  let surface: LiveSurface | undefined;
  let cage: LiveLines | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let rest: Float32Array = new Float32Array(0);
  let indices: Uint32Array = new Uint32Array(0);
  let hullTriangles = 0;

  function deform(t: number, squeeze: number, bend: number): Float32Array {
    const twist = 0.6 * Math.sin(t * 0.41);
    const out = new Float32Array(rest.length);
    for (let v = 0; v < rest.length; v += 3) {
      const y = rest[v + 1] * squeeze;
      const a = twist * rest[v + 1];
      const c = Math.cos(a), s = Math.sin(a);
      const x = rest[v] * c - rest[v + 2] * s;
      const z = rest[v] * s + rest[v + 2] * c;
      // Bend: the axis curves towards +x along its height.
      out[v] = x + bend * y * y;
      out[v + 1] = y;
      out[v + 2] = z;
    }
    return out;
  }

  return {
    lanes: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? undefined : 'This browser cannot draw the GPU mesh directly.',
    pauseOnGpu: true,
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'squeeze', label: 'Axial scale', hint: 'Squeezes or stretches the coil along its axis.', min: 0.45, max: 1.25, value: 0.85, step: 0.01, unit: '×' },
      { kind: 'range', key: 'bend', label: 'Bend', hint: 'Curves the axis of the coil sideways; the hull leans with it.', min: -0.5, max: 0.5, value: 0.2, step: 0.01, period: 12 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      indices = mesh.indices;
      surface = new LiveSurface(ctx.plate, ctx.model);
      cage = new LiveLines(ctx.model, 0.3, 'mesh');
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      const points = deform(t, params.squeeze as number, params.bend as number);
      if (lane === 'resident' && context) {
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({ op: 'hull-resident', points });
        if (!context) return null;
        hullTriangles = reply.value;
        if (cage) cage.visible = false;
        surface?.setIndexed(points, indices);
        return reply.ms;
      }
      direct?.hide();
      if (cage) cage.visible = true;
      const reply = lane === 'cpu'
        ? await crater().siteFn<HullMesh>('siteHull', points)
        : await crater().gpu<HullMesh>(meshName, 'hull', points);
      const hull = reply.value;
      hullTriangles = hull.indices.length / 3;
      surface?.setIndexed(points, indices);
      cage?.setSegments(edges(hull.positions, hull.indices));
      return reply.ms;
    },
    status: () => `${(rest.length / 3).toLocaleString('en-US')} points → ${hullTriangles.toLocaleString('en-US')} hull triangles`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      cage?.dispose();
      restore();
    },
  };
}
