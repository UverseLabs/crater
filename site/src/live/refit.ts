// Moving-mesh queries, live every frame: the part ripples, and every frame
// Crater takes the new vertex positions, refits its search tree in place and
// casts a block of rays from an orbiting scanner; the first hits are ink
// points on the moving surface. The scanner's middle ray goes to what is
// under the pointer. Its options are the query's inputs: how far
// the surface moves (the ripple's amplitude) and the rays per side.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import { bounds } from './closest';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { aimAt, scannerAt, type Vec3 } from './aim';
import { LivePoints, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

/** The most rays per side the frame budget allows, finest first. */
const SIZES = [36, 26, 18];

export function refitDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let hits: LivePoints | undefined;
  let mesh: { positions: Float32Array; indices: Uint32Array } | undefined;
  let box = { c: [0, 0, 0] as [number, number, number], r: 1 };
  let restore = () => {};
  let level = 0;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let hitCount = 0;
  let context: LiveContext | undefined;

  function ripple(t: number, amplitude: number): Float32Array {
    const from = mesh!.positions;
    const out = new Float32Array(from.length);
    const [cx, cy, cz] = box.c;
    for (let i = 0; i < from.length; i += 3) {
      const x = from[i] - cx;
      const y = from[i + 1] - cy;
      const z = from[i + 2] - cz;
      // A travelling radial wave, `amplitude` of the radius.
      const s = 1 + amplitude * Math.sin((y / box.r) * 7 - t * 2.4) * Math.cos((x / box.r) * 3 + t * 0.8);
      out[i] = cx + x * s;
      out[i + 1] = cy + y * s;
      out[i + 2] = cz + z * s;
    }
    return out;
  }

  /** The scanner on its own orbit, looking at the part's centre. */
  function orbit(azimuth: number, elevation: number): { eye: Vec3; dir: Vec3 } {
    const d = box.r * 3;
    const [cx, cy, cz] = box.c;
    const out: Vec3 = [Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation)];
    return { eye: [cx + out[0] * d, cy + out[1] * d, cz + out[2] * d], dir: [-out[0], -out[1], -out[2]] };
  }

  function rays({ eye, dir: f }: { eye: Vec3; dir: Vec3 }, n: number): Float32Array {
    const rl = Math.hypot(f[2], f[0]) || 1;
    const r = [-f[2] / rl, 0, f[0] / rl];
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    const half = Math.tan((20 * Math.PI) / 180);
    const out = new Float32Array(n * n * 6);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const x = (((i + 0.5) / n) * 2 - 1) * half;
        const y = (((j + 0.5) / n) * 2 - 1) * half;
        out.set([eye[0], eye[1], eye[2], f[0] + r[0] * x + u[0] * y, f[1] + r[1] * x + u[1] * y, f[2] + r[2] * x + u[2] * y], (j * n + i) * 6);
      }
    }
    return out;
  }

  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw ray hits directly on the GPU.',
    preferred: 'cpu',
    budget: 30,
    pointer: true,
    params: [
      { kind: 'range', key: 'amplitude', label: 'Ripple', hint: 'How far the vertices move each frame, as a share of the radius.', min: 0, max: 20, value: 9, step: 0.5, unit: '%', period: 11 },
      { kind: 'range', key: 'rays', label: 'Rays', hint: 'Rays per side of the scanner’s block; each finds its first hit.', min: 8, max: 36, value: 30, step: 2, unit: 'per side', period: 13 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      mesh = await useMesh(meshName, ctx.meshBase);
      box = bounds(mesh.positions);
      surface = new LiveSurface(ctx.plate, ctx.model);
      hits = new LivePoints(ctx.model, 2.8);
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, pointer: PointerInput | null, params) {
      const moved = ripple(t, (params.amplitude as number) / 100);
      if (!context) return null;
      const scanner = pointer ? scannerAt(aimAt(context, pointer), box.c, box.r * 3) : orbit(t * 0.6, 0.4 * Math.sin(t * 0.29));
      const block = rays(scanner, Math.min(SIZES[level], params.rays as number));
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const rays = new Float32Array(block.length / 6 * 7);
        for (let i = 0, j = 0; i < block.length; i += 6, j += 7) {
          rays.set(block.subarray(i, i + 6), j);
          rays[j + 6] = 3.4028234663852886e38;
        }
        const result = await direct.present({
          op: 'rays-resident', name: meshName, rays, moved, lift: box.r * 0.015, ratio: Math.min(2, devicePixelRatio), trail: 1, reset: true,
        });
        if (!context) return null;
        hitCount = result.value;
        surface?.setFaces(moved, mesh!.indices);
        if (hits) hits.points.visible = false;
        return result.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Float32Array>(meshName, 'refitRays', moved, block)
        : await crater().gpu<Float32Array>(meshName, 'refitRays', moved, block);
      if (!context) return null;
      direct?.hide();
      if (hits) hits.points.visible = true;
      const v = reply.value;
      const out: number[] = [];
      // Each hit is drawn a hair towards its scanner, so the surface does not hide it.
      const lift = box.r * 0.015;
      for (let i = 0; i < v.length; i += 4) {
        if (Number.isNaN(v[i])) continue;
        const r = (i / 4) * 6;
        const k = lift / (Math.hypot(block[r + 3], block[r + 4], block[r + 5]) || 1);
        out.push(v[i] - block[r + 3] * k, v[i + 1] - block[r + 4] * k, v[i + 2] - block[r + 5] * k);
      }
      hitCount = out.length / 3;
      surface?.setFaces(moved, mesh!.indices);
      hits?.set(new Float32Array(out));
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= SIZES.length) return false;
      level++;
      return true;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${mesh ? (mesh.positions.length / 3).toLocaleString('en-US') : 0} vertices moved · ${hitCount.toLocaleString('en-US')} hits`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      hits?.dispose();
      restore();
    },
  };
}
