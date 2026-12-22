// Curvature, live every frame: a torus knot breathes under a slow travelling
// wave, and Crater measures the signed mean curvature at every vertex again;
// the plate draws it as isolines, saddles and bulges in their own bands. Its
// options shape the input surface: the height of the travelling ripples and
// how many of them run along the tube.
import { BufferAttribute } from 'three';
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { LiveSurface, takeOver } from './kit';
import { vertexNormals } from './models/geometry';
import { useMesh } from './models';
import { SimplifiedView } from './resident-canvas';

export function curvatureDriver(meshName = 'knot'): LiveDriver {
  const canvas = typeof HTMLCanvasElement !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let surface: LiveSurface | undefined;
  let rest: Float32Array = new Float32Array(0);
  let normals: Float32Array = new Float32Array(0);
  let indices: Uint32Array = new Uint32Array(0);
  let field: BufferAttribute | undefined;
  let restore = () => {};
  let range: number | undefined;

  /** The knot displaced along its normals by travelling ripples of height `amp`, `freq` times as dense as the base wave. */
  function deform(t: number, amp: number, freq: number): Float32Array {
    const out = new Float32Array(rest.length);
    for (let v = 0; v < rest.length; v += 3) {
      const x = rest[v], y = rest[v + 1], z = rest[v + 2];
      const d = amp * (Math.sin(x * 2 * freq + t * 1.1) * Math.cos(z * 1.5 * freq - t * 0.8) + 0.57 * Math.sin(y * 3 * freq - t * 1.6));
      out[v] = x + normals[v] * d;
      out[v + 1] = y + normals[v + 1] * d;
      out[v + 2] = z + normals[v + 2] * d;
    }
    return out;
  }

  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the GPU field directly.',
    preferred: 'cpu',
    budget: 40,
    params: [
      { kind: 'range', key: 'amp', label: 'Ripple height', hint: 'How far the ripples push the surface along its normals.', min: 0, max: 0.06, value: 0.035, step: 0.001, sweep: [0.08, 1] },
      { kind: 'stepper', key: 'freq', label: 'Ripple density', hint: 'How many ripples run along the tube.', min: 1, max: 4, value: 2, period: 4 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      indices = mesh.indices;
      normals = vertexNormals(rest, indices);
      field = new BufferAttribute(new Float32Array(rest.length / 3).fill(0.5), 1);
      surface = new LiveSurface(ctx.plate, ctx.model, { field: true });
      surface.setIndexed(rest, indices, { field });
      surface.uniforms.uIsoCount.value = 28;
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      const positions = deform(t, params.amp as number, params.freq as number);
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({ op: 'curvature-resident', name: meshName, positions });
        if (ctx !== context) return null;
        // Keep the base material between contour lines. The resident field
        // drives the overlay and its range never crosses back to the CPU.
        (field!.array as Float32Array).fill(14.5 / 28);
        field!.needsUpdate = true;
        surface?.setIndexed(positions, indices, { field: field! });
        range = undefined;
        return reply.ms;
      }
      const reply = lane === 'emit'
        ? await crater().gpu<Float32Array>(meshName, 'curvature', positions)
        : await crater().site<Float32Array>(meshName, 'curvature', positions);
      const h = reply.value;
      if (ctx !== context) return null;
      direct?.hide();
      // The CPU and GPU both use NaN when signed curvature is undefined.
      if (lane === 'emit' && (h.length !== rest.length / 3 || h.some(x => Math.abs(x) === Infinity))) {
        throw new Error('Invalid GPU curvature.');
      }
      // Symmetric scale: zero curvature sits mid-band, robust to spikes.
      const finite = Array.from(h).filter(Number.isFinite).map(Math.abs).sort((a, b) => a - b);
      range = finite.length ? finite[Math.floor(finite.length * 0.95)] || 1 : 1;
      const a = field!.array as Float32Array;
      for (let i = 0; i < h.length; i++) a[i] = Number.isFinite(h[i]) ? 0.5 + 0.38 * Math.max(-1, Math.min(1, h[i] / range)) : 0.5;
      field!.needsUpdate = true;
      surface?.setIndexed(positions, indices, { field: field! });
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `signed mean curvature${range == null ? '' : ' · range ±' + range.toFixed(1)} · ${(rest.length / 3).toLocaleString('en-US')} vertices`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      restore();
    },
  };
}
