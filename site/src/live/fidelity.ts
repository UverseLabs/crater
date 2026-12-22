// Sampled surface fidelity, live every frame: a copy of the part ripples, and
// every frame Crater measures how far that copy is from the original: the
// sampled Chamfer mean and RMS distances and both bounds of the directed
// Hausdorff distance. The original stays as a faint wire; the copy is the
// plaster. A ruler stands on the part's axis, drawn to scale in model units:
// its length is the Hausdorff upper bound, and its ticks, from the foot, are
// the mean, the RMS and the Hausdorff lower bound. Options: how far the copy
// ripples, and the samples per source triangle edge (n² samples per
// triangle; the upper bound closes in on the lower one as n grows).
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { LiveLines, LiveSurface, LiveWire, sectionWire, takeOver } from './kit';
import { useMesh } from './models';
import { vertexNormals } from './models/geometry';
import type { Lane } from './protocol';

interface Fidelity {
  mean: number;
  rms: number;
  hausdorff: number;
  upperBound: number;
  samples: number;
}

/** Half width of a ruler tick, model units. */
const TICK = 0.045;

export function fidelityDriver(meshName = 'blob'): LiveDriver {
  let surface: LiveSurface | undefined;
  let original: LiveWire | undefined;
  let ruler: LiveLines | undefined;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let rest: Float32Array = new Float32Array(0);
  let normals: Float32Array = new Float32Array(0);
  let indices: Uint32Array = new Uint32Array(0);
  /** Where the ruler stands: on the axis, just above the part. */
  let foot: [number, number, number] = [0, 1, 0];
  let last: Fidelity | null = null;
  /** The most samples per edge this device keeps up with. */
  let limit = 3;
  let plotted = 0;

  /** The copy: every vertex moved along its normal by a travelling ripple of at most `amplitude`. */
  function ripple(t: number, amplitude: number): Float32Array {
    const out = new Float32Array(rest.length);
    for (let v = 0; v < rest.length; v += 3) {
      const x = rest[v], y = rest[v + 1], z = rest[v + 2];
      const d = amplitude * Math.sin(5.5 * y + 1.7 * t) * Math.cos(3.5 * x - 2.5 * z + 0.9 * t);
      out[v] = x + normals[v] * d;
      out[v + 1] = y + normals[v + 1] * d;
      out[v + 2] = z + normals[v + 2] * d;
    }
    return out;
  }

  /** The ruler: a stem of the upper bound's length and a cross tick at each value. */
  function rulerSegments(f: Fidelity): Float32Array {
    const [x, y, z] = foot;
    const out: number[] = [x, y, z, x, y + f.upperBound, z];
    for (const h of [0, f.mean, f.rms, f.hausdorff, f.upperBound]) {
      out.push(x - TICK, y + h, z, x + TICK, y + h, z);
      out.push(x, y + h, z - TICK, x, y + h, z + TICK);
    }
    return new Float32Array(out);
  }

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw GPU measurements directly.',
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'amplitude', label: 'Ripple', hint: 'How far the copy’s surface moves off the original, at most.', min: 0, max: 0.2, value: 0.08, step: 0.005, digits: 3, sweep: [0.1, 1], period: 11 },
      { kind: 'stepper', key: 'subdivisions', label: 'Samples per edge', hint: 'subdivisions_per_edge: n² samples per source triangle. The upper bound adds the longest source edge over n.', min: 1, max: 3, value: 1, period: 6 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      indices = mesh.indices;
      normals = vertexNormals(rest, indices);
      let top = -Infinity;
      for (let v = 1; v < rest.length; v += 3) top = Math.max(top, rest[v]);
      foot = [0, top + 0.06, 0];
      surface = new LiveSurface(ctx.plate, ctx.model);
      original = new LiveWire(ctx.model, sectionWire(rest, indices, [5, 9, 5]));
      ruler = new LiveLines(ctx.model, 1, 'result', { overlay: true });
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane: Lane, _pointer, params) {
      const copy = ripple(t, params.amplitude as number);
      const n = Math.min(limit, params.subdivisions as number);
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'fidelity-resident', name: meshName, positions: copy, subdivisions: n, origin: foot,
        });
        last = null;
        plotted = reply.value;
        if (ruler) ruler.visible = false;
        surface?.setIndexed(copy, indices);
        return reply.ms;
      }
      const reply =
        lane === 'cpu'
          ? await crater().site<Fidelity>(meshName, 'fidelity', copy, indices, n)
          : await crater().gpu<Fidelity>(meshName, 'fidelity', copy, indices, n);
      direct?.hide();
      if (ruler) ruler.visible = true;
      last = reply.value;
      surface?.setIndexed(copy, indices);
      ruler?.setSegments(rulerSegments(last));
      return reply.ms;
    },
    degrade() {
      if (limit <= 1) return false;
      limit--;
      return true;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () =>
      last
        ? `mean ${last.mean.toFixed(4)} · RMS ${last.rms.toFixed(4)} · Hausdorff ${last.hausdorff.toFixed(4)} to ${last.upperBound.toFixed(4)} · ${fmt(last.samples)} samples`
        : plotted ? `Distance ruler · ${fmt(plotted)} samples` : '',
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      original?.dispose();
      ruler?.dispose();
      restore();
    },
  };
}
