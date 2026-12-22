// Surface area and signed volume, live every frame: a turned part breathes and
// pinches, and Crater measures its area and signed volume again. Two ink
// rings trace the sphere of the same volume, so the number has a shape: it
// grows and shrinks with the part. On GPU → CPU each result is checked
// against the measurement's CPU definition (`reference_measurement`), which
// the GPU equals bit for bit; the readout says so. The options shape the
// input: how far the surface swells, a waist that pinches it, and a mirror,
// which reverses the orientation, so the signed volume changes sign while
// the area stays.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { vertexNormals } from './models/geometry';
import { useMesh } from './models';
import type { Lane } from './protocol';

interface Measured {
  surfaceArea: number;
  signedVolume: number;
  reference?: { surfaceArea: number; signedVolume: number };
}

/** Segments of two great circles of radius `r` about `c` (horizontal and vertical). */
function rings(c: [number, number, number], r: number, n = 96): Float32Array {
  const out = new Float32Array(n * 2 * 6);
  let k = 0;
  for (let ring = 0; ring < 2; ring++) {
    for (let i = 0; i < n; i++) {
      for (const a of [(i / n) * Math.PI * 2, ((i + 1) / n) * Math.PI * 2]) {
        const u = Math.cos(a) * r;
        const w = Math.sin(a) * r;
        out[k++] = c[0] + u;
        out[k++] = c[1] + (ring ? w : 0);
        out[k++] = c[2] + (ring ? 0 : w);
      }
    }
  }
  return out;
}

export function measureDriver(meshName = 'pawn'): LiveDriver {
  let surface: LiveSurface | undefined;
  let sphere: LiveLines | undefined;
  let rest: Float32Array = new Float32Array(0);
  let normals: Float32Array = new Float32Array(0);
  let indices: Uint32Array = new Uint32Array(0);
  /** The triangles wound the other way, to draw the mirrored part front-facing (Crater measures the mirror as it is). */
  let flipped: Uint32Array = new Uint32Array(0);
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let last: Measured | null = null;
  let lastLane: Lane = 'cpu';
  let centre: [number, number, number] = [0, 0, 0];

  /** The part swollen along its normals, pinched at a travelling waist, and optionally mirrored. */
  function deform(t: number, swell: number, pinch: number, mirror: boolean): Float32Array {
    const out = new Float32Array(rest.length);
    const waist = 0.25 * Math.sin(t * 0.7);
    for (let v = 0; v < rest.length; v += 3) {
      const x = rest[v], y = rest[v + 1], z = rest[v + 2];
      const breathe = swell * (0.6 + 0.4 * Math.sin(t * 1.3 + y * 2.2));
      const squeeze = 1 - pinch * Math.exp(-((y - waist) ** 2) * 18);
      out[v] = (x + normals[v] * breathe) * squeeze * (mirror ? -1 : 1);
      out[v + 1] = y + normals[v + 1] * breathe;
      out[v + 2] = (z + normals[v + 2] * breathe) * squeeze;
    }
    return out;
  }

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw GPU measurements directly.',
    preferred: 'emit',
    budget: 30,
    params: [
      { kind: 'range', key: 'swell', label: 'Swell', hint: 'Pushes the surface out along its normals, breathing up the part.', min: 0, max: 0.08, value: 0.03, step: 0.002, sweep: [0.05, 1] },
      { kind: 'range', key: 'pinch', label: 'Waist', hint: 'Pinches a waist that travels up and down the part.', min: 0, max: 60, value: 25, step: 1, unit: '%', period: 11 },
      { kind: 'toggle', key: 'mirror', label: 'Mirror', hint: 'Reflects the part: its winding reverses, so the signed volume turns negative.', value: false, period: 6 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      indices = mesh.indices;
      flipped = indices.slice();
      for (let i = 0; i < flipped.length; i += 3) [flipped[i + 1], flipped[i + 2]] = [flipped[i + 2], flipped[i + 1]];
      normals = vertexNormals(rest, indices);
      let cx = 0, cy = 0, cz = 0;
      for (let v = 0; v < rest.length; v += 3) {
        cx += rest[v];
        cy += rest[v + 1];
        cz += rest[v + 2];
      }
      const n = rest.length / 3 || 1;
      centre = [cx / n, cy / n, cz / n];
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setIndexed(rest, indices);
      // Drawn over the part (no depth test): the sphere mostly lies inside it.
      sphere = new LiveLines(ctx.model, 0.55, 'helper', { overlay: true });
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane: Lane, _pointer, params) {
      const mirror = params.mirror as boolean;
      const positions = deform(t, params.swell as number, (params.pinch as number) / 100, mirror);
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'measure-resident', name: meshName, positions,
          origin: [mirror ? -centre[0] : centre[0], centre[1], centre[2]],
        });
        last = null;
        lastLane = lane;
        if (sphere) sphere.visible = false;
        surface?.setIndexed(positions, mirror ? flipped : indices);
        return reply.ms;
      }
      const reply = await crater().call<Measured>({ op: 'measure', name: meshName, lane, positions, reference: lane !== 'cpu' });
      direct?.hide();
      if (sphere) sphere.visible = true;
      last = reply.value;
      lastLane = lane;
      // The sphere of the same volume, about the part's centre (mirrored with it).
      const r = Math.cbrt((3 * Math.abs(last.signedVolume)) / (4 * Math.PI));
      sphere?.setSegments(rings([mirror ? -centre[0] : centre[0], centre[1], centre[2]], r));
      surface?.setIndexed(positions, mirror ? flipped : indices);
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => {
      if (!last) return lastLane === 'resident' ? 'Equal-volume sphere' : '';
      const head = `area ${last.surfaceArea.toFixed(5)} · volume ${last.signedVolume.toFixed(5)}`;
      if (lastLane === 'cpu' || !last.reference) return head;
      const same = Object.is(last.surfaceArea, last.reference.surfaceArea) && Object.is(last.signedVolume, last.reference.signedVolume);
      return `${head} · ${same ? 'bit-identical to its CPU definition' : 'differs from its CPU definition'}`;
    },
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      sphere?.dispose();
      restore();
    },
  };
}
