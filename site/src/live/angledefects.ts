// Angle defects, live every frame: a faceted dome is pressed and twisted, and
// Crater measures 2π minus the angle sum at every vertex again. Each defect
// is drawn as an ink needle along the normal, outward where the surface is
// convex and inward at saddles. However the shape moves, the defects add up
// to 4π (Gauss–Bonnet for a sphere); the readout shows the live sum. Its
// options shape the input: the twist, the squash, and the depth of a dent
// that travels round the dome (its rim turns into saddles).
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { vertexNormals } from './models/geometry';
import { useMesh } from './models';

export function angleDefectsDriver(meshName = 'dome'): LiveDriver {
  let surface: LiveSurface | undefined;
  let needles: LiveLines | undefined;
  let rest: Float32Array = new Float32Array(0);
  let normals: Float32Array = new Float32Array(0);
  let indices: Uint32Array = new Uint32Array(0);
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let total: number | undefined;

  /** The dome twisted (degrees per unit height), squashed, and dented where the dent travels. */
  function deform(t: number, twistDeg: number, squash: number, dent: number): Float32Array {
    const out = new Float32Array(rest.length);
    const twist = (twistDeg * Math.PI) / 180;
    // The dent sits on the surface: at the vertex furthest out towards a
    // direction that travels round the dome.
    const az = t * 0.4;
    const dx = Math.sin(az), dy = 0.3, dz = Math.cos(az);
    let at = 0;
    let best = -Infinity;
    for (let v = 0; v < rest.length; v += 3) {
      const d = rest[v] * dx + rest[v + 1] * dy + rest[v + 2] * dz;
      if (d > best) {
        best = d;
        at = v;
      }
    }
    const px = rest[at], py = rest[at + 1], pz = rest[at + 2];
    for (let v = 0; v < rest.length; v += 3) {
      let x = rest[v], y = rest[v + 1], z = rest[v + 2];
      const a = twist * y;
      [x, z] = [x * Math.cos(a) - z * Math.sin(a), x * Math.sin(a) + z * Math.cos(a)];
      y *= squash;
      x /= Math.sqrt(squash);
      z /= Math.sqrt(squash);
      if (dent > 0) {
        const d = -dent * Math.exp(-((rest[v] - px) ** 2 + (rest[v + 1] - py) ** 2 + (rest[v + 2] - pz) ** 2) * 4);
        x += normals[v] * d;
        y += normals[v + 1] * d;
        z += normals[v + 2] * d;
      }
      out[v] = x;
      out[v + 1] = y;
      out[v + 2] = z;
    }
    return out;
  }

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU field directly.',
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'twist', label: 'Twist', hint: 'Turns the dome about its axis, more with height.', min: -40, max: 40, value: 20, step: 1, unit: '°' },
      { kind: 'range', key: 'squash', label: 'Squash', hint: 'Stretches the dome tall or presses it flat, keeping its volume.', min: 0.75, max: 1.3, value: 1, step: 0.01, unit: '×', period: 7 },
      { kind: 'range', key: 'dent', label: 'Dent depth', hint: 'Presses a dent into the side; its rim turns into saddles.', min: 0, max: 0.35, value: 0.15, step: 0.01, period: 11 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      indices = mesh.indices;
      normals = vertexNormals(rest, indices);
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setFaces(rest, indices);
      needles = new LiveLines(ctx.model, 0.9, 'helper');
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      const positions = deform(t, params.twist as number, params.squash as number, params.dent as number);
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({ op: 'field-resident', name: meshName, kind: 'defects', positions });
        surface?.setFaces(positions, indices);
        if (needles) needles.visible = false;
        // The sum is only available when the field is returned to the host.
        total = undefined;
        return reply.ms;
      }
      direct?.hide();
      const reply = lane === 'cpu'
        ? await crater().site<Float32Array>(meshName, 'angleDefects', positions)
        : await crater().gpu<Float32Array>(meshName, 'angleDefects', positions);
      const defects = reply.value;
      const n = vertexNormals(positions, indices);
      const segments = new Float32Array(defects.length * 6);
      total = 0;
      for (let i = 0; i < defects.length; i++) {
        const d = defects[i];
        total += d;
        const k = Math.max(-0.35, Math.min(0.35, d * 2.2));
        const v = i * 3;
        segments.set([positions[v], positions[v + 1], positions[v + 2], positions[v] + n[v] * k, positions[v + 1] + n[v + 1] * k, positions[v + 2] + n[v + 2] * k], i * 6);
      }
      surface?.setFaces(positions, indices);
      needles?.setSegments(segments);
      if (needles) needles.visible = true;
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => {
      const vertices = `${(rest.length / 3).toLocaleString('en-US')} vertices`;
      return total === undefined ? vertices : `Σ defects ${(total / Math.PI).toFixed(4)}π · ${vertices}`;
    },
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      needles?.dispose();
      restore();
    },
  };
}
