// Adjacency, live every frame: bites move over the part and remove the faces
// they cover; Crater rebuilds the edge-to-face incidence, and the boundary
// edges it finds are drawn in ink. Its options are the input it is given: the
// bite radius and how many bites are taken (each opens its own boundary loop).
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

export function adjacencyDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let lines: LiveLines | undefined;
  let mesh: { positions: Float32Array; indices: Uint32Array } | undefined;
  let restore = () => {};
  let boundary = 0;
  let removed = 0;
  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU result directly.',
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'bite', label: 'Bite radius', hint: 'Faces within this distance of a bite are removed.', min: 0.15, max: 0.6, value: 0.36, step: 0.01, sweep: [0.1, 0.9] },
      { kind: 'stepper', key: 'bites', label: 'Bites', hint: 'How many bites are taken; each opens a boundary loop.', min: 1, max: 3, value: 1, period: 4 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      mesh = await useMesh(meshName, ctx.meshBase);
      surface = new LiveSurface(ctx.plate, ctx.model, {}, true);
      lines = new LiveLines(ctx.model);
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      const { positions, indices } = mesh!;
      const bite = params.bite as number;
      const count = params.bites as number;
      // The bites are spread evenly around the part and travel together.
      const centres: number[] = [];
      for (let b = 0; b < count; b++) {
        const az = t * 0.5 + (b * 2 * Math.PI) / count;
        const el = 0.5 * Math.sin(t * 0.31 + b * 1.7);
        const r = 1.05;
        centres.push(Math.sin(az) * Math.cos(el) * r, Math.sin(el) * r, Math.cos(az) * Math.cos(el) * r);
      }
      const keep: number[] = [];
      for (let f = 0; f < indices.length; f += 3) {
        const v = indices[f] * 3;
        let inside = false;
        for (let c = 0; c < centres.length && !inside; c += 3) {
          const dx = positions[v] - centres[c], dy = positions[v + 1] - centres[c + 1], dz = positions[v + 2] - centres[c + 2];
          inside = dx * dx + dy * dy + dz * dz < bite * bite;
        }
        if (!inside) keep.push(indices[f], indices[f + 1], indices[f + 2]);
      }
      const subset = new Uint32Array(keep);
      removed = (indices.length - subset.length) / 3;
      if (lane === 'resident' && context) {
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'topology-resident', call: 'boundaryEdges', name: meshName, indices: subset,
        });
        if (!surface || !lines) return null;
        boundary = reply.value;
        surface.setFaces(positions, subset);
        lines.visible = false;
        return reply.ms;
      }
      const reply = lane === 'emit'
        ? await crater().call<Uint32Array>({ op: 'topology', call: 'boundaryEdges', name: meshName, indices: subset })
        : await crater().site<Uint32Array>(meshName, 'boundaryEdges', subset);
      boundary = reply.value.length / 2;
      surface?.setFaces(positions, subset);
      direct?.hide();
      if (lines) lines.visible = true;
      lines?.setEdges(positions, reply.value);
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${removed.toLocaleString('en-US')} faces removed · ${boundary.toLocaleString('en-US')} boundary edges`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      surface = undefined;
      lines?.dispose();
      lines = undefined;
      restore();
    },
  };
}
