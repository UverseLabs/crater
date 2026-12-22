// Crease edges, live every frame: the crease angle (an option) sweeps and
// Crater returns every edge that folds more than it, drawn in ink.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

export function creaseDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let lines: LiveLines | undefined;
  let positions: Float32Array = new Float32Array(0);
  let restore = () => {};
  let angle = 30;
  let edges = 0;
  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU result directly.',
    preferred: 'cpu',
    budget: 30,
    params: [
      // 10° to 74°: the knob's folds run from 12° to 90°, so the set changes
      // a few rings at a time across the whole sweep.
      { kind: 'range', key: 'angle', label: 'Crease angle', hint: 'Edges whose faces fold more than this are creases.', min: 5, max: 90, value: 42, step: 1, unit: '°', sweep: [0.06, 0.82] },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      positions = mesh.positions;
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setFaces(mesh.positions, mesh.indices);
      lines = new LiveLines(ctx.model);
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      angle = params.angle as number;
      if (lane === 'resident' && context) {
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'topology-resident', call: 'creaseEdges', name: meshName, angle,
        });
        if (!surface || !lines) return null;
        edges = reply.value;
        lines.visible = false;
        return reply.ms;
      }
      const reply = lane === 'emit'
        ? await crater().call<Uint32Array>({ op: 'topology', call: 'creaseEdges', name: meshName, angle })
        : await crater().site<Uint32Array>(meshName, 'creaseEdges', angle);
      edges = reply.value.length / 2;
      direct?.hide();
      if (lines) lines.visible = true;
      lines?.setEdges(positions, reply.value);
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${angle.toFixed(0)}° · ${edges.toLocaleString('en-US')} crease edges`,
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
