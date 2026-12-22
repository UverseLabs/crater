import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { SimplifiedView } from './resident-canvas';
import { LiveSurface, LiveWire, takeOver, wireEdges } from './kit';

// Each ring runs counterclockwise around +x. Face zero belongs to the
// divider, shared by both chambers, with that same +x normal.
function chamberFaces(): Uint32Array {
  const faces: number[] = [];
  const quad = (a: number, b: number, c: number, d: number) => faces.push(a, b, c, a, c, d);
  quad(4, 5, 6, 7);
  quad(3, 2, 1, 0);
  quad(8, 9, 10, 11);
  for (const base of [0, 4]) {
    for (let i = 0; i < 4; i++) {
      const a = base + i, b = base + (i + 1) % 4;
      quad(a, b, b + 4, a + 4);
    }
  }
  return new Uint32Array(faces);
}

const indices = chamberFaces();
const corners = [[-0.55, -0.65], [0.55, -0.65], [0.55, 0.65], [-0.55, 0.65]];

interface Shell { positions: Float32Array; indices: Uint32Array; domain: number; count: number }

export function domainsDriver(): LiveDriver {
  let surface: LiveSurface | undefined;
  let input: LiveWire | undefined;
  let restore = () => {};
  let result = '';
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canvas = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the chamber directly on the GPU.',
    timingHint: 'Domain analysis on the CPU. In GPU modes the device extracts and compacts the shell.',
    preferred: 'cpu',
    params: [
      { kind: 'choice', key: 'side', label: 'Shell', hint: 'Select a side of the divider or the exterior of both chambers.', value: 'forward', period: 6,
        options: [{ value: 'forward', label: 'Left' }, { value: 'reversed', label: 'Right' }, { value: 'outer', label: 'Exterior' }] },
      { kind: 'range', key: 'divider', label: 'Divider', hint: 'Position of the shared wall along the box.', min: 20, max: 80, step: 1, value: 50, unit: '%', period: 10 },
    ],
    async open(ctx) {
      context = ctx;
      surface = new LiveSurface(ctx.plate, ctx.model, {}, true);
      input = new LiveWire(ctx.model, new Float32Array());
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      const divider = (params.divider as number) / 50 - 1;
      const positions = new Float32Array([-1, divider, 1].flatMap(x => corners.flatMap(([y, z]) => [x, y, z])));
      const side = params.side as string;
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const { value, ms } = await direct.present<{ triangles: number; domain: number; count: number }>({
          op: 'domain-resident', positions, indices, side,
        });
        if (context !== ctx) return null;
        surface!.visible = false;
        input?.set(wireEdges(positions, indices), 0.3);
        this.triangleCount = value.triangles;
        result = `domain ${value.domain} · ${value.count} domains`;
        return ms;
      }
      const reply = lane === 'cpu'
        ? await crater().siteFn<Shell>('siteDomainShell', positions, indices, 0, side)
        : await crater().call<Shell>({ op: 'domain-emit', positions, indices, side });
      if (context !== ctx) return null;
      direct?.hide();
      surface!.visible = true;
      const shell = reply.value;
      surface?.setFaces(shell.positions, shell.indices);
      input?.set(wireEdges(positions, indices), 0.3);
      this.triangleCount = shell.indices.length / 3;
      result = `domain ${shell.domain} · ${shell.count} domains`;
      return reply.ms;
    },
    status: () => result,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      input?.dispose();
      restore();
    },
  };
}
