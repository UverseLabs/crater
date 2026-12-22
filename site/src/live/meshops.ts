// Mesh operations, live every frame: Crater concatenates transformed copies
// of a hex nut into one mesh, a turning ring whose copies spin and tumble.
// Options: the number of copies (one transform each) and the ring's spread.
// Slow devices cap the copies lower.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { LiveSurface, pose, takeOver } from './kit';
import { useMesh } from './models';
import { SimplifiedView } from './resident-canvas';

const MAX_COPIES = 12;

export function meshOpsDriver(meshName = 'nut'): LiveDriver {
  let surface: LiveSurface | undefined;
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  const offscreen = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let restore = () => {};
  let copies = 1;
  let triangles = 0;
  let maxCopies = MAX_COPIES;

  return {
    lanes: offscreen ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: offscreen ? undefined : 'This browser cannot draw the joined mesh directly on the GPU.',
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'stepper', key: 'copies', label: 'Copies', hint: 'Transformed copies of the nut joined into one mesh.', min: 1, max: MAX_COPIES, value: 6, period: 0.8 },
      { kind: 'range', key: 'spread', label: 'Spread', hint: 'The ring the copies sit on.', min: 0.3, max: 1, value: 0.72, step: 0.01, period: 11 },
    ],
    async open(ctx: LiveContext) {
      await useMesh(meshName, ctx.meshBase);
      context = ctx;
      surface = new LiveSurface(ctx.plate, ctx.model);
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      copies = Math.max(1, Math.min(maxCopies, params.copies as number));
      const spread = params.spread as number;
      const transforms = new Float32Array(copies * 16);
      for (let i = 0; i < copies; i++) {
        const a = (i / copies) * Math.PI * 2 + t * 0.35;
        const r = copies === 1 ? 0 : spread;
        const s = copies === 1 ? 0.8 : Math.max(0.28, 0.56 - copies * 0.022);
        transforms.set(pose(a + t * 0.9, 0.9 + 0.4 * Math.sin(t + i), Math.cos(a) * r, 0.12 * Math.sin(t * 1.3 + i * 0.9), Math.sin(a) * r, s), i * 16);
      }
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({ op: 'instances-resident', name: meshName, transforms });
        if (ctx !== context) return null;
        triangles = reply.value;
        surface!.visible = false;
        return reply.ms;
      }
      type Joined = { positions: Float32Array; indices: Uint32Array };
      const reply = lane === 'emit'
        ? await crater().call<Joined>({ op: 'topology', call: 'instances', name: meshName, transforms })
        : await crater().site<Joined>(meshName, 'instances', transforms);
      if (ctx !== context) return null;
      direct?.hide();
      surface!.visible = true;
      const mesh = reply.value;
      triangles = mesh.indices.length / 3;
      surface?.setFaces(mesh.positions, mesh.indices);
      return reply.ms;
    },
    degrade() {
      if (maxCopies <= 4) return false;
      maxCopies = Math.round(maxCopies / 2);
      return true;
    },
    status: () => `${copies} ${copies === 1 ? 'copy' : 'copies'} · ${triangles.toLocaleString('en-US')} triangles`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      restore();
    },
  };
}
