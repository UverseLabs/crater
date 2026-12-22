// Level sets, live every frame: Crater samples a gyroid shell inside a ball
// on a grid and extracts its isosurface on every frame. Options: the shell's
// thickness and the gyroid's phase, the field's two parameters. Slow devices
// drop to a coarser grid.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveSurface, takeOver } from './kit';

/** Grids, finest first; the driver steps down when frames run long. */
const GRIDS = [32, 26, 20];

export function levelsetDriver(): LiveDriver {
  let surface: LiveSurface | undefined;
  let restore = () => {};
  let level = 0;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU mesh directly.',
    pauseOnGpu: true,
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'thickness', label: 'Thickness', hint: 'How thick the walls of the gyroid shell are.', min: 0.24, max: 0.56, value: 0.36, step: 0.01 },
      { kind: 'range', key: 'phase', label: 'Phase', hint: 'Shifts the gyroid through the ball.', min: 0, max: 360, value: 0, step: 1, unit: '°', period: 18 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      surface = new LiveSurface(ctx.plate, ctx.model, {}, true);
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      type Surface = { positions: Float32Array; indices: Uint32Array };
      const grid = GRIDS[level];
      const thickness = params.thickness as number;
      const phase = ((params.phase as number) * Math.PI) / 180;
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({ op: 'levelset-resident', grid, thickness, phase });
        if (!context) return null;
        if (surface) surface.visible = false;
        this.triangleCount = reply.value;
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().siteFn<Surface>('gyroidLevelSet', grid, thickness, phase)
        : await crater().call<Surface>({ op: 'levelset-emit', grid, thickness, phase });
      if (!context) return null;
      direct?.hide();
      if (surface) surface.visible = true;
      this.triangleCount = reply.value.indices.length / 3;
      surface?.setIndexed(reply.value.positions, reply.value.indices);
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= GRIDS.length) return false;
      level++;
      return true;
    },
    status: () => `${GRIDS[level]}³ grid`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      restore();
    },
  };
}
