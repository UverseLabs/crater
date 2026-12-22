// Plane splitting, live every frame: a plane sweeps and tilts through the
// part and Crater splits it into the mesh on each side. The two halves are
// drawn apart along the plane normal, so both are seen whole, with the cut
// contour in ink on each. Options: the plane (its height along the normal
// and its tilt), how far the halves are drawn apart, and caps, which close
// both halves along the cut. Capping is strict; where Crater refuses it (a
// cut whose contours nest, for one) the halves are shown open and the
// readout says why.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';
import type { Lane, Vec3 } from './protocol';

interface Side {
  positions: Float32Array;
  indices: Uint32Array;
}

interface Split {
  negative: Side | null;
  positive: Side | null;
  /** Segment endpoints, six floats per segment. */
  contour: Float32Array;
  capped: boolean;
}

export function splitDriver(meshName = 'pawn'): LiveDriver {
  let context: LiveContext | undefined;
  let below: LiveSurface | undefined;
  let above: LiveSurface | undefined;
  let rimBelow: LiveLines | undefined;
  let rimAbove: LiveLines | undefined;
  let restore = () => {};
  let triangles = [0, 0];
  let segments = 0;
  let capped = false;
  /** Why the last capped split was refused, or ''. */
  let refused = '';

  async function split(lane: Exclude<Lane, 'resident'>, point: number[], normal: number[], cap: boolean): Promise<{ value: Split; ms: number }> {
    const args = [...point, ...normal, cap];
    return lane === 'cpu' ? crater().site<Split>(meshName, 'splitByPlane', ...args) : crater().gpu<Split>(meshName, 'split', ...args);
  }

  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU result directly.',
    pauseOnGpu: true,
    preferred: 'cpu',
    budget: 30,
    gpuBlocked: (params) => params.cap ? 'Turn off Caps to use the GPU.' : undefined,
    params: [
      { kind: 'range', key: 'height', label: 'Height', hint: 'Where the plane cuts, along its normal (the plane point).', min: -0.9, max: 0.9, value: 0, step: 0.01, sweep: [0.06, 0.94], period: 11 },
      { kind: 'range', key: 'tilt', label: 'Tilt', hint: 'The plane normal’s turn away from straight up.', min: -40, max: 40, value: 12, step: 1, unit: '°', period: 23 },
      { kind: 'range', key: 'gap', label: 'Drawn apart', hint: 'How far the two halves are drawn apart, to show both. The split itself has no gap.', min: 0, max: 0.5, value: 0.22, step: 0.01, period: 14 },
      { kind: 'toggle', key: 'cap', label: 'Caps', hint: 'PlaneSplitOptions::cap: close both halves along the cut.', value: false },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      await useMesh(meshName, ctx.meshBase);
      below = new LiveSurface(ctx.plate, ctx.model, {}, true);
      above = new LiveSurface(ctx.plate, ctx.model, {}, true);
      rimBelow = new LiveLines(ctx.model, 1, 'result');
      rimAbove = new LiveLines(ctx.model, 1, 'result');
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane: Lane, _pointer, params) {
      const tilt = ((params.tilt as number) * Math.PI) / 180;
      const normal: Vec3 = [Math.sin(tilt), Math.cos(tilt), 0];
      const height = params.height as number;
      const point: Vec3 = [normal[0] * height, normal[1] * height, normal[2] * height];
      const cap = params.cap as boolean;
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present<[number, number, number]>({
          op: 'cut-resident', name: meshName, kind: 'split', point, normal, cap, gap: params.gap as number,
        });
        if (!context) return null;
        for (const part of [below, above, rimBelow, rimAbove]) if (part) part.visible = false;
        const [negative, positive, count] = reply.value;
        triangles = [negative, positive];
        segments = count;
        capped = false;
        refused = '';
        return reply.ms;
      }
      let reply: { value: Split; ms: number };
      let ms = 0;
      refused = '';
      try {
        reply = await split(lane, point, normal, cap);
      } catch (error) {
        // Crater refuses to cap a cut it cannot prove valid; the halves are still the split.
        const message = (error as Error).message;
        if (lane !== 'cpu' || !cap || !/cap/i.test(message)) throw error;
        refused = message;
        reply = await split(lane, point, normal, false);
      }
      if (!context) return null;
      direct?.hide();
      ms += reply.ms;
      const result = reply.value;
      const half = (params.gap as number) / 2;
      const draw = (surface: LiveSurface | undefined, rim: LiveLines | undefined, side: Side | null, sign: number) => {
        if (!surface || !rim) return;
        surface.visible = !!side;
        rim.visible = !!side;
        if (!side) return;
        surface.setFaces(side.positions, side.indices);
        rim.setSegments(result.contour);
        for (const object of [surface.mesh, rim.ink.group]) object.position.set(normal[0] * half * sign, normal[1] * half * sign, normal[2] * half * sign);
      };
      draw(below, rimBelow, result.negative, -1);
      draw(above, rimAbove, result.positive, 1);
      triangles = [(result.negative?.indices.length ?? 0) / 3, (result.positive?.indices.length ?? 0) / 3];
      segments = result.contour.length / 6;
      capped = result.capped;
      return ms;
    },
    status: () =>
      `${fmt(triangles[0])} + ${fmt(triangles[1])} triangles · ${fmt(segments)} contour segments · ${
        refused ? `caps refused: ${refused}` : capped ? 'capped' : 'open'
      }`,
    close() {
      direct?.close();
      direct = undefined;
      context = undefined;
      below?.dispose();
      above?.dispose();
      rimBelow?.dispose();
      rimAbove?.dispose();
      restore();
    },
  };
}
