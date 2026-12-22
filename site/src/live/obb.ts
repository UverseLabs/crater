// Oriented bounds, live every frame: the part tumbles, and every frame Crater
// fits a new box to its vertices, drawn as an
// ink cage. The axis-aligned box swells and shrinks as the part turns under
// the world axes; the principal-axes box and the hull facet-frame box turn
// with the part. The PCA option fits only the returned box geometry. Options:
// the method, and how far the part is tipped out of the world axes.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { LiveLines, LiveSurface, pose, takeOver, transformPoints } from './kit';
import { useMesh } from './models';
import { SimplifiedView } from './resident-canvas';

interface Box {
  center: Float64Array;
  /** Three unit axes, row by row. */
  axes: Float64Array;
  halfExtents: Float64Array;
  volume: number;
}

const METHODS = [
  { value: 'axis', label: 'Axis-aligned' },
  { value: 'principal', label: 'Principal axes (PCA)' },
  { value: 'facets', label: 'Hull facet frames' },
];

/** The twelve edges of a box, as segment endpoints. */
function cage(box: Box): Float32Array {
  const corner = (sx: number, sy: number, sz: number) =>
    [0, 1, 2].map((k) => box.center[k] + sx * box.halfExtents[0] * box.axes[k] + sy * box.halfExtents[1] * box.axes[3 + k] + sz * box.halfExtents[2] * box.axes[6 + k]);
  const out: number[] = [];
  for (const a of [-1, 1]) {
    for (const b of [-1, 1]) {
      out.push(...corner(-1, a, b), ...corner(1, a, b));
      out.push(...corner(a, -1, b), ...corner(a, 1, b));
      out.push(...corner(a, b, -1), ...corner(a, b, 1));
    }
  }
  return new Float32Array(out);
}

export function obbDriver(meshName = 'bracket'): LiveDriver {
  const canvas = typeof HTMLCanvasElement !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let surface: LiveSurface | undefined;
  let edges: LiveLines | undefined;
  let restore = () => {};
  let rest: Float32Array = new Float32Array(0);
  let points = 0;
  let volume: number | undefined = 0;
  let method = 'facets';

  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the result directly on the GPU.',
    gpuBlocked: ({ method }) => method === 'principal'
      ? 'This PCA fit uses the CPU. Choose axis-aligned or hull facet frames for GPU acceleration.'
      : undefined,
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'choice', key: 'method', label: 'Method', hint: 'BoundsMethod: the world axes, the covariance frame, or the smallest box over every hull facet-edge frame.', options: METHODS, value: 'facets', period: 5 },
      { kind: 'range', key: 'tip', label: 'Tip', hint: 'How far the part is tipped out of the world axes while it turns.', min: 0, max: 60, value: 30, step: 1, unit: '°', period: 16 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      points = rest.length / 3;
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setFaces(rest, mesh.indices);
      // The tumble is a rigid pose: the part is drawn through the same matrix Crater's input goes through.
      surface.mesh.matrixAutoUpdate = false;
      edges = new LiveLines(ctx.model, 1, 'result');
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      method = params.method as string;
      const ctx = context;
      if (!ctx) return null;
      if (lane !== 'cpu' && method === 'principal') throw new Error('Unsupported bounds mode');
      const tip = ((params.tip as number) * Math.PI) / 180;
      const turn = pose(t * 0.45, tip * Math.sin(t * 0.3), 0, 0, 0);
      const moved = transformPoints(turn, rest);
      const choice = METHODS.findIndex((m) => m.value === method);
      let ms: number;
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({
          op: 'alignment-resident', name: meshName, call: 'orientedBounds', positions: moved, method: choice,
        });
        if (ctx !== context) return null;
        if (edges) edges.visible = false;
        volume = undefined;
        ms = reply.ms;
      } else {
        const reply = lane === 'cpu'
          ? await crater().site<Box>(meshName, 'orientedBounds', moved, choice)
          : await crater().gpu<Box>(meshName, 'orientedBounds', moved, choice);
        if (ctx !== context) return null;
        direct?.hide();
        if (edges) edges.visible = true;
        edges?.setSegments(cage(reply.value));
        volume = reply.value.volume;
        ms = reply.ms;
      }
      if (surface) {
        surface.mesh.matrix.fromArray(turn);
        surface.mesh.matrixWorldNeedsUpdate = true;
      }
      return ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${METHODS.find((m) => m.value === method)?.label.toLowerCase()}${volume === undefined ? '' : ` · box volume ${volume.toFixed(4)}`} · ${fmt(points)} points`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      edges?.dispose();
      restore();
    },
  };
}
