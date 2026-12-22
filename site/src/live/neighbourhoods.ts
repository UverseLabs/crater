// Euclidean vertex neighbourhoods, live every frame: the radius sweeps, and
// every frame Crater returns, for every vertex of the part, the vertices
// within that straight-line distance. A few probe vertices walk over the
// part; each shows its row: the ball of the radius as three ink rings, and a
// tie to every neighbour in it. Membership is by distance alone, so a row
// reaches across a gap to a part of the surface that no short edge path
// connects. Options: the radius, and how many rows are drawn (all rows are
// computed).
import type { PointsMaterial } from 'three';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { LiveLines, LivePoints } from './kit';
import { showModel, useMesh } from './models';
import type { Lane } from './protocol';

interface Rows {
  /** Row v is neighbours[offsets[v]..offsets[v + 1]]. */
  offsets: Uint32Array;
  neighbours: Uint32Array;
}

/** Segments per ring of a probe's ball. */
const RING = 40;
/** Vertices a probe walks past per second. */
const PACE = 9;

export function neighbourhoodsDriver(meshName = 'spring'): LiveDriver {
  let ties: LiveLines | undefined;
  let balls: LiveLines | undefined;
  let members: LivePoints | undefined;
  let centres: LivePoints | undefined;
  let undo = () => {};
  let positions: Float32Array = new Float32Array(0);
  let vertices = 0;
  let entries = 0;
  let radius = 0;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';

  /** Three great circles of `r` about `c`, as segment endpoints appended to `out`. */
  function ball(out: number[], c: number, r: number) {
    const [x, y, z] = [positions[c * 3], positions[c * 3 + 1], positions[c * 3 + 2]];
    for (let plane = 0; plane < 3; plane++) {
      for (let i = 0; i < RING; i++) {
        for (const a of [(i / RING) * Math.PI * 2, ((i + 1) / RING) * Math.PI * 2]) {
          const u = Math.cos(a) * r;
          const w = Math.sin(a) * r;
          out.push(x + (plane === 0 ? 0 : u), y + (plane === 0 ? u : plane === 1 ? 0 : w), z + (plane === 2 ? 0 : w));
        }
      }
    }
  }

  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw the neighbour rows directly on the GPU.',
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'radius', label: 'Radius', hint: 'Every vertex within this straight-line distance is a neighbour.', min: 0.03, max: 0.25, value: 0.14, step: 0.005, digits: 3, sweep: [0.1, 1], period: 12 },
      { kind: 'stepper', key: 'probes', label: 'Rows drawn', hint: 'How many vertices show their row. Every vertex’s row is computed each frame.', min: 1, max: 4, value: 2, period: 7 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      this.triangleCount = mesh.indices.length / 3;
      positions = mesh.positions;
      vertices = positions.length / 3;
      undo = await showModel(ctx, meshName);
      // Drawn over the part (no depth test): a row holds vertices on the far side of the surface too.
      balls = new LiveLines(ctx.model, 0.6, 'helper', { overlay: true });
      ties = new LiveLines(ctx.model, 0.8, 'helper', { overlay: true });
      members = new LivePoints(ctx.model, 3);
      centres = new LivePoints(ctx.model, 6);
      for (const points of [members, centres]) (points.points.material as PointsMaterial).depthTest = false;
    },
    async step(t: number, lane: Lane, _pointer, params) {
      radius = params.radius as number;
      const probes = params.probes as number;
      const rings: number[] = [];
      const lines: number[] = [];
      const dots: number[] = [];
      const centre = new Float32Array(probes * 3);
      const selected = new Uint32Array(probes);
      for (let p = 0; p < probes; p++) {
        // Probes start evenly apart and walk along the vertex order.
        const v = (Math.floor((p * vertices) / probes) + Math.floor(t * PACE)) % vertices;
        centre.set(positions.subarray(v * 3, v * 3 + 3), p * 3);
        selected[p] = v;
        ball(rings, v, radius);
      }
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'neighbours-resident', name: meshName, radius, probes: selected, ratio: Math.min(2, devicePixelRatio),
        });
        if (!context) return null;
        entries = reply.value;
        if (ties) ties.visible = false;
        if (members) members.points.visible = false;
        balls?.setSegments(new Float32Array(rings));
        centres?.set(centre);
        return reply.ms;
      }
      const reply =
        lane === 'cpu'
          ? await crater().site<Rows>(meshName, 'euclideanNeighbours', radius)
          : await crater().gpu<Rows>(meshName, 'neighbours', radius);
      const { offsets, neighbours } = reply.value;
      entries = neighbours.length;
      if (!context) return null;
      direct?.hide();
      if (ties) ties.visible = true;
      if (members) members.points.visible = true;
      for (const v of selected) {
        for (let k = offsets[v]; k < offsets[v + 1]; k++) {
          const n = neighbours[k] * 3;
          lines.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2], positions[n], positions[n + 1], positions[n + 2]);
          dots.push(positions[n], positions[n + 1], positions[n + 2]);
        }
      }
      balls?.setSegments(new Float32Array(rings));
      ties?.setSegments(new Float32Array(lines));
      members?.set(new Float32Array(dots));
      centres?.set(centre);
      return reply.ms;
    },
    status: () => `${fmt(vertices)} rows · ${fmt(entries)} neighbours in all · ${(entries / (vertices || 1)).toFixed(1)} per vertex within ${radius.toFixed(3)}`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      undo();
      ties?.dispose();
      balls?.dispose();
      members?.dispose();
      centres?.dispose();
    },
  };
}
