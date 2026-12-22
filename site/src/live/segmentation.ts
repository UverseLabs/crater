// Segmentation, live every frame: the dihedral limit (an option) sweeps and
// Crater re-segments the part; each region takes its own plaster tone, the
// region borders are drawn in ink, and the regions part in an exploded view
// (each moves out from the part's centre along its own centroid). Every
// region carries its own outline as it parts (the borders it shares, and
// the open edges of the part it holds), so the outlines read at every moment
// of the sweep, assembled or exploded, at any limit.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

export function segmentationDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let borders: LiveLines | undefined;
  let positions: Float32Array = new Float32Array(0);
  // Interior edges as [v0, v1, f0, f1], and open (boundary) edges as
  // [v0, v1, f], found once.
  let edges: Uint32Array = new Uint32Array(0);
  let rims: Uint32Array = new Uint32Array(0);
  let restore = () => {};
  let angle = 30;
  let regions = 0;
  let centre = [0, 0, 0];
  let radius = 1;
  let faceCentroids: Float32Array = new Float32Array(0);
  return {
    lanes: ['cpu', 'emit', 'resident'],
    preferred: 'cpu',
    budget: 30,
    params: [
      { kind: 'range', key: 'angle', label: 'Dihedral limit', hint: 'A region grows across edges that fold less than this.', min: 4, max: 70, value: 33, step: 1, unit: '°', sweep: [0.15, 0.52] },
      { kind: 'range', key: 'explode', label: 'Explode', hint: 'Pulls the regions apart to show each one (view only).', min: 0, max: 1, value: 0.5, step: 0.01, unit: '×', period: 7 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      const indices = mesh.indices;
      positions = mesh.positions;
      const open = new Map<string, number>();
      const found: number[] = [];
      const ends: number[] = [];
      for (let f = 0; f < indices.length / 3; f++) {
        for (let k = 0; k < 3; k++) {
          const a = indices[f * 3 + k];
          const b = indices[f * 3 + ((k + 1) % 3)];
          const key = a < b ? `${a},${b}` : `${b},${a}`;
          const other = open.get(key);
          if (other === undefined) {
            open.set(key, ends.length);
            ends.push(a, b, f);
          }
          else {
            found.push(a, b, ends[other + 2], f);
            ends[other + 2] = -1;
            open.delete(key);
          }
        }
      }
      edges = new Uint32Array(found);
      const boundary: number[] = [];
      for (let i = 0; i < ends.length; i += 3) if (ends[i + 2] >= 0) boundary.push(ends[i], ends[i + 1], ends[i + 2]);
      rims = new Uint32Array(boundary);
      const faces = indices.length / 3;
      faceCentroids = new Float32Array(faces * 3);
      for (let f = 0; f < faces; f++) {
        for (let k = 0; k < 3; k++) {
          const v = indices[f * 3 + k] * 3;
          for (let c = 0; c < 3; c++) faceCentroids[f * 3 + c] += positions[v + c] / 3;
        }
      }
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < positions.length; i++) {
        lo[i % 3] = Math.min(lo[i % 3], positions[i]);
        hi[i % 3] = Math.max(hi[i % 3], positions[i]);
      }
      centre = lo.map((v, k) => (v + hi[k]) / 2);
      radius = Math.max(...hi.map((v, k) => v - centre[k])) || 1;
      surface = new LiveSurface(ctx.plate, ctx.model, { region: true, centroid: true });
      borders = new LiveLines(ctx.model);
      surface.setFaces(positions, indices, { region: new Float32Array(indices.length / 3).fill(1) });
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      angle = params.angle as number;
      const explode = params.explode as number;
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present<number>({ op: 'segment-resident', name: meshName, angle, explode, centre, radius });
        if (ctx !== context) return null;
        regions = reply.value;
        if (surface) surface.visible = false;
        if (borders) borders.visible = false;
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Uint32Array>(meshName, 'segment', angle)
        : await crater().gpu<Uint32Array>(meshName, 'segment', angle);
      if (ctx !== context) return null;
      direct?.hide();
      if (surface) surface.visible = true;
      if (borders) borders.visible = true;
      const tone = new Float32Array(reply.value.length);
      let max = 0;
      for (let f = 0; f < tone.length; f++) {
        const r = reply.value[f];
        if (r === 0xffffffff) tone[f] = 1;
        else {
          tone[f] = 0.15 + 0.85 * ((r * 0.6180339) % 1);
          if (r + 1 > max) max = r + 1;
        }
      }
      regions = max;
      surface?.updateFaces('region', tone);
      // Exploded view: each region moves along (its centroid - the part's centre).
      const sums = new Float64Array((max + 1) * 4);
      for (let f = 0; f < tone.length; f++) {
        const r = reply.value[f] === 0xffffffff ? max : reply.value[f];
        for (let c = 0; c < 3; c++) sums[r * 4 + c] += faceCentroids[f * 3 + c];
        sums[r * 4 + 3]++;
      }
      // Each region's shift per unit of explode: its centroid less the part's.
      const shift = new Float32Array((max + 1) * 3);
      for (let k = 0; k <= max; k++) {
        const n = sums[k * 4 + 3] || 1;
        for (let c = 0; c < 3; c++) shift[k * 3 + c] = sums[k * 4 + c] / n - centre[c];
      }
      const offsets = new Float32Array(tone.length * 3);
      for (let f = 0; f < tone.length; f++) {
        const r = reply.value[f] === 0xffffffff ? max : reply.value[f];
        for (let c = 0; c < 3; c++) offsets[f * 3 + c] = shift[r * 3 + c];
      }
      const spread = explode * 0.32;
      if (surface) {
        surface.setFaceVectors('aCentroid', offsets);
        surface.uniforms.uExplode.value = spread;
      }
      // Borders: a border edge outlines both regions it parts, so it moves
      // out with each of them (one copy while the part is assembled).
      const r = reply.value;
      const twice = spread > 0;
      const out: number[] = [];
      let unique = 0;
      const emit = (a: number, b: number, side: number) => {
        const o = (side === 0xffffffff ? max : side) * 3;
        const dx = shift[o] * spread;
        const dy = shift[o + 1] * spread;
        const dz = shift[o + 2] * spread;
        out.push(positions[a] + dx, positions[a + 1] + dy, positions[a + 2] + dz, positions[b] + dx, positions[b + 1] + dy, positions[b + 2] + dz);
      };
      for (let e = 0; e < edges.length; e += 4) {
        const ra = r[edges[e + 2]];
        const rb = r[edges[e + 3]];
        if (ra === rb) continue;
        unique++;
        emit(edges[e] * 3, edges[e + 1] * 3, ra);
        if (twice) emit(edges[e] * 3, edges[e + 1] * 3, rb);
      }
      // The part's open edges outline the one region that holds them.
      for (let e = 0; e < rims.length; e += 3) {
        unique++;
        emit(rims[e] * 3, rims[e + 1] * 3, r[rims[e + 2]]);
      }
      // Weighted by the distinct borders, so the line holds its width as the
      // copies part.
      borders?.setSegments(new Float32Array(out), unique);
      return reply.ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${angle.toFixed(0)}° · ${regions} regions`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      borders?.dispose();
      restore();
    },
  };
}
