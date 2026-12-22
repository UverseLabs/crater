// Keep the part intact until the visitor makes a cut. Sweeping cuts through
// the mesh changes connectivity, renumbering and moving unrelated pieces.
// Playback only varies the separation of the current components.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveSurface, takeOver } from './kit';
import { useMesh } from './models';

export function componentsDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let mesh: { positions: Float32Array; indices: Uint32Array } | undefined;
  // Face centroids, three floats per face (indexed by the face's first index).
  let centroids = new Float32Array(0);
  let centre = [0, 0, 0];
  let restore = () => {};
  let count = 0;
  let shown = '';
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let directTriangles: number | undefined;
  let radius = 1;
  let separation = 0;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw GPU components directly.',
    preferred: 'cpu',
    cadence: 'cycle',
    timingHint: 'Time to label the current mesh.',
    params: [
      { kind: 'stepper', key: 'cuts', label: 'Cuts', hint: 'Set to 0 to keep the whole mesh.', min: 0, max: 3, value: 0, period: 0 },
      { kind: 'range', key: 'gap', label: 'Cut width', hint: 'Width of each strip of removed faces.', min: 0.04, max: 0.3, value: 0.14, step: 0.01, period: 0, enabled: ({ cuts }) => cuts !== 0 },
      { kind: 'range', key: 'explode', label: 'Explode', hint: 'Separate the components for viewing.', min: 0, max: 1, value: 0, step: 0.01, unit: '×', period: 14 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      directTriangles = undefined;
      shown = '';
      mesh = await useMesh(meshName, ctx.meshBase);
      const { positions, indices } = mesh;
      centroids = new Float32Array(indices.length);
      for (let i = 0; i < indices.length; i++) {
        const v = indices[i] * 3;
        const f = Math.floor(i / 3) * 3;
        for (let c = 0; c < 3; c++) centroids[f + c] += positions[v + c] / 3;
      }
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < positions.length; i++) {
        lo[i % 3] = Math.min(lo[i % 3], positions[i]);
        hi[i % 3] = Math.max(hi[i % 3], positions[i]);
      }
      centre = lo.map((v, k) => (v + hi[k]) / 2);
      radius = Math.max(...hi.map((v, k) => (v - lo[k]) / 2)) || 1;
      surface = new LiveSurface(ctx.plate, ctx.model, { region: true, centroid: true });
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      const { positions, indices } = mesh!;
      const cuts = params.cuts as number;
      const gap = params.gap as number;
      // Explode is a display transform. It never changes the input to Crater.
      const amount = (params.explode as number) * 0.14;
      if (surface) surface.uniforms.uExplode.value = amount;
      const key = `${lane}:${cuts}:${gap}`;
      if (shown === key) {
        if (direct && lane === 'resident' && amount !== separation) {
          await direct.present({ op: 'components-explode', amount });
          separation = amount;
        }
        return 'cached';
      }
      shown = '';

      // Fixed slabs in model space, so turning the model preserves the cut.
      const kept: number[] = [];
      let subset = indices;
      if (cuts) {
        const half = gap / 2;
        const faces: number[] = [];
        for (let f = 0; f < indices.length; f += 3) {
          if (Math.abs(centroids[f]) < half) continue;
          if (cuts >= 2 && Math.abs(centroids[f + 1]) < half) continue;
          if (cuts >= 3 && Math.abs(0.8 * centroids[f + 1] + 0.6 * centroids[f + 2] - 0.3) < half) continue;
          faces.push(indices[f], indices[f + 1], indices[f + 2]);
          kept.push(f);
        }
        subset = new Uint32Array(faces);
      }
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        // Source-space display attributes are independent of the labels.
        // The device reduces them by component and keeps each label map.
        const attributes = new Float32Array(subset.length / 3 * 4);
        for (let f = 0; f < subset.length / 3; f++) {
          const k = cuts ? kept[f] : f * 3;
          for (let c = 0; c < 3; c++) attributes[4 * f + c] = (centroids[k + c] - centre[c]) / radius;
          attributes[4 * f + 3] = 0.2 + 0.8 * (((k / 3) * 0.6180339 + 0.3) % 1);
        }
        const reply = await direct.present({
          op: 'components-resident', name: meshName, indices: subset, attributes, radius, amount,
        });
        if (!surface) return null;
        // present() already made the device canvas visible, even on a stale frame.
        surface.visible = false;
        if (cuts !== params.cuts || gap !== params.gap) return null;
        count = reply.value;
        directTriangles = subset.length / 3;
        separation = amount;
        shown = key;
        return reply.ms;
      }
      const reply = lane === 'cpu'
        ? await crater().site<Uint32Array>(meshName, 'components', subset)
        : await crater().gpu<Uint32Array>(meshName, 'components', subset);
      // A newer cut can arrive during a GPU readback. Keep the last
      // complete mesh visible until the new request has been processed.
      if (!surface || cuts !== params.cuts || gap !== params.gap) return null;
      const labels = reply.value;
      count = 0;
      for (const label of labels) count = Math.max(count, label + 1);
      // Use a source face for each shade. Cutting a different part can
      // renumber the labels even when this part has not changed.
      const shades = new Float32Array(count);
      const tone = new Float32Array(labels.length);
      for (let f = 0; f < labels.length; f++) {
        const label = labels[f];
        const source = cuts ? kept[f] / 3 : f;
        shades[label] ||= 0.2 + 0.8 * ((source * 0.6180339 + 0.3) % 1);
        tone[f] = shades[label];
      }
      // Exploded view: each component moves along (its centroid - the part's centre).
      const sums = new Float64Array(count * 4);
      for (let f = 0; f < labels.length; f++) {
        const l = labels[f] * 4;
        const k = cuts ? kept[f] : 3 * f;
        for (let c = 0; c < 3; c++) sums[l + c] += centroids[k + c];
        sums[l + 3]++;
      }
      const offsets = new Float32Array(labels.length * 3);
      for (let f = 0; f < labels.length; f++) {
        const l = labels[f] * 4;
        const n = sums[l + 3] || 1;
        for (let c = 0; c < 3; c++) offsets[f * 3 + c] = sums[l + c] / n - centre[c];
      }
      surface.setFaces(positions, subset, { region: tone });
      surface.setFaceVectors('aCentroid', offsets);
      surface.visible = true;
      direct?.hide();
      directTriangles = undefined;
      shown = key;
      return reply.ms;
    },
    get triangleCount() { return directTriangles ?? surface?.triangleCount; },
    status: () => `${count} ${count === 1 ? 'component' : 'components'}`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      surface = undefined;
      restore();
    },
  };
}
