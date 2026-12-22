import { crater } from './client';
import type { LiveDriver } from './controller';
import { LiveLines, LivePoints, LiveSurface, LiveWire, pose, takeOver, wireEdges } from './kit';

const mesh = 'proximity-cube';
const positions = new Float32Array([
  -0.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
  -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5,
]);
const indices = new Uint32Array([
  0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
  1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
]);

interface Result {
  gap: number;
  within: boolean;
  witnesses: Float64Array;
  triangles?: Uint32Array;
  signedDistance?: number;
  solid?: string;
}

export function proximityDriver(): LiveDriver {
  let outer: LiveWire | undefined;
  let inner: LiveSurface | undefined;
  let span: LiveLines | undefined;
  let tips: LivePoints | undefined;
  let restore = () => {};
  let result = '';
  return {
    lanes: ['cpu'],
    gpuHint: 'Crater computes the gap and closest points between these meshes on the CPU.',
    preferred: 'cpu',
    params: [
      { kind: 'choice', key: 'query', label: 'Query', hint: 'Measure the gap, compute its correctly rounded value, or classify the two solids.', value: 'minimum', period: 8, fullWidth: true,
        options: [{ value: 'minimum', label: 'Minimum distance' }, { value: 'exact', label: 'Exact minimum' }, { value: 'signed', label: 'Signed separation' }] },
      { kind: 'range', key: 'offset', label: 'Center offset', hint: 'Move the small cube through the wire cube.', min: 0, max: 1.25, step: 0.01, value: 1, period: 13 },
      { kind: 'range', key: 'tolerance', label: 'Contact tolerance', hint: 'The maximum surface gap classified as contact, in model units.', min: 0, max: 0.25, step: 0.01, value: 0, period: 17 },
    ],
    async open(ctx) {
      await crater().registerArrays(mesh, positions, indices);
      outer = new LiveWire(ctx.model, wireEdges(positions, indices), 0.65);
      inner = new LiveSurface(ctx.plate, ctx.model);
      inner.setFaces(positions, indices);
      inner.mesh.matrixAutoUpdate = false;
      span = new LiveLines(ctx.model, 1, 'result', { overlay: true });
      tips = new LivePoints(ctx.model, 5);
      restore = takeOver(ctx.plate);
    },
    async step(_t, _lane, _pointer, params) {
      const transform = pose(0, 0, params.offset as number, 0, 0, 0.5);
      const tolerance = params.tolerance as number;
      const reply = params.query === 'exact'
        ? await crater().site<Result>(mesh, 'exactMinimumToInstance', transform, tolerance)
        : await crater().site<Result>(mesh, 'proximityToInstance', transform, tolerance, params.query === 'signed');
      const r = reply.value;
      inner!.mesh.matrix.fromArray(transform);
      inner!.mesh.matrixWorldNeedsUpdate = true;
      const endpoints = new Float32Array(r.witnesses);
      span?.setSegments(endpoints);
      tips?.set(endpoints);
      const contact = tolerance > 0 ? 'within tolerance' : 'surface contact';
      const relation = r.solid === 'contact' ? contact : r.solid ?? (r.within ? contact : 'separated');
      const signed = r.signedDistance === undefined ? '' : ` · signed ${r.signedDistance.toFixed(3)}`;
      const faces = r.triangles ? ` · faces ${r.triangles[0]} / ${r.triangles[1]}` : '';
      const gap = r.triangles ? r.gap.toString() : r.gap.toFixed(3);
      result = `gap ${gap}${signed} · ${relation}${faces}`;
      return reply.ms;
    },
    triangleCount: 2 * (indices.length / 3),
    status: () => result,
    close() {
      outer?.dispose();
      inner?.dispose();
      span?.dispose();
      tips?.dispose();
      restore();
    },
  };
}
