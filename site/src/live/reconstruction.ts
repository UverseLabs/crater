import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { SimplifiedView } from './resident-canvas';
import { fmt } from './filters';
import { LivePoints, LiveSurface, takeOver } from './kit';

interface Reconstruction {
  positions: Float32Array;
  indices: Uint32Array;
  samples: number;
  gridSamples: number;
  boundaryEdges: number;
}

function orientedSamples(sheet: boolean) {
  const positions: number[] = [];
  const normals: number[] = [];
  if (sheet) {
    for (let row = -3; row <= 3; row++) {
      for (let col = -3; col <= 3; col++) {
        positions.push(col * 0.18, 0, row * 0.18);
        normals.push(0, 1, 0);
      }
    }
  } else {
    // One sample per pole and twelve per latitude, with outward unit normals.
    for (let latitude = 0; latitude <= 6; latitude++) {
      const pole = latitude === 0 || latitude === 6;
      const y = Math.cos(Math.PI * latitude / 6);
      const radius = pole ? 0 : Math.sin(Math.PI * latitude / 6);
      for (let i = 0; i < (pole ? 1 : 12); i++) {
        const angle = 2 * Math.PI * i / 12;
        const x = radius * Math.cos(angle), z = radius * Math.sin(angle);
        positions.push(0.56 * x, 0.56 * y, 0.56 * z);
        normals.push(x, y, z);
      }
    }
  }
  return { positions: Float32Array.from(positions), normals: Float32Array.from(normals) };
}

export function reconstructionDriver(): LiveDriver {
  let surface: LiveSurface | undefined;
  let points: LivePoints | undefined;
  let restore = () => {};
  let key = '';
  type Stats = Omit<Reconstruction, 'positions' | 'indices'> & { triangles: number };
  let result: Stats | undefined;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canvas = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  return {
    lanes: canvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canvas ? undefined : 'This browser cannot draw the reconstruction directly on the GPU.',
    timingHint: 'Field fitting on the CPU. GPU modes extract the indexed surface on the device.',
    preferred: 'cpu',
    cadence: 'cycle',
    params: [
      { kind: 'choice', key: 'cloud', label: 'Samples', hint: 'Oriented samples supplied to the fitted field.', value: 'sphere', options: [{ value: 'sphere', label: 'Sphere' }, { value: 'sheet', label: 'Open sheet' }], period: 9 },
      { kind: 'choice', key: 'grid', label: 'Grid', hint: 'Number of field samples on each axis.', value: '12', options: [{ value: '8', label: '8³' }, { value: '12', label: '12³' }, { value: '16', label: '16³' }], period: 6 },
    ],
    async open(ctx) {
      context = ctx;
      surface = new LiveSurface(ctx.plate, ctx.model, undefined, true);
      points = new LivePoints(ctx.model, 3, true);
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      const next = `${lane}/${params.cloud}/${params.grid}`;
      if (next === key) return 'cached';
      const cloud = orientedSamples(params.cloud === 'sheet');
      const grid = Number(params.grid);
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        const { value, ms } = await direct.present<Stats>({ op: 'reconstruction-resident', ...cloud, grid });
        if (context !== ctx) return null;
        surface!.visible = false;
        result = value;
        points?.set(cloud.positions);
        key = next;
        return ms;
      }
      const reply = lane === 'cpu'
        ? await crater().siteFn<Reconstruction>('reconstructOrientedPoints', cloud.positions, cloud.normals, grid)
        : await crater().call<Reconstruction>({ op: 'reconstruction-emit', ...cloud, grid });
      if (context !== ctx) return null;
      direct?.hide();
      surface!.visible = true;
      const { positions, indices, samples, gridSamples, boundaryEdges } = reply.value;
      result = { triangles: indices.length / 3, samples, gridSamples, boundaryEdges };
      surface?.setIndexed(positions, indices);
      points?.set(cloud.positions);
      key = next;
      return reply.ms;
    },
    status: () => result ? `${fmt(result.samples)} points · ${fmt(result.gridSamples)} grid samples · ${fmt(result.triangles)} triangles · ${fmt(result.boundaryEdges)} boundary edges` : '',
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      points?.dispose();
      restore();
      result = undefined;
      key = '';
    },
  };
}
