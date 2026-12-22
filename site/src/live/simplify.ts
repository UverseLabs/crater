// A target is always solved from the original mesh. CPU playback can
// revisit earlier results. Both methods can draw a device-resident result.
import { Vector3 } from 'three';
import { SimplifiedView } from './resident-canvas';
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';
import { facts } from './picker';

/** Simplified meshes kept per target (each one a real simplify_mesh call). */
const KEEP = 24;

/** The unique edges of a triangle list, as vertex pairs. */
function edgePairs(indices: Uint32Array, vertices: number): Uint32Array {
  const seen = new Set<number>();
  const out: number[] = [];
  for (let f = 0; f < indices.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[f + k];
      const b = indices[f + ((k + 1) % 3)];
      const key = Math.min(a, b) * vertices + Math.max(a, b);
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(a, b);
    }
  }
  return new Uint32Array(out);
}

export function simplifyDriver(meshName = 'knot', method: 'greedy' | 'surface' = 'greedy'): LiveDriver {
  let surface: LiveSurface | undefined;
  let wires: LiveLines | undefined;
  let direct: SimplifiedView | undefined;
  let context: LiveContext | undefined;
  let restore = () => {};
  let sourceTriangles = 0;
  let triangles = 0;
  let shown = '';
  const done = new Map<number, { positions: Float32Array; indices: Uint32Array; pairs: Uint32Array; ms: number }>();
  const fitted = method === 'surface';
  const driver: LiveDriver = {
    lanes: ['cpu'],
    cadence: 'cycle',
    pauseOnGpu: true,
    timingHint: fitted ? 'Surface fitting includes CPU placement and GPU mesh assembly in GPU modes.' : 'Greedy simplification time on this device in the selected mode.',
    preferred: 'cpu',
    budget: 60,
    params: [
      { kind: 'range', key: 'ratio', label: 'Triangles kept', hint: 'Share of the original triangles to keep.', min: 10, max: 100, value: 50, step: 5, unit: '%', period: fitted ? 0 : 12 },
    ],
    async open(ctx: LiveContext) {
      const mesh = await useMesh(meshName, ctx.meshBase);
      context = ctx;
      sourceTriangles = mesh.indices.length / 3;
      const closed = facts(mesh.positions, mesh.indices).closed;
      const canvas = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
      driver.lanes = !closed ? ['cpu'] : !canvas ? ['cpu', 'emit'] : ['cpu', 'emit', 'resident'];
      driver.gpuHint = !closed ? 'Choose a closed mesh such as the Torus knot for GPU simplification.'
        : !canvas ? 'This browser cannot draw the GPU mesh directly.' : undefined;
      shown = '';
      surface = new LiveSurface(ctx.plate, ctx.model);
      wires = new LiveLines(ctx.model, 0.5, 'mesh');
      const release = takeOver(ctx.plate);
      const group = ctx.model;
      const initial = group.rotation.x;
      if (meshName === 'knot') group.rotation.x += 0.7;
      group.updateMatrix();
      const vertex = new Vector3();
      let floor = Infinity, radius = 0;
      for (let i = 0; i < mesh.positions.length; i += 3) {
        vertex.fromArray(mesh.positions, i).applyMatrix4(group.matrix);
        floor = Math.min(floor, vertex.y);
        radius = Math.max(radius, vertex.length());
      }
      const unfit = ctx.plate.frameSource(radius, floor - 0.005 * radius);
      restore = () => {
        group.rotation.x = initial;
        unfit();
        release();
      };
    },
    async step(_t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      const percent = params.ratio as number;
      const key = lane + percent;
      if (key === shown) return null;
      // Match TriangleRatio's f32 conversion and the two faces removed by
      // each closed-mesh collapse. An odd target rounds to the next even one.
      const target = 2 * Math.ceil(sourceTriangles * Math.fround(percent / 100) / 2);
      try {
        if (lane === 'resident') {
          direct ??= new SimplifiedView(ctx);
          const reply = fitted
            ? await direct.present({ op: 'simplify-resident', name: meshName, ratio: percent / 100 })
            : await direct.solve(meshName, target);
          if (ctx !== context) return null;
          triangles = reply.value;
          shown = key;
          if (surface) surface.visible = false;
          if (wires) wires.visible = false;
          return reply.ms;
        }
        let mesh = lane === 'cpu' ? done.get(percent) : undefined;
        const cached = !!mesh;
        if (!mesh) {
          type Geometry = { positions: Float32Array; indices: Uint32Array };
          const reply = lane === 'cpu'
            ? await crater().site<Geometry>(meshName, fitted ? 'simplifySurface' : 'simplify', percent / 100)
            : fitted
              ? await crater().gpu<Geometry>(meshName, 'simplifySurface', percent / 100)
              : await crater().call<Geometry>({ op: 'simplify-emit', name: meshName, target });
          if (ctx !== context) return null;
          const m = reply.value;
          mesh = { ...m, ms: reply.ms, pairs: edgePairs(m.indices, m.positions.length / 3) };
          if (lane === 'cpu') {
            if (done.size >= KEEP) done.delete(done.keys().next().value!);
            done.set(percent, mesh);
          }
        }
        shown = key;
        direct?.hide();
        triangles = mesh.indices.length / 3;
        surface!.visible = true;
        surface!.setIndexed(mesh.positions, mesh.indices);
        wires!.visible = true;
        wires!.setEdges(mesh.positions, mesh.pairs);
        wires!.opacity = Math.min(0.55, Math.max(0.1, 0.5 * Math.sqrt(1650 / Math.max(1, triangles))));
        return cached ? { cachedMs: mesh.ms } : mesh.ms;
      } catch (err) {
        if (lane !== 'cpu') {
          if (!fitted) driver.gpuHint = 'The GPU solver could not simplify this mesh. Try the Torus knot or use CPU.';
          shown = '';
        }
        throw err;
      }
    },
    status: () => `${triangles.toLocaleString('en-US')} of ${sourceTriangles.toLocaleString('en-US')} triangles`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      wires?.dispose();
      restore();
    },
  };
  return driver;
}
