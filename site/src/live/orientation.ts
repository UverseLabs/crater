// Orientation, a looping before → after: each loop flips new patches of the
// part's faces (hatched, shaded inside out), Crater orients the mesh, and the
// faces it flipped settle back. The options are the damage: how many
// patches are flipped and how far each reaches; new values apply from the
// next loop.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { Cycle, LiveSurface, rng, takeOver } from './kit';
import { useMesh } from './models';
import type { Lane } from './protocol';

export function orientationDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let mesh: { positions: Float32Array; indices: Uint32Array } | undefined;
  let centroids = new Float32Array(0);
  let restore = () => {};
  const cycle = new Cycle(6.5, 0.3);
  let loop = -1;
  let measuredLane: Lane | undefined;
  let progress = -1;
  let input = '';
  let previousTime = -1;
  let scrambled: Uint32Array = new Uint32Array(0);
  let flipped = 0;
  let faces = 0;

  function scramble(seed: number, patches: number, size: number) {
    const { indices } = mesh!;
    const r = rng(seed);
    const reach = size * size;
    const centres = Array.from({ length: patches }, () => {
      const f = Math.floor(r() * faces) * 3;
      return [centroids[f], centroids[f + 1], centroids[f + 2]];
    });
    const out = indices.slice();
    const flags = new Float32Array(faces);
    for (let f = 0; f < faces; f++) {
      const c = f * 3;
      const near = centres.some(([x, y, z]) => (centroids[c] - x) ** 2 + (centroids[c + 1] - y) ** 2 + (centroids[c + 2] - z) ** 2 < reach);
      if (near) {
        out[c + 1] = indices[c + 2];
        out[c + 2] = indices[c + 1];
        flags[f] = 1;
      }
    }
    return { out, flags };
  }

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU result directly.',
    preferred: 'cpu',
    cadence: 'cycle',
    stillTime: 6.5 * 0.7,
    params: [
      { kind: 'stepper', key: 'patches', label: 'Patches', hint: 'Patches of faces flipped inside out each loop.', min: 1, max: 6, value: 3, period: 6.5 },
      { kind: 'range', key: 'size', label: 'Patch radius', hint: 'How far each flipped patch reaches.', min: 0.1, max: 0.6, value: 0.3, step: 0.01, period: 19 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      loop = -1;
      measuredLane = undefined;
      mesh = await useMesh(meshName, ctx.meshBase);
      faces = mesh.indices.length / 3;
      centroids = new Float32Array(mesh.indices.length);
      for (let i = 0; i < mesh.indices.length; i++) {
        const v = mesh.indices[i] * 3;
        const f = Math.floor(i / 3) * 3;
        for (let c = 0; c < 3; c++) centroids[f + c] += mesh.positions[v + c] / 3;
      }
      surface = new LiveSurface(ctx.plate, ctx.model, { flipped: true }, true);
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      const phase = cycle.phase(t, null);
      let ms: number | null = null;
      const controls = [params.patches, params.size].join('/');
      // Autoplay changes the damage once per loop. Paused control edits
      // take effect immediately and use identical inputs in all three modes.
      const edited = previousTime === t && input !== controls;
      previousTime = t;
      input = controls;
      if (phase.loop !== loop || edited) {
        measuredLane = undefined;
        loop = phase.loop;
        const { out, flags } = scramble(loop + 1, params.patches as number, params.size as number);
        scrambled = out;
        surface?.setFaces(mesh!.positions, scrambled, { flipped: flags });
      }
      if (lane === 'resident' && context) {
        const frame = phase.progress;
        const solve = phase.runDue || measuredLane !== lane || !direct;
        direct ??= new SimplifiedView(context);
        if (solve) {
          measuredLane = undefined;
          const reply = await direct.present({
            op: 'topology-resident', call: 'orient', name: meshName, indices: scrambled, progress: frame,
          });
          if (!surface) return null;
          flipped = reply.value;
          cycle.markRan(phase.loop);
          measuredLane = lane;
          ms = reply.ms;
        } else if (frame !== progress) {
          await direct.present<null>({ op: 'topology-frame', progress: frame });
        }
        progress = frame;
        if (surface) surface.visible = false;
        return ms;
      }
      // A paused lane change needs a fresh solve of the same input.
      if (phase.runDue || measuredLane !== lane) {
        measuredLane = undefined;
        const reply = lane === 'emit'
          ? await crater().call<Uint32Array>({ op: 'topology', call: 'orient', name: meshName, indices: scrambled })
          : await crater().site<Uint32Array>(meshName, 'orient', scrambled);
        const flags = new Float32Array(faces);
        for (const f of reply.value) flags[f] = 1;
        flipped = reply.value.length;
        surface?.updateFaces('flipped', flags);
        cycle.markRan(phase.loop);
        measuredLane = lane;
        ms = reply.ms;
      }
      direct?.hide();
      if (surface) surface.visible = true;
      if (surface) surface.uniforms.uOriented.value = phase.progress;
      return ms;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${flipped.toLocaleString('en-US')} faces flipped`,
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
