// Cleanup, a looping before → after: each loop the part arrives as a triangle
// soup (every face with its own vertices, plus a fresh set of duplicate
// faces), drawn pulled apart; Crater welds and deduplicates it, and the faces
// settle together. Its options shape the soup: the share of faces that
// arrive twice (the copies float further out, darker), and whether some of
// the copies come with reversed winding, which the same-winding policy keeps.
// New values apply from the next loop.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { Cycle, LiveSurface, rng, takeOver } from './kit';
import { useMesh } from './models';
import type { Lane } from './protocol';

export function cleanupDriver(meshName = 'csg'): LiveDriver {
  let surface: LiveSurface | undefined;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let mesh: { positions: Float32Array; indices: Uint32Array } | undefined;
  let restore = () => {};
  const cycle = new Cycle(6.5, 0.3);
  let loop = -1;
  let measuredLane: Lane | undefined;
  let progress = -1;
  let input = '';
  let previousTime = -1;
  let tones: Float32Array = new Float32Array(0);
  let soup: Float32Array = new Float32Array(0);
  let before = { vertices: 0, faces: 0 };
  let after: typeof before | undefined;

  function makeSoup(seed: number, share: number, reversed: boolean) {
    const { positions, indices } = mesh!;
    const r = rng(seed);
    // Face start, and 0 original, 1 duplicate, 2 reversed duplicate.
    const faces: [number, number][] = [];
    for (let f = 0; f < indices.length; f += 3) {
      faces.push([f, 0]);
      if (r() < share) faces.push([f, reversed && r() < 0.5 ? 2 : 1]);
    }
    const out = new Float32Array(faces.length * 9);
    const centroids = new Float32Array(faces.length * 3);
    const tone = new Float32Array(faces.length);
    faces.forEach(([f, kind], i) => {
      for (let k = 0; k < 3; k++) {
        const v = indices[f + (kind === 2 ? (3 - k) % 3 : k)] * 3;
        for (let c = 0; c < 3; c++) {
          out[i * 9 + k * 3 + c] = positions[v + c];
          centroids[i * 3 + c] += positions[v + c] / 3;
        }
      }
      // The copies part further than the originals while the soup is apart.
      if (kind) for (let c = 0; c < 3; c++) centroids[i * 3 + c] *= 1.5;
      tone[i] = kind === 0 ? 1 : kind === 1 ? 0.35 : 0;
    });
    return { out, centroids, tone };
  }

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU result directly.',
    preferred: 'cpu',
    cadence: 'cycle',
    stillTime: 6.5 * 0.7,
    params: [
      { kind: 'range', key: 'duplicates', label: 'Duplicate faces', hint: 'Share of faces that arrive twice in the soup.', min: 0, max: 40, value: 12, step: 1, unit: '%', period: 13 },
      { kind: 'toggle', key: 'reversed', label: 'Reversed copies', hint: 'Half the copies come flipped; same-winding cleanup keeps them.', value: false, period: 13 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      loop = -1;
      measuredLane = undefined;
      mesh = await useMesh(meshName, ctx.meshBase);
      surface = new LiveSurface(ctx.plate, ctx.model, { centroid: true, region: true });
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      const phase = cycle.phase(t, null);
      let ms: number | null = null;
      const controls = [params.duplicates, params.reversed].join('/');
      // Autoplay changes the damage once per loop. Paused control edits
      // take effect immediately and use identical inputs in all three modes.
      const edited = previousTime === t && input !== controls;
      previousTime = t;
      input = controls;
      if (phase.loop !== loop || edited) {
        measuredLane = undefined;
        loop = phase.loop;
        const { out, centroids, tone } = makeSoup(loop + 3, (params.duplicates as number) / 100, params.reversed as boolean);
        soup = out;
        tones = tone;
        after = undefined;
        before = { vertices: soup.length / 3, faces: soup.length / 9 };
        const indices = new Uint32Array(before.vertices);
        for (let i = 0; i < before.vertices; i++) indices[i] = i;
        surface?.setFaces(soup, indices, { region: tone });
        surface?.setFaceVectors('aCentroid', centroids);
      }
      if (lane === 'resident' && context) {
        const frame = phase.progress;
        const solve = phase.runDue || measuredLane !== lane || !direct;
        direct ??= new SimplifiedView(context);
        if (solve) {
          measuredLane = undefined;
          const reply = await direct.present<typeof before>({
            op: 'topology-resident', call: 'cleanupSoup', positions: soup, tones, progress: frame,
          });
          if (!surface) return null;
          after = reply.value;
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
        type Cleaned = { positions: Float32Array; indices: Uint32Array };
        const reply = lane === 'emit'
          ? await crater().call<Cleaned>({ op: 'topology', call: 'cleanupSoup', positions: soup })
          : await crater().siteFn<Cleaned>('cleanupSoup', soup);
        after = { vertices: reply.value.positions.length / 3, faces: reply.value.indices.length / 3 };
        cycle.markRan(phase.loop);
        measuredLane = lane;
        ms = reply.ms;
      }
      direct?.hide();
      if (surface) surface.visible = true;
      if (surface) surface.uniforms.uExplode.value = (1 - phase.progress) * 0.24;
      return ms;
    },
    get triangleCount() { return after ? undefined : before.faces; },
    status: () => after
      ? `${before.faces.toLocaleString('en-US')} → ${after.faces.toLocaleString('en-US')} triangles · ${before.vertices.toLocaleString('en-US')} → ${after.vertices.toLocaleString('en-US')} vertices`
      : `${before.vertices.toLocaleString('en-US')} vertices`,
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
