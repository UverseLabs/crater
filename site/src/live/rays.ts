// Live ray casting: a scanner orbits the part and casts a block of rays at it
// every frame; Crater returns the first hits, drawn as ink points that fade.
// Options: the block's spread, its rays per side and each ray's maximum
// distance (the API's per-ray limit). Position is the point here, so the
// pointer moves the scanner.
import { BufferAttribute, BufferGeometry, Points, PointsMaterial, Sphere, Vector3, type Group } from 'three';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import type { Lane } from './protocol';
import { showModel, useMesh } from './models';

/** Rays per side at most, finest first; the driver steps down when frames run long. */
const CAPS = [64, 48, 32, 24];
const TRAIL = 6; // frames of hits kept on screen
const EYE = 3.2; // the scanner's distance from the part's centre

export function raysDriver(meshName = 'csg'): LiveDriver {
  let ctx: LiveContext | undefined;
  let undo = () => {};
  let group: Group | undefined;
  let points: Points | undefined;
  let level = 0;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let frame = 0;
  let onDevice = false;
  let positions = new Float32Array(0);
  /** Rays per side in the current block, and the hits of the last frame. */
  let n = 0;
  let hits = 0;

  function build() {
    positions = new Float32Array(n * n * TRAIL * 3).fill(Number.NaN);
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(positions, 3));
    // Unfilled trail slots are NaN (never drawn); give three a fixed bound
    // instead of letting it compute one from them.
    geometry.boundingSphere = new Sphere(new Vector3(), 4);
    if (points) {
      points.geometry.dispose();
      points.geometry = geometry;
    }
    return geometry;
  }

  function rays(azimuth: number, elevation: number, spread: number, reach: number): Float32Array {
    const d = EYE;
    const eye = [Math.sin(azimuth) * Math.cos(elevation) * d, Math.sin(elevation) * d, Math.cos(azimuth) * Math.cos(elevation) * d];
    const f = [-eye[0] / d, -eye[1] / d, -eye[2] / d];
    const rl = Math.hypot(f[2], f[0]) || 1;
    const r = [-f[2] / rl, 0, f[0] / rl];
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    const half = Math.tan((spread * Math.PI) / 180);
    const out = new Float32Array(n * n * 7);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const x = (((i + 0.5) / n) * 2 - 1) * half;
        const y = (((j + 0.5) / n) * 2 - 1) * half;
        const dir = [f[0] + r[0] * x + u[0] * y, f[1] + r[1] * x + u[1] * y, f[2] + r[2] * x + u[2] * y];
        const len = Math.hypot(dir[0], dir[1], dir[2]);
        const k = (j * n + i) * 7;
        out.set([eye[0], eye[1], eye[2], dir[0] / len, dir[1] / len, dir[2] / len, reach], k);
      }
    }
    return out;
  }

  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw ray hits directly on the GPU.',
    preferred: 'emit',
    pointer: true,
    params: [
      { kind: 'range', key: 'spread', label: 'Spread', hint: 'Half-angle of the block of rays the scanner casts.', min: 4, max: 32, value: 20, step: 1, unit: '°', period: 10 },
      { kind: 'range', key: 'grid', label: 'Rays per side', hint: 'The block is this many rays square.', min: 16, max: 64, value: 48, step: 8, period: 13 },
      { kind: 'range', key: 'reach', label: 'Max distance', hint: 'Each ray stops here; hits further away are not returned.', min: 2.2, max: 5, value: 4.4, step: 0.05, sweep: [0.12, 1], period: 15 },
    ],
    async open(c) {
      ctx = c;
      const { indices } = await useMesh(meshName, c.meshBase);
      this.triangleCount = indices.length / 3;
      undo = await showModel(c, meshName);
      group = c.model;
      n = CAPS[0];
      points = new Points(build(), new PointsMaterial({ color: 0x050505, size: 2.2, sizeAttenuation: false }));
      points.frustumCulled = false;
      group.add(points);
    },
    async step(t: number, lane: Lane, pointer: PointerInput | null, params) {
      const side = Math.min(params.grid as number, CAPS[level]);
      if (side !== n) {
        n = side;
        build();
      }
      const azimuth = pointer ? pointer.x * Math.PI : t * 0.9;
      const elevation = pointer ? pointer.y * 1.1 : 0.45 * Math.sin(t * 0.37);
      const block = rays(azimuth, elevation, params.spread as number, params.reach as number);
      if (lane === 'resident') {
        if (!ctx) return null;
        direct ??= new SimplifiedView(ctx);
        const result = await direct.present({
          op: 'rays-resident', name: meshName, rays: block, lift: 0, ratio: Math.min(2, devicePixelRatio), trail: TRAIL, reset: !onDevice,
        });
        if (!ctx) return null;
        hits = result.value;
        onDevice = true;
        points!.visible = false;
        return result.ms;
      }
      const reply = await crater().call<Float32Array>({ op: 'rays', name: meshName, lane, rays: block });
      if (!ctx) return null;
      if (onDevice) {
        positions.fill(Number.NaN);
        direct?.hide();
        points!.visible = true;
        onDevice = false;
      }
      const count = n * n;
      if (reply.value.length === count * 4) {
        const slot = (frame++ % TRAIL) * count * 3;
        hits = 0;
        for (let i = 0; i < count; i++) {
          positions[slot + i * 3] = reply.value[i * 4];
          positions[slot + i * 3 + 1] = reply.value[i * 4 + 1];
          positions[slot + i * 3 + 2] = reply.value[i * 4 + 2];
          if (!Number.isNaN(reply.value[i * 4])) hits++;
        }
        points!.geometry.getAttribute('position').needsUpdate = true;
      }
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= CAPS.length) return false;
      level++;
      return true;
    },
    status: () => `${(n * n).toLocaleString('en-US')} rays · ${hits.toLocaleString('en-US')} hits`,
    close() {
      undo();
      if (points) group?.remove(points);
      points?.geometry.dispose();
      direct?.close();
      direct = undefined;
      ctx = undefined;
      onDevice = false;
    },
  };
}
