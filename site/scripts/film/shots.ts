import type * as Film from './film';
import type { MeshData } from '../../src/tools/types';
type F = typeof Film & { T: any; engine: any };
type V = number[];

const film = () => (window as any).film as F;
export interface Shot { seconds: number; init(): Promise<void>; frame(t: number, n: number, shutter: number): Promise<void>; end(): void }

const at = (t: number, keys: [number, V][]): V => {
  // Catmull-Rom through the keys, so that the ball flies in one line.
  let i = 0;
  while (i < keys.length - 2 && t > keys[i + 1][0]) i++;
  const [a, b] = [keys[i], keys[i + 1]];
  const [p, q] = [keys[i - 1] ?? a, keys[i + 2] ?? b];
  const u = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])));
  return a[1].map((_, k) => {
    const d = b[0] - a[0];
    const m0 = p === a ? 0 : ((b[1][k] - p[1][k]) / (b[0] - p[0])) * d;
    const m1 = q === b ? 0 : ((q[1][k] - a[1][k]) / (q[0] - a[0])) * d;
    const u2 = u * u, u3 = u2 * u;
    return (2 * u3 - 3 * u2 + 1) * a[1][k] + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * b[1][k] + (u3 - u2) * m1;
  });
};
const place = (r: number, p: V) => [r, 0, 0, 0, 0, r, 0, 0, 0, 0, r, 0, p[0], p[1], p[2], 1];

/** A figure the ball ploughs through: what it took away stays away. */
function carved(name: string, smooth: number, r: number, path: (t: number) => V, seconds: number, pose: (t: number, ball: V) => any): Shot {
  let mesh: MeshData, ball: MeshData, figure: any, done = 0, trail: V[] = [];
  const f = film;
  const STEP = 1 / 30;
  // In the groove, normals come from the ball's way: no trace of the steps.
  const fix = (p: Float32Array, n: Float32Array) => {
    for (let i = 0; i < p.length; i += 3) {
      let best = 1e9, q: V = trail[0];
      for (let k = 1; k < trail.length; k++) {
        const [a, b] = [trail[k - 1], trail[k]];
        const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        const w = [p[i] - a[0], p[i + 1] - a[1], p[i + 2] - a[2]];
        const u = Math.min(1, Math.max(0, (w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] || 1)));
        const c = [a[0] + u * d[0], a[1] + u * d[1], a[2] + u * d[2]];
        const e = (p[i] - c[0]) ** 2 + (p[i + 1] - c[1]) ** 2 + (p[i + 2] - c[2]) ** 2;
        if (e < best) (best = e), (q = c);
      }
      const l = Math.sqrt(best);
      if (Math.abs(l - r) > r * 0.006) continue;
      const m = [(q[0] - p[i]) / l, (q[1] - p[i + 1]) / l, (q[2] - p[i + 2]) / l];
      // Only the groove's own faces: their flat normal points the same way.
      if (m[0] * n[i] + m[1] * n[i + 1] + m[2] * n[i + 2] > 0.9) (n[i] = m[0]), (n[i + 1] = m[1]), (n[i + 2] = m[2]);
    }
  };
  return {
    seconds,
    async init() {
      mesh = await f().model(name, smooth);
      const { value } = await f().engine.call('primitive', { shape: 'sphere', size: r * 2, detail: 40 });
      ball = value;
      figure = f().solid(mesh);
      f().scene.add(figure);
      done = 0; trail = [path(0)];
    },
    async frame(t, n, shutter) {
      let cut = false;
      while (done < t - 1e-6) {
        const [a, b] = [path(done), path(Math.min(t, done + STEP))];
        done = Math.min(t, done + STEP);
        trail.push(b);
        const l = ball.positions.length, both = new Float32Array(l * 2);
        for (let i = 0; i < l; i++) (both[i] = ball.positions[i] + a[i % 3]), (both[l + i] = ball.positions[i] + b[i % 3]);
        const { value: swept } = await f().engine.call('hull', { mesh: { positions: both, indices: new Uint32Array([...ball.indices, ...ball.indices.map((v) => v + l / 3)]) } });
        const { value } = await f().engine.call('boolean', { mesh, tool: { positions: swept.positions, indices: swept.indices }, operation: 'difference' });
        mesh = { positions: value.positions, indices: value.indices };
        cut = true;
      }
      if (cut) {
        // Tufts that hang in the air are swept away.
        const { value: c } = await f().engine.call('components', { mesh });
        if (c.count > 1) {
          const sizes = new Map<number, number>();
          for (const id of c.ids) sizes.set(id, (sizes.get(id) ?? 0) + 1);
          const largest = [...sizes].sort((a, b) => b[1] - a[1])[0][0];
          const kept = await f().engine.call('weld', { mesh: { positions: mesh.positions, indices: mesh.indices.filter((_, i) => c.ids[Math.floor(i / 3)] === largest) } });
          mesh = { positions: kept.value.positions, indices: kept.value.indices };
        }
      }
      if (cut) f().solid(mesh, undefined, figure, fix);
      await f().expose(t, n, shutter, (s: number) => pose(s, path(s)));
    },
    end() { f().scene.remove(figure); },
  };
}
// In from the right, through the mane, behind the head and out through the beard.
const round = (t: number): V => at(t, [[0, [110, -50, 88]], [1.4, [33, -14, 80]], [2.1, [20, 15, 86]], [2.8, [-15, 15, 84]], [3.5, [-34, -5, 64]], [4.3, [-17, -24.5, 36]], [5, [14, -24, 31]], [5.6, [48, -34, 40]], [6.2, [120, -70, 70]]]);

export const shots: Record<string, Shot> = {
  lion: carved('sampling', 0, 9, round, 6, (t, ball) => ({
    eye: [mixed(70, 10, t / 6), mixed(-190, -178, t / 6), mixed(50, 68, t / 6)], look: [0, 0, 64], fov: 32, lens: 1.8, focus: [0, -20, 66],
    key: 0.3, keyAt: [-160, -120, 240], rim: 1.7, rimAt: [-120, 150, 40], fill: 0.05,
    orb: { at: ball, r: 7, power: 1, light: 900 },
  })),
  cat: carved('signed', 1, 8.5, (t) => at(t, [[0, [30, -120, 62]], [1.4, [-1, -30, 44]], [2.4, [6, 14, 42]], [3.2, [14, 60, 42]], [4, [30, 120, 50]]]), 4, (t, ball) => ({
    eye: [mixed(-70, -28, t / 4), mixed(-190, -200, t / 4), mixed(60, 52, t / 4)], look: [0, 0, 51], fov: 34, lens: 1.8, focus: [0, -16, 48],
    key: 0.35, keyAt: [-160, -120, 240], rim: 1.9, rimAt: [140, 150, 40], fill: 0.05,
    orb: { at: ball, r: 6.8, power: 1, light: 900 },
  })),
  slabs: (() => {
    let parts: any[] = [];
    const N = 11;
    const f = film;
    return {
      seconds: 3.6,
      async init() {
        let rest = await f().model('sampling', 1);
        parts = [];
        for (let i = 1; i <= N; i++) {
          let piece = rest;
          if (i < N) { const { value: box } = await f().engine.call('primitive', { shape: 'cube', size: 300, detail: 1 }); const h = (i / N) * 100 + 0.137; const up = { positions: box.positions.map((v: number, k: number) => v + (k % 3 === 2 ? 150 + h : 0)), indices: box.indices }; const cut = async (operation: string) => { const { value } = await f().engine.call('boolean', { mesh: rest, tool: up, operation }); return { positions: value.positions, indices: value.indices }; }; piece = await cut('difference'); rest = await cut('intersection'); }
          const m = f().solid(piece);
          f().scene.add(m);
          parts.push(m);
        }
      },
      async frame(t: number, n: number, shutter: number) {
        await f().expose(t, n, shutter, (s: number) => {
          parts.forEach((m, i) => {
            const late = i * 0.05;
            const o = f().ease(0.2 + late, 1.5 + late, s) - f().ease(2.2 + late, 3 + late, s);
            m.position.z = i * 5.6 * o;
            m.rotation.z = (i - N / 2) * 0.16 * o;
          });
          const o = f().ease(0.2, 2, s) - f().ease(2.3, 3.5, s);
          return { eye: [mixed(-130, -40, s / 3.6), mixed(-250, -300, s / 3.6), mixed(60, 100, o)], look: [0, 0, mixed(52, 79, o)], fov: mixed(28, 33, o), lens: 2, focus: [0, -20, mixed(50, 82, o)], key: 2.2, keyAt: [-190, -150, 220], rim: 2.4, rimAt: [150, 140, 40], fill: 0.06 };
        });
      },
      end() { parts.forEach((m) => f().scene.remove(m)); },
    } as Shot;
  })(),
  gnome: (() => {
    let parts: any[] = [];
    const f = film;
    const inside = [-14.4, -10.5, 35];
    // The ball gets small, slips in through a window and becomes the lamp's light.
    const way: [number, V][] = [[0, [-95, -75, 78, 6]], [1.2, [-44, -52, 50, 4]], [2, [-23, -28, 38, 1.7]], [2.6, [-15.5, -12.5, 37, 1.3]], [3.2, [...inside, 2.3]], [9, [...inside, 2.3]]];
    return {
      seconds: 6.5,
      async init() {
        const mesh = await f().model('voxels', 0);
        const { value: ids } = await f().engine.call('components', { mesh });
        const part = (keep: (k: number) => boolean) => f().engine.call('weld', { mesh: { positions: mesh.positions, indices: mesh.indices.filter((_: number, i: number) => keep(ids.ids[Math.floor(i / 3)])) } }).then((r: any) => ({ positions: r.value.positions, indices: r.value.indices }));
        let lamp = await part((k) => k === 2);
        const { value: cube } = await f().engine.call('primitive', { shape: 'cube', size: 2, detail: 1 });
        const box = async (c: V, h: V) => {
          const tool = { positions: cube.positions.map((v: number, i: number) => v * h[i % 3] + c[i % 3]) as Float32Array, indices: cube.indices };
          const { value } = await f().engine.call('boolean', { mesh: lamp, tool, operation: 'difference' });
          lamp = { positions: value.positions, indices: value.indices };
        };
        await box([inside[0], inside[1], 35.4], [5, 5, 4.1]);
        for (const z of [33, 37.3]) for (const o of [-2.62, 2.62]) { await box([inside[0] + o, inside[1], z], [2, 7, 1.6]); await box([inside[0], inside[1] + o, z], [7, 2, 1.6]); }
        parts = [f().solid(await part((k) => k !== 2)), f().solid(lamp)];
        parts.forEach((m) => f().scene.add(m));
      },
      async frame(t: number, n: number, shutter: number) {
        const tall = innerWidth < innerHeight;
        const e = (s: number) => f().ease(0, 5, s);
        await f().expose(t, n, shutter, (s: number) => {
          const [x, y, z, r] = at(s, way);
          const lit = f().ease(2.5, 3.6, s);
          return { eye: [mixed(-70, -34, e(s)), mixed(-150, -205, e(s)), mixed(40, 44, e(s))], look: tall ? [mixed(-8, -1, e(s)), 0, mixed(42, 38, e(s))] : [mixed(0, 36, e(s)), 0, mixed(44, 50, e(s))], fov: 30, tall: 1.3, lift: 0, lens: 1.1, focus: [-13, -14, 40], key: mixed(0.3, 0.55, lit), keyAt: [-160, -120, 240], rim: 1.8, rimAt: [120, 150, 40], fill: 0.05, orb: { at: [x, y, z], r, power: 1, light: mixed(420, 620, lit) } };
        });
      },
      end() { parts.forEach((m) => f().scene.remove(m)); },
    } as Shot;
  })(),
};
function mixed(a: number, b: number, t: number) { const x = Math.min(1, Math.max(0, t)); return a + (b - a) * x; }
