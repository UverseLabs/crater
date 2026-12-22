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
function carved(id: string, options: object, inside: [number, number, number], r: number, path: (t: number) => V, seconds: number, pose: (t: number, ball: V) => any): Shot {
  let mesh: MeshData, ball: MeshData, body: any, done = 0, trail: V[] = [];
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
      const model = await f().model(id, options);
      mesh = model.mesh;
      const { value } = await f().engine.call('primitive', { shape: 'sphere', size: r * 2, detail: 40 });
      ball = value;
      body = new (f() as any).Body(model, f().raw(...inside)).set(mesh);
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
      if (cut) body.set(mesh, fix);
      await f().expose(t, n, shutter, (s: number) => pose(s, path(s)));
    },
    end() { body.end(); },
  };
}
// In from the right, through the mane, behind the head and out through the beard.
const round = (t: number): V => at(t, [[0, [110, -50, 88]], [1.4, [33, -14, 80]], [2.1, [20, 15, 86]], [2.8, [-15, 15, 84]], [3.5, [-35, -5, 62]], [3.9, [-37, -16, 50]], [4.3, [-21, -24.5, 37]], [5, [14, -24, 31]], [5.6, [48, -34, 40]], [6.2, [120, -70, 70]]]);

const word = { rim: 1.6, fill: 0.05, keyAt: [-160, -120, 240] };
const clean = (v: any): MeshData => ({ positions: v.positions, indices: v.indices });
/** A box with these corners. */
async function box(lo: V, hi: V): Promise<MeshData> {
  const { value } = await film().engine.call('primitive', { shape: 'cube', size: 1, detail: 1 });
  return { positions: value.positions.map((v: number, i: number) => mixed(lo[i % 3], hi[i % 3], v + 0.5)), indices: value.indices };
}

export const shots: Record<string, Shot> = {
  lion: carved('lion_head', {}, [0xffb04a, 0.6, 0.3], 9, round, 5.6, (t, ball) => ({
    ...word, eye: [mixed(70, 10, t / 6), mixed(-190, -178, t / 6), mixed(50, 68, t / 6)], look: [0, 0, 64], fov: 32, lens: 1.6, focus: [0, -20, 66],
    key: 1.6, rimAt: [-120, 150, 40], env: 0.55, orb: { at: ball, r: 7, power: 1, light: 1500 },
  })),
  bull: (() => {
    let parts: any[] = [];
    const N = 12, f = film;
    const ball = (t: number): V => at(t, [[0, [-70, -60, 130]], [0.9, [-26, -52, 104]], [2.1, [26, -52, 30]], [3, [80, -60, 4]]]);
    return {
      seconds: 3.8,
      async init() {
        const model = await f().model('bull_head', { turn: -0.55 });
        let rest = model.mesh;
        parts = [];
        for (let i = 1; i <= N; i++) {
          let piece = rest;
          if (i < N) {
            const tool = await box([-150, -150, (i / N) * 100 + 0.137], [150, 150, 300]);
            piece = clean((await f().engine.call('boolean', { mesh: rest, tool, operation: 'difference' })).value);
            rest = clean((await f().engine.call('boolean', { mesh: rest, tool, operation: 'intersection' })).value);
          }
          parts.push(new (f() as any).Body(model, f().raw(0xffb04a, 0.55, 0.3)).set(piece));
        }
      },
      async frame(t, n, shutter) {
        await f().expose(t, n, shutter, (s: number) => {
          // The ball comes down in front, and every slice it passes lets go.
          parts.forEach(({ group }, i) => {
            const late = (N - i) * 0.07;
            const o = f().ease(0.35 + late, 1.5 + late, s) - f().ease(2.5 + (N - i) * 0.03, 3.3 + (N - i) * 0.03, s);
            group.position.z = i * 5.4 * o;
            group.rotation.z = (i - N / 2) * 0.13 * o;
          });
          const o = f().ease(0.3, 2, s) - f().ease(2.6, 3.8, s);
          return { ...word, eye: [mixed(-150, -70, s / 3.8), mixed(-230, -290, o), mixed(60, 150, o)], look: [0, 0, mixed(52, 84, o)], fov: mixed(28, 33.5, o), lens: 1.6, focus: [0, -20, 60], key: 2.4, rimAt: [150, 140, 40], env: 0.8, orb: { at: ball(s), r: 6, power: 1, light: 1700 } };
        });
      },
      end() { parts.forEach((m) => m.end()); },
    } as Shot;
  })(),
  horse: (() => {
    let layers: any[] = [], top: any, low: any;
    const f = film;
    const height = (t: number) => 104 - 112 * f().ease(0.3, 2.9, t);
    const ball = (t: number): V => { const a = -1.9 + t * 3.1; return [Math.cos(a) * 46, Math.sin(a) * 40, height(t)]; };
    return {
      seconds: 4,
      async init() {
        const { T } = f();
        const model = await f().model('horse_statue_01');
        top = new T.Plane(new T.Vector3(0, 0, 1), 0);
        low = new T.Plane(new T.Vector3(0, 0, -1), 0);
        const body = new (f() as any).Body(model, f().raw(0x8a8178)).set(model.mesh);
        (model.skin as any).clippingPlanes = [low];
        (model.skin as any).clipShadows = true;
        const { value } = await f().engine.call('simplify', { mesh: model.mesh, ratio: 0.03, fitted: false });
        const g = new T.BufferGeometry();
        g.setAttribute('position', new T.BufferAttribute(value.positions, 3));
        g.setIndex([...value.indices]);
        const facets = new T.Mesh(g.toNonIndexed(), new T.MeshStandardMaterial({ color: 0x9a8f82, metalness: 0.15, roughness: 0.42, flatShading: true, side: T.DoubleSide, clippingPlanes: [top], clipShadows: true }));
        facets.castShadow = facets.receiveShadow = true;
        const lines = (f() as any).wires(value.positions, value.indices, 0.1, 1.7, [1.2, 0.24, 0.01]);
        lines.material.clipping = true;
        lines.material.clippingPlanes = [top];
        f().scene.add(facets, lines);
        layers = [facets, lines, body];
      },
      async frame(t, n, shutter) {
        await f().expose(t, n, shutter, (s: number) => {
          top.constant = -height(s);
          low.constant = height(s);
          const glow = mixed(1, 0.6, f().ease(2.6, 3.8, s));
          layers[1].material.color.setRGB(1.2 * glow, 0.24 * glow, 0.01 * glow);
          return { ...word, eye: [mixed(60, -40, s / 4), mixed(-215, -205, s / 4), mixed(66, 58, s / 4)], look: [0, 0, 51], fov: 32, lens: 1.4, focus: [0, -8, 60], key: 1, rimAt: [150, 140, 40], env: 0.25, orb: { at: ball(s), r: 5.5, power: 1, light: 1100 } };
        });
      },
      end() { layers[2].end(); f().scene.remove(layers[0], layers[1]); },
    } as Shot;
  })(),
  cat: (() => {
    let body: any, shell: MeshData, tool: MeshData;
    const f = film;
    const open = (t: number) => mixed(40, 1.5, f().ease(0.3, 2.6, t));
    return {
      seconds: 3.8,
      async init() {
        const model = await f().model('concrete_cat_statue');
        shell = clean((await f().engine.call('hollow', { mesh: model.mesh, thickness: 3.2 })).value);
        body = new (f() as any).Body(model, f().raw(0xa9a29a)).set(shell);
        tool = await box([0, -150, -50], [200, 150, 200]);
      },
      async frame(t, n, shutter) {
        const { value } = await f().engine.call('boolean', { mesh: shell, tool, operation: 'difference', matrix: place(1, [open(t), 0, 0]) });
        body.set(clean(value));
        await f().expose(t, n, shutter, (s: number) => ({ ...word, eye: [mixed(130, 185, s / 3.8), mixed(-190, -120, s / 3.8), mixed(64, 70, s / 3.8)], look: [0, 0, 49], fov: 30, lens: 1.4, focus: [2, 0, 50], key: 0.9, keyAt: [240, -160, 200], rimAt: [-60, 170, 40], env: 0.3, orb: { at: [-3, mixed(4, -2, s / 3.8), mixed(24, 44, f().ease(0.6, 3.6, s))], r: 5, power: 1, light: 520 } }));
      },
      end() { body.end(); },
    } as Shot;
  })(),
  shark: (() => {
    let body: any, mesh: MeshData, group: any;
    const f = film;
    const front = (t: number) => mixed(-54, 54, f().ease(0.3, 2.7, t));
    return {
      seconds: 3.8,
      async init() {
        const { T } = f();
        const model = await f().model('bronze_shark_statue', { turn: Math.PI / 2 });
        mesh = model.mesh;
        body = new (f() as any).Body(model, f().raw(0x8a8178)).set(mesh);
        group = new T.Group();
        f().scene.add(group);
      },
      async frame(t, n, shutter) {
        const { T } = f();
        const x = front(t), ids: number[] = [];
        group.clear();
        for (let i = 0; i < mesh.indices.length; i += 3) if ([0, 1, 2].every((k) => mesh.positions[mesh.indices[i + k] * 3] < x)) ids.push(mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]);
        if (ids.length > 60) {
          const { value } = await f().engine.call('hull', { mesh: { positions: Float32Array.from(ids.flatMap((v) => [...mesh.positions.subarray(v * 3, v * 3 + 3)])), indices: Uint32Array.from(ids.keys()) } });
          const g = new T.BufferGeometry();
          g.setAttribute('position', new T.BufferAttribute(value.positions, 3));
          g.setIndex([...value.indices]);
          const flat = g.toNonIndexed();
          flat.computeVertexNormals();
          group.add(new T.Mesh(flat, new T.MeshPhysicalMaterial({ color: 0xff7a28, transparent: true, opacity: 0.07, roughness: 0.4, metalness: 0, side: T.DoubleSide, depthWrite: false })), (f() as any).wires(value.positions, value.indices, 14, 3, [0.95, 0.17, 0.005]));
        }
        await f().expose(t, n, shutter, (s: number) => ({ ...word, eye: [mixed(-90, 30, s / 3.8), -215, mixed(70, 52, s / 3.8)], look: [0, 0, 29], fov: 27, tall: 1.75, lens: 1.4, focus: [0, -8, 30], key: 2.2, rimAt: [150, 140, 40], env: 0.8, orb: { at: [front(s) + 4, -34, 44], r: 5, power: 1, light: 1100 } }));
      },
      end() { body.end(); f().scene.remove(group); },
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
        const model = await f().model('garden_gnome');
        const mesh = model.mesh;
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
        parts = [new (f() as any).Body(model, f().raw(0x3a3632)).set(await part((k) => k !== 2)), new (f() as any).Body(model, f().raw(0x3a3632, 0.4)).set(lamp)];
      },
      async frame(t: number, n: number, shutter: number) {
        const tall = innerWidth < innerHeight;
        const e = (s: number) => f().ease(0, 5, s);
        await f().expose(t, n, shutter, (s: number) => {
          const [x, y, z, r] = at(s, way);
          const lit = f().ease(2.5, 3.6, s);
          const night = f().ease(1.7, 3.3, s);
          return { eye: [mixed(-70, -34, e(s)), mixed(-150, -205, e(s)), mixed(40, 44, e(s))], look: tall ? [mixed(-8, -1, e(s)), 0, mixed(47, 38, e(s))] : [mixed(0, 36, e(s)), 0, mixed(51, 50, e(s))], fov: 30, tall: 1.3, lift: 0, night, lens: 1.1, focus: [-13, -14, 40], key: mixed(0.3, 0.55, lit), keyAt: [-160, -120, 240], rim: 1.8, rimAt: [120, 150, 40], fill: 0.05, orb: { at: [x, y, z], r, power: mixed(1, 1.7, night), light: mixed(420, 760, lit) } };
        });
      },
      end() { parts.forEach((m) => m.end()); },
    } as Shot;
  })(),
};
function mixed(a: number, b: number, t: number) { const x = Math.min(1, Math.max(0, t)); return a + (b - a) * x; }
