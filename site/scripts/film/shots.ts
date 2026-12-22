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

/** The ball glides through a figure and the hole follows it: every picture is one cut of the whole model. */
function live(id: string, inside: [number, number, number], r: number, path: (t: number) => V, seconds: number, pose: (t: number, ball: V) => any): Shot {
  let mesh: MeshData, ball: MeshData, body: any;
  const f = film;
  return {
    seconds,
    async init() {
      const model = await f().model(id);
      mesh = model.mesh;
      const { value } = await f().engine.call('primitive', { shape: 'sphere', size: r * 2, detail: 64 });
      ball = clean(value);
      body = new (f() as any).Body(model, f().raw(...inside)).set(mesh);
    },
    async frame(t, n, shutter) {
      await f().expose(t, n, shutter, (s: number) => pose(s, path(s)), async (s: number) => {
        const c = path(s);
        const { value } = await f().engine.call('boolean', { mesh, tool: ball, operation: 'difference', matrix: place(1, c) });
        // The new faces lie on the ball: its own normals, turned inwards.
        body.set(clean(value), (p: Float32Array, m: Float32Array) => {
          for (let i = 0; i < p.length; i += 3) {
            const d = [c[0] - p[i], c[1] - p[i + 1], c[2] - p[i + 2]], l = Math.hypot(...d);
            if (Math.abs(l - r) < r * 0.006 && (d[0] * m[i] + d[1] * m[i + 1] + d[2] * m[i + 2]) / l > 0.9) for (let k = 0; k < 3; k++) m[i + k] = d[k] / l;
          }
        });
      }, 2);
    },
    end() { body.end(); },
  };
}
// In from the right, across the face, round the mane and out through the beard.
const through = (t: number): V => at(t, [[0, [120, -50, 96]], [1.7, [44, -12, 84]], [2.5, [19, -9, 80]], [3.3, [-17, -7, 84]], [4.1, [-31, -6, 58]], [4.9, [-8, -17, 34]], [5.6, [28, -18, 34]], [6.4, [120, -60, 60]]]);

const word = { tall: 1.62, lift: 0.36, rim: 1.6, fill: 0.05, keyAt: [-160, -120, 240] };
const clean = (v: any): MeshData => ({ positions: v.positions, indices: v.indices });
/** A box with these corners. */
async function box(lo: V, hi: V): Promise<MeshData> {
  const { value } = await film().engine.call('primitive', { shape: 'cube', size: 1, detail: 1 });
  return { positions: value.positions.map((v: number, i: number) => mixed(lo[i % 3], hi[i % 3], v + 0.5)), indices: value.indices };
}

export const shots: Record<string, Shot> = {
  lion: live('lion_head', [0xffb04a, 0.6, 0.3], 21, through, 6.2, (t, ball) => ({
    ...word, eye: [mixed(60, -10, t / 6.2), mixed(-196, -184, t / 6.2), mixed(52, 66, t / 6.2)], look: [0, 0, 60], fov: 32, lens: 1.6, focus: [0, -20, 62],
    key: 1.6, rimAt: [-120, 150, 40], env: 0.55, orb: { at: ball, r: 4.5, power: 1, light: 1500 },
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
          let piece = rest, rim: any;
          if (i < N) {
            const { value: cut } = await f().engine.call('slice', { mesh: model.mesh, point: [0, 0, (i / N) * 100 + 0.137], normal: [0, 0, 1] });
            rim = (f() as any).strokes(cut.segments, 3, [1.3, 0.3, 0.01]);
            const tool = await box([-150, -150, (i / N) * 100 + 0.137], [150, 150, 300]);
            piece = clean((await f().engine.call('boolean', { mesh: rest, tool, operation: 'difference' })).value);
            rest = clean((await f().engine.call('boolean', { mesh: rest, tool, operation: 'intersection' })).value);
          }
          parts.push(new (f() as any).Body(model, f().raw(0xffb04a, 0.55, 0.3)).set(piece));
          if (rim) parts[i - 1].group.add(rim);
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
    let bodies: any[] = [], wrong: any, up: any, down: any;
    const f = film;
    const height = (t: number) => 106 - 116 * f().ease(0.7, 3.3, t);
    const ball = (t: number): V => { const a = -1.9 + t * 3.1; return [Math.cos(a) * 38, Math.sin(a) * 40, height(t)]; };
    return {
      seconds: 4.6,
      async init() {
        const { T } = f();
        const model = await f().model('horse_statue_01');
        up = new T.Plane(new T.Vector3(0, 0, 1), 0);
        down = new T.Plane(new T.Vector3(0, 0, -1), 0);
        const { positions: p, indices } = model.mesh as MeshData;
        // A third of the faces turned inside out, in patches.
        const noise = Array.from({ length: indices.length / 3 }, (_, t) => {
          const [x, y, z] = [0, 1, 2].map((k) => (p[indices[t * 3] * 3 + k] + p[indices[t * 3 + 1] * 3 + k] + p[indices[t * 3 + 2] * 3 + k]) / 3);
          return Math.sin(x * 0.31 + 2 * Math.sin(z * 0.13)) + Math.sin(y * 0.37 + 1.7 * Math.sin(x * 0.17)) + Math.sin(z * 0.29 + 1.5 * Math.sin(y * 0.19 + 1));
        });
        const limit = [...noise].sort((a, b) => b - a)[Math.floor(noise.length / 3)];
        const turned = Uint32Array.from(indices), good: number[] = [], bad: number[] = [];
        noise.forEach((v, t) => {
          const [a, b, c] = indices.slice(t * 3, t * 3 + 3);
          if (v > limit) (turned[t * 3 + 1] = c), (turned[t * 3 + 2] = b), bad.push(a, b, c);
          else good.push(a, b, c);
        });
        const { value } = await f().engine.call('orient', { mesh: { positions: p, indices: turned } });
        if (value.flipped !== bad.length / 3 || value.indices.some((v: number, i: number) => v !== indices[i])) throw new Error(`horse: ${value.flipped} of ${bad.length / 3} faces turned back`);
        const skin = (plane: any) => { const m = (model.skin as any).clone(); m.clippingPlanes = [plane]; m.clipShadows = true; return m; };
        const make = (plane: any, mesh: MeshData) => new (f() as any).Body({ ...model, skin: skin(plane) }, f().raw(0x8a8178)).set(mesh);
        bodies = [make(up, clean(value)), make(down, { positions: p, indices: Uint32Array.from(good) })];
        const g = new T.BufferGeometry();
        g.setAttribute('position', new T.BufferAttribute(p, 3));
        g.setIndex(bad);
        g.computeVertexNormals();
        wrong = new T.Mesh(g, new T.MeshStandardMaterial({ color: 0xff5a0a, emissive: 0xff4a00, emissiveIntensity: 0.25, roughness: 0.5, side: T.DoubleSide, clippingPlanes: [down], clipShadows: true }));
        wrong.castShadow = wrong.receiveShadow = true;
        f().scene.add(wrong);
      },
      async frame(t, n, shutter) {
        await f().expose(t, n, shutter, (s: number) => {
          up.constant = -height(s);
          down.constant = height(s);
          return { ...word, eye: [mixed(60, -40, s / 4.6), mixed(-215, -205, s / 4.6), mixed(66, 58, s / 4.6)], look: [0, 0, 51], fov: 32, lens: 1.4, focus: [0, -8, 60], key: 1, rimAt: [150, 140, 40], env: 0.3, orb: { at: ball(s), r: 5.5, power: 1, light: 1100 } };
        });
      },
      end() { bodies.forEach((b) => b.end()); f().scene.remove(wrong); },
    } as Shot;
  })(),
  simple: (() => {
    // From every triangle to a few hundred, each step simplified by Crater from the original.
    const STEPS = 60;
    let levels: { count: number; facets: any; lines: any }[] = [], body: any, all = 0;
    const f = film;
    const level = (t: number) => (t < 1.2 ? f().ease(0.4, 1.2, t) : 1 + (STEPS - 1) * Math.min(1, (t - 1.2) / 2.9) ** 0.9);
    return {
      seconds: 5.2,
      async init() {
        const { T } = f();
        const model = await f().model('horse_statue_01');
        body = new (f() as any).Body(model, f().raw(0x8a8178)).set(model.mesh);
        all = model.mesh.indices.length / 3;
        // The colour and the direction of the original at its nearest corner.
        const from = body.skin.geometry.attributes, P = from.position.array, N = from.normal.array, U = from.uv.array;
        const image = (model.skin as any).map.image, SIZE = 1024;
        const g2 = Object.assign(document.createElement('canvas'), { width: SIZE, height: SIZE }).getContext('2d', { willReadFrequently: true })!;
        g2.drawImage(image, 0, 0, SIZE, SIZE);
        const texels = g2.getImageData(0, 0, SIZE, SIZE).data;
        const flip = (model.skin as any).map.flipY;
        const CELL = 3, cells = new Map<string, number[]>();
        const cell = (v: number) => Math.floor(v / CELL);
        for (let i = 0; i < P.length; i += 3) { const k = `${cell(P[i])},${cell(P[i + 1])},${cell(P[i + 2])}`; const c = cells.get(k); if (c) c.push(i); else cells.set(k, [i]); }
        const nearest = (x: number, y: number, z: number, n: number[]) => {
          let best = 1e9, hit = 0;
          for (let r = 1; r < 5 && best === 1e9; r++) for (let a = -r; a <= r; a++) for (let b = -r; b <= r; b++) for (let c = -r; c <= r; c++) for (const i of cells.get(`${cell(x) + a},${cell(y) + b},${cell(z) + c}`) ?? []) {
            // On thin parts, the side that faces the same way.
            const d = (P[i] - x) ** 2 + (P[i + 1] - y) ** 2 + (P[i + 2] - z) ** 2 + (N[i] * n[0] + N[i + 1] * n[1] + N[i + 2] * n[2] < 0 ? 100 : 0);
            if (d < best) (best = d), (hit = i);
          }
          return hit / 3;
        };
        const c = new T.Color();
        levels = [];
        for (let i = 1; i <= STEPS; i++) {
          const { value } = await f().engine.call('simplify', { mesh: model.mesh, ratio: (420 / all) ** (i / STEPS), fitted: true });
          const g = new T.BufferGeometry();
          g.setAttribute('position', new T.BufferAttribute(value.positions, 3));
          g.setIndex([...value.indices]);
          const flat = g.toNonIndexed();
          flat.computeVertexNormals();
          const q = flat.attributes.position.array, m = flat.attributes.normal.array, colors = new Float32Array(q.length);
          const hard = f().ease(0.02, 0.5, i / STEPS);
          for (let v = 0; v < q.length; v += 3) {
            const own = [m[v], m[v + 1], m[v + 2]], k = nearest(q[v], q[v + 1], q[v + 2], own);
            const x = Math.floor((((U[k * 2] % 1) + 1) % 1) * SIZE), y = Math.floor((((U[k * 2 + 1] % 1) + 1) % 1) * SIZE), at = ((flip ? SIZE - 1 - y : y) * SIZE + x) * 4;
            c.setRGB(texels[at] / 255, texels[at + 1] / 255, texels[at + 2] / 255, T.SRGBColorSpace);
            colors.set([c.r, c.g, c.b], v);
            const n = own.map((o, e) => mixed(N[k * 3 + e], o, hard)), l = Math.hypot(...n) || 1;
            m.set(n.map((o) => o / l), v);
          }
          // Hard faces have one colour each.
          for (let v = 0; v < q.length; v += 9) for (let e = 0; e < 3; e++) { const mean = (colors[v + e] + colors[v + 3 + e] + colors[v + 6 + e]) / 3; for (const o of [0, 3, 6]) colors[v + o + e] = mixed(colors[v + o + e], mean, hard); }
          flat.setAttribute('color', new T.BufferAttribute(colors, 3));
          const facets = new T.Mesh(flat, new T.MeshStandardMaterial({ vertexColors: true, metalness: 0, roughness: 0.36, side: T.DoubleSide }));
          facets.castShadow = facets.receiveShadow = true;
          const seen = f().ease(0.12, 0.85, i / STEPS);
          const lines = (f() as any).wires(value.positions, value.indices, 0.1, mixed(0.5, 1.8, seen), [1.2, 0.24, 0.01]);
          lines.material.transparent = true;
          lines.material.opacity = seen;
          facets.visible = lines.visible = false;
          f().scene.add(facets, lines);
          levels.push({ count: value.indices.length / 3, facets, lines });
        }
        (window as any).triangles = all;
      },
      async frame(t, n, shutter) {
        const now = Math.round(level(t));
        (window as any).triangles = now ? levels[now - 1].count : all;
        let sample = 0;
        await f().expose(t, n, shutter, (s: number) => {
          // Between two steps a part of the samples already shows the next one, so one melts into the other.
          const l = level(t), show = Math.floor(l) + ((sample++ * 0.618034) % 1 < l % 1 ? 1 : 0);
          body.group.visible = show === 0;
          levels.forEach((x, i) => (x.facets.visible = x.lines.visible = i === show - 1));
          const a = -1.6 + s * 1.45;
          return { ...word, eye: [mixed(-60, 50, s / 5.2), -210, mixed(56, 64, s / 5.2)], look: [0, 0, 51], fov: 32, lens: 1.4, focus: [0, -8, 56], key: 1.2, rimAt: [150, 140, 40], env: 0.3, orb: { at: [Math.cos(a) * 62, Math.sin(a) * 50, mixed(96, 34, s / 5.2)], r: 5.5, power: 1, light: 1100 } };
        });
      },
      end() { body.end(); for (const l of levels) f().scene.remove(l.facets, l.lines); },
    } as Shot;
  })(),
  cat: (() => {
    let body: any, shell: MeshData, tool: MeshData;
    const f = film;
    const open = (t: number) => mixed(40, 1.5, f().ease(0.4, 2.7, t));
    return {
      seconds: 4.2,
      async init() {
        const model = await f().model('concrete_cat_statue');
        shell = clean((await f().engine.call('hollow', { mesh: model.mesh, thickness: 3.2 })).value);
        body = new (f() as any).Body(model, f().raw(0xa9a29a)).set(shell);
        tool = await box([0, -150, -50], [200, 150, 200]);
      },
      async frame(t, n, shutter) {
        const { value } = await f().engine.call('boolean', { mesh: shell, tool, operation: 'difference', matrix: place(1, [open(t), 0, 0]) });
        body.set(clean(value));
        await f().expose(t, n, shutter, (s: number) => ({ ...word, eye: [mixed(130, 185, s / 4.2), mixed(-190, -120, s / 4.2), mixed(64, 70, s / 4.2)], look: [0, 0, 49], fov: 30, lens: 1.4, focus: [2, 0, 50], key: 0.9, keyAt: [240, -160, 200], rimAt: [-60, 170, 40], env: 0.3, orb: { at: [-3, mixed(4, -2, s / 4.2), mixed(24, 44, f().ease(0.6, 3.6, s))], r: 5, power: 1, light: 520 } }));
      },
      end() { body.end(); },
    } as Shot;
  })(),
  shark: (() => {
    let body: any, mesh: MeshData, group: any;
    const f = film;
    const front = (t: number) => mixed(-54, 54, f().ease(0.3, 2.7, t));
    const shark = (s: number) => ({ ...word, eye: [mixed(-90, 30, s / 3.8), -215, mixed(70, 52, s / 3.8)], look: [0, 0, 29], fov: 27, tall: 1.75, lens: 1.4, focus: [0, -8, 30], key: 2.2, rimAt: [150, 140, 40], env: 0.8, orb: { at: [front(s) + 4, -34, 44], r: 5, power: 1, light: 1100 } });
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
          // The outline as the camera sees it, always closed: between a face turned to it and one turned away.
          const p = value.positions, ix = value.indices, eye = shark(t).eye, sides = new Map<string, { front: boolean; a: number; b: number }>(), outline: number[] = [];
          const P = (v: number) => [p[v * 3], p[v * 3 + 1], p[v * 3 + 2]];
          let out = 0;
          for (let i = 0; i < ix.length; i += 3) {
            const [a, b, c] = [P(ix[i]), P(ix[i + 1]), P(ix[i + 2])];
            const [u, w] = [b.map((v, k) => v - a[k]), c.map((v, k) => v - a[k])];
            const nor = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...nor) || 1;
            const side = (q: ArrayLike<number>, o = 0) => ((q[o] - a[0]) * nor[0] + (q[o + 1] - a[1]) * nor[1] + (q[o + 2] - a[2]) * nor[2]) / l;
            if (l > 1e-3) for (const v of ids) out = Math.max(out, side(mesh.positions, v * 3));
            for (const [x, y] of [[ix[i], ix[i + 1]], [ix[i + 1], ix[i + 2]], [ix[i + 2], ix[i]]]) {
              const k = x < y ? `${x},${y}` : `${y},${x}`, front = side(eye) > 0, other = sides.get(k);
              if (!other) sides.set(k, { front, a: x, b: y });
              else if (other.front !== front) outline.push(...P(x), ...P(y));
            }
          }
          (window as any).outside = out;
          if (out > 0.01) throw new Error(`shark: ${out} outside of the shell`);
          group.add((f() as any).strokes(Float32Array.from(outline), 3, [0.95, 0.17, 0.005]));
        }
        await f().expose(t, n, shutter, shark);
      },
      end() { body.end(); f().scene.remove(group); },
    } as Shot;
  })(),
  more: {
    seconds: 4.2,
    async init() {},
    async frame(t, n, shutter) {
      await film().expose(t, n, shutter, (s: number) => ({ ...word, eye: [0, -200, 50], look: [0, 0, 50], fov: 32, lens: 1, key: 1, env: 0.3, orb: { at: at(s, [[0, [-170, 40, innerWidth < innerHeight ? -74 : 18]], [4.2, [170, 40, innerWidth < innerHeight ? -74 : 18]]]), r: 6, power: 1, light: 900 } }));
    },
    end() {},
  },
  lamp: (() => {
    let body: any;
    const f = film;
    // The lamp stands deep below the picture: only its head shows, with the light at this height.
    const DOWN = 200, inside = [0, 0, 53.5];
    // The ball gets small, slips in through a pane and becomes the light.
    const way: [number, V][] = [[0, [-112, -80, 92, 7]], [1.2, [-52, -66, 68, 5]], [2, [-20, -36, 57, 3.4]], [2.6, [-4, -11, 54, 2.8]], [3.2, [...inside, 4.2]], [9, [...inside, 4.2]]];
    return {
      seconds: 6.5,
      async init() {
        const model = await f().model('street_lamp_01', { size: 300, parts: [0] });
        (model.skin as any).side = f().T.DoubleSide;
        body = new (f() as any).Body(model, f().raw(0x3a3632)).set(model.mesh);
        body.group.position.z = -DOWN;
        (f() as any).floor.visible = false;
      },
      async frame(t: number, n: number, shutter: number) {
        const tall = innerWidth < innerHeight;
        const e = (s: number) => f().ease(0, 5, s);
        await f().expose(t, n, shutter, (s: number) => {
          const [x, y, z, r] = at(s, way);
          const lit = f().ease(2.5, 3.6, s);
          const night = f().ease(1.7, 3.3, s);
          return { eye: [mixed(-80, -40, e(s)), mixed(-160, -205, e(s)), mixed(30, 40, e(s))], look: tall ? [mixed(-10, -40, e(s)), 0, mixed(40, 37, e(s))] : [mixed(0, 38, e(s)), 0, mixed(56, 52, e(s))], fov: 30, tall: 1.45, lift: 0, night, lens: 1.1, focus: [0, -8, 54], key: mixed(1.2, 0.8, night), keyAt: [-160, -120, 240], rim: mixed(1.8, 3, night), rimAt: [120, 150, 60], fill: 0.05, env: mixed(0.5, 0.25, night), orb: { at: [x, y, z], r, power: mixed(1, 1.7, night), light: mixed(500, 2600, lit) } };
        });
      },
      end() { body.end(); (f() as any).floor.visible = true; },
    } as Shot;
  })(),
};
function mixed(a: number, b: number, t: number) { const x = Math.min(1, Math.max(0, t)); return a + (b - a) * x; }
