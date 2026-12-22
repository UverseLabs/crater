// The live models: one procedural part per feature family, all generated
// here (no external or copyrighted meshes). Every model is a closed,
// outward-wound triangle mesh centred at the origin with a longest extent of
// 2, the plates' model space, and small enough to recompute every frame.
import { Builder, cappedGrid, extrude, fit, icosphere, lathe, mapPositions, periodicGrid, rotate, waves, type Model, type V2, type V3 } from './geometry';

const TAU = Math.PI * 2;

function circle(cx: number, cy: number, r: number, n: number): V2[] {
  return Array.from({ length: n }, (_, i): V2 => [cx + Math.cos((i / n) * TAU) * r, cy + Math.sin((i / n) * TAU) * r]);
}

/** A spur gear: involute-like teeth, a bore and five lightening holes. */
export function gear(teeth = 14): Model {
  const outer: V2[] = [];
  const root = 0.8;
  const tip = 1;
  for (let k = 0; k < teeth; k++) {
    const a = (k / teeth) * TAU;
    const w = TAU / teeth;
    // Root arc, flank up, tip land, flank down.
    for (const [f, r] of [
      [0.0, root],
      [0.12, root],
      [0.24, root],
      [0.34, tip * 0.97],
      [0.4, tip],
      [0.56, tip],
      [0.62, tip * 0.97],
      [0.72, root],
      [0.86, root],
    ] as V2[]) {
      outer.push([Math.cos(a + f * w) * r, Math.sin(a + f * w) * r]);
    }
  }
  const holes = [circle(0, 0, 0.22, 40), ...Array.from({ length: 5 }, (_, k) => circle(Math.cos((k / 5) * TAU) * 0.52, Math.sin((k / 5) * TAU) * 0.52, 0.11, 24))];
  return fit(rotate(extrude(outer, holes, 0.36), -0.5, 0.35));
}

/** A flanged mounting bracket: rounded plate, slots and holes, extruded. */
export function bracket(): Model {
  const outer: V2[] = [];
  const corner = (cx: number, cy: number, a0: number) => {
    for (let i = 0; i <= 8; i++) {
      const a = a0 + (i / 8) * (Math.PI / 2);
      outer.push([cx + Math.cos(a) * 0.3, cy + Math.sin(a) * 0.3]);
    }
  };
  corner(0.9, 0.4, 0);
  corner(-0.9, 0.4, Math.PI / 2);
  // A waisted lower edge.
  corner(-0.9, -0.4, Math.PI);
  for (let i = 1; i < 12; i++) {
    const x = -0.9 + (i / 12) * 1.8;
    outer.push([x, -0.7 + 0.22 * Math.sin((i / 12) * Math.PI)]);
  }
  corner(0.9, -0.4, (3 * Math.PI) / 2);
  const slot = (cx: number): V2[] => {
    const s: V2[] = [];
    for (let i = 0; i <= 10; i++) s.push([cx + 0.1 * Math.cos(-Math.PI / 2 + (i / 10) * Math.PI), 0.25 + 0.1 * Math.sin(-Math.PI / 2 + (i / 10) * Math.PI)]);
    for (let i = 0; i <= 10; i++) s.push([cx - 0.1 * Math.cos(-Math.PI / 2 + (i / 10) * Math.PI), -0.15 - 0.1 * Math.sin(-Math.PI / 2 + (i / 10) * Math.PI)]);
    return s;
  };
  return fit(rotate(extrude(outer, [circle(-0.85, 0.35, 0.13, 28), circle(0.85, 0.35, 0.13, 28), circle(0, 0.1, 0.24, 36), slot(-0.5), slot(0.5)], 0.32), -0.55, 0.3));
}

/** A (p, q) torus knot tube. */
export function torusKnot(p = 2, q = 3, segments = 220, sides = 20, tube = 0.17): Model {
  const curve = (t: number): V3 => {
    const r = 0.62 + 0.28 * Math.cos(q * t);
    return [r * Math.cos(p * t), 0.32 * Math.sin(q * t), r * Math.sin(p * t)];
  };
  const rings: V3[][] = [];
  for (let j = 0; j < segments; j++) {
    const t = (j / segments) * TAU;
    const c = curve(t);
    const n = curve(t + 1e-3);
    const tan = [n[0] - c[0], n[1] - c[1], n[2] - c[2]];
    const tl = Math.hypot(...tan);
    const T = tan.map((v) => v / tl);
    // A frame from the radial direction (no twist flips for this knot).
    const rad = [c[0], 0, c[2]];
    let N = [rad[0] - T[0] * (rad[0] * T[0] + rad[2] * T[2]), -T[1] * (rad[0] * T[0] + rad[2] * T[2]), rad[2] - T[2] * (rad[0] * T[0] + rad[2] * T[2])];
    const nl = Math.hypot(...N);
    N = N.map((v) => v / nl);
    const B = [T[1] * N[2] - T[2] * N[1], T[2] * N[0] - T[0] * N[2], T[0] * N[1] - T[1] * N[0]];
    const ring: V3[] = [];
    for (let i = 0; i < sides; i++) {
      const a = (i / sides) * TAU;
      const ca = Math.cos(a) * tube;
      const sa = Math.sin(a) * tube;
      ring.push([c[0] + N[0] * ca + B[0] * sa, c[1] + N[1] * ca + B[1] * sa, c[2] + N[2] * ca + B[2] * sa]);
    }
    rings.push(ring);
  }
  return fit(rotate(orientOutward(periodicGrid(rings)), 0.5, 0));
}

/** A smooth organic pebble-blob. */
export function blob(seed = 4): Model {
  const n = waves(seed, 2);
  return fit(mapPositions(icosphere(4), (x, y, z) => {
    const s = 1 + 0.32 * n(x, y, z);
    return [x * s * 1.15, y * s * 0.9, z * s];
  }));
}

/** A weathered rock: a flattened sphere with three octaves of relief. */
export function rock(seed = 9): Model {
  const n = waves(seed, 4);
  return fit(mapPositions(icosphere(4), (x, y, z) => {
    const s = 1 + 0.22 * n(x * 1.3, y * 1.3, z * 1.3);
    return [x * s * 1.2, y * s * 0.72, z * s];
  }));
}

/** A twisted turbine blade: a cambered aerofoil lofted along its span. */
export function blade(): Model {
  const around = 56;
  const span = 40;
  const rings: V3[][] = [];
  const section = (u: number): V2[] => {
    const chord = 0.62 - 0.22 * u;
    const thick = 0.12 - 0.05 * u;
    const camber = 0.08;
    const pts: V2[] = [];
    for (let i = 0; i < around; i++) {
      const s = (i / around) * TAU;
      const x = (1 - Math.cos(s)) / 2; // 0..1 along the chord, both sides
      const upper = s < Math.PI ? 1 : -1;
      const t = 5 * thick * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4);
      const c = camber * 4 * x * (1 - x);
      pts.push([(x - 0.4) * chord, c + upper * t * chord * 2.4]);
    }
    return pts;
  };
  for (let j = 0; j < span; j++) {
    const u = j / (span - 1);
    const y = -1 + 2 * u;
    const twist = -0.2 + 0.95 * u;
    const ring = section(u).map(([x, z]): V3 => [x * Math.cos(twist) - z * Math.sin(twist), y, x * Math.sin(twist) + z * Math.cos(twist)]);
    rings.push(ring);
  }
  const mid = (ring: V3[]): V3 => [ring.reduce((s, v) => s + v[0], 0) / ring.length, ring[0][1], ring.reduce((s, v) => s + v[2], 0) / ring.length];
  return fit(rotate(orientOutward(cappedGrid(rings, mid(rings[0]), mid(rings[span - 1]))), 0.15, 0.6));
}

/** A double-walled vase turned on a lathe, with a foot and a lip. */
export function vase(): Model {
  const outside: V2[] = [];
  for (let i = 0; i <= 40; i++) {
    const y = -1 + (i / 40) * 2;
    const r = 0.34 + 0.3 * Math.sin((i / 40) * Math.PI * 0.95 + 0.25) - 0.12 * Math.max(0, (i - 30) / 10);
    outside.push([r, y]);
  }
  const inside: V2[] = outside
    .slice(4)
    .reverse()
    .map(([r, y]) => [Math.max(0.05, r - 0.05), y]);
  const profile: V2[] = [[0, -1], [0.3, -1], ...outside.slice(1), [outside[40][0] - 0.025, 1.02], ...inside, [0, inside[inside.length - 1][1]]];
  return fit(rotate(orientOutward(lathe(profile, 72)), 0.25, 0));
}

/** A fluted column fragment with a jagged, broken top. */
export function column(): Model {
  const top = waves(17, 3);
  const profile: V2[] = [[0, -1], [0.62, -1], [0.62, -0.9], [0.5, -0.86], [0.5, -0.8]];
  for (let i = 0; i <= 20; i++) profile.push([0.42 - 0.04 * (i / 20), -0.78 + (i / 20) * 1.6]);
  profile.push([0, 0.86]);
  const shaftStart = 5;
  const last = profile.length - 2;
  return fit(rotate(orientOutward(lathe(profile, 96, (r, y, th, j) => {
    const fluted = j >= shaftStart ? r * (1 - 0.035 * Math.max(0, Math.cos(th * 18))) : r;
    const broken = j === last ? y + 0.18 * top(Math.cos(th), 0, Math.sin(th)) : y;
    return [fluted, broken];
  })), 0.2, 0.4));
}

/** Four interlocked chain links: four separate components. */
export function chain(): Model {
  const b = new Builder();
  const link = (cx: number, upright: boolean): Model => {
    const rings: V3[][] = [];
    const segs = 64;
    const sides = 14;
    for (let j = 0; j < segs; j++) {
      const t = (j / segs) * TAU;
      // A stadium-shaped centre line.
      const cxl = Math.cos(t) * 0.42;
      const cyl = Math.sin(t) * 0.26;
      const ring: V3[] = [];
      const tx = -Math.sin(t) * 0.42;
      const ty = Math.cos(t) * 0.26;
      const tl = Math.hypot(tx, ty);
      const nx = ty / tl;
      const ny = -tx / tl;
      for (let i = 0; i < sides; i++) {
        const a = (i / sides) * TAU;
        const px = cxl + nx * Math.cos(a) * 0.08;
        const py = cyl + ny * Math.cos(a) * 0.08;
        const pz = Math.sin(a) * 0.08;
        ring.push(upright ? [cx + px, pz, py] : [cx + px, py, pz]);
      }
      rings.push(ring);
    }
    return orientOutward(periodicGrid(rings));
  };
  for (let k = 0; k < 4; k++) b.add(link(-0.99 + k * 0.66, k % 2 === 1));
  return fit(rotate(b.done(), 0.35, 0.25));
}

/** A low geodesic dome on a drum: icosphere rings for k-ring adjacency. */
export function dome(): Model {
  return fit(mapPositions(icosphere(3), (x, y, z) => [x, y > 0 ? y * 0.85 : y * 0.55, z]));
}

/** A coiled seashell: a tube whose radius grows along a logarithmic spiral. */
export function shell(): Model {
  const segs = 260;
  const sides = 28;
  const rings: V3[][] = [];
  const turns = 2.6;
  for (let j = 0; j < segs; j++) {
    const u = j / (segs - 1);
    const a = u * turns * TAU;
    const g = Math.exp(0.21 * a) * 0.05;
    const c: V3 = [Math.cos(a) * g * 1.6, -0.55 + u * 0.9 + g * 0.15, Math.sin(a) * g * 1.6];
    const r = g * 0.78;
    // Ring in the plane of the radial direction and the axis.
    const rx = Math.cos(a);
    const rz = Math.sin(a);
    const ring: V3[] = [];
    for (let i = 0; i < sides; i++) {
      const b = (i / sides) * TAU;
      const ribs = 1 + 0.05 * Math.cos(b * 2) + 0.04 * Math.sin(a * 9);
      ring.push([c[0] + rx * Math.cos(b) * r * ribs, c[1] + Math.sin(b) * r * ribs, c[2] + rz * Math.cos(b) * r * ribs]);
    }
    rings.push(ring);
  }
  const first = rings[0].reduce((m, v) => [m[0] + v[0] / sides, m[1] + v[1] / sides, m[2] + v[2] / sides] as V3, [0, 0, 0] as V3);
  const last = rings[segs - 1].reduce((m, v) => [m[0] + v[0] / sides, m[1] + v[1] / sides, m[2] + v[2] / sides] as V3, [0, 0, 0] as V3);
  return fit(rotate(orientOutward(cappedGrid(rings, first, last)), 0.5, 0.3));
}

/** A turned chess pawn. */
export function pawn(): Model {
  const p: V2[] = [[0, -1]];
  const add = (r: number, y: number) => p.push([r, y]);
  add(0.62, -1); add(0.64, -0.94); add(0.62, -0.88); add(0.5, -0.84); add(0.52, -0.78); add(0.4, -0.74);
  for (let i = 0; i <= 12; i++) {
    const t = i / 12;
    add(0.34 - 0.18 * t + 0.03 * Math.sin(t * Math.PI), -0.7 + t * 0.9);
  }
  add(0.36, 0.22); add(0.38, 0.27); add(0.2, 0.31);
  for (let i = 1; i < 16; i++) {
    const a = -Math.PI / 2 + 0.35 + (i / 16) * (Math.PI - 0.35);
    add(Math.cos(a) * 0.36, 0.62 + Math.sin(a) * 0.36);
  }
  p.push([0, 0.98]);
  return fit(rotate(orientOutward(lathe(p, 80)), 0.3, 0));
}

/** A coil spring with rounded ends. */
export function spring(): Model {
  const segs = 360;
  const sides = 16;
  const coils = 5;
  const rings: V3[][] = [];
  const centre = (u: number): V3 => {
    const a = u * coils * TAU;
    return [Math.cos(a) * 0.55, -1 + 2 * u, Math.sin(a) * 0.55];
  };
  for (let j = 0; j < segs; j++) {
    const u = j / (segs - 1);
    const c = centre(u);
    const n = centre(Math.min(1, u + 1e-3));
    const pr = centre(Math.max(0, u - 1e-3));
    const T = [n[0] - pr[0], n[1] - pr[1], n[2] - pr[2]];
    const tl = Math.hypot(...T);
    const t = T.map((v) => v / tl);
    const radial = [c[0], 0, c[2]];
    const rl = Math.hypot(...radial);
    const N = radial.map((v) => v / rl);
    const B = [t[1] * N[2] - t[2] * N[1], t[2] * N[0] - t[0] * N[2], t[0] * N[1] - t[1] * N[0]];
    const ring: V3[] = [];
    for (let i = 0; i < sides; i++) {
      const b = (i / sides) * TAU;
      ring.push([c[0] + (N[0] * Math.cos(b) + B[0] * Math.sin(b)) * 0.1, c[1] + (N[1] * Math.cos(b) + B[1] * Math.sin(b)) * 0.1, c[2] + (N[2] * Math.cos(b) + B[2] * Math.sin(b)) * 0.1]);
    }
    rings.push(ring);
  }
  return fit(rotate(orientOutward(cappedGrid(rings, centre(0), centre(1))), 0.2, 0));
}

/** A slab of terrain: ridged hills on top, flat base and walls. */
export function terrain(): Model {
  const n = 64;
  const h = waves(23, 4);
  const b = new Builder();
  const top: number[] = [];
  const bottom: number[] = [];
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const x = -1 + (2 * i) / n;
      const z = -1 + (2 * j) / n;
      const ridge = 1 - Math.abs(h(x * 1.4, 0.3, z * 1.4));
      top.push(b.vertex(x, 0.1 + 0.45 * ridge * ridge - 0.25, z));
    }
  }
  // Bottom: only the border ring plus one centre vertex (a flat fan).
  const ring: number[] = [];
  const border: [number, number][] = [];
  for (let i = 0; i < n; i++) border.push([i, 0]);
  for (let j = 0; j < n; j++) border.push([n, j]);
  for (let i = n; i > 0; i--) border.push([i, n]);
  for (let j = n; j > 0; j--) border.push([0, j]);
  for (const [i, j] of border) ring.push(b.vertex(-1 + (2 * i) / n, -0.45, -1 + (2 * j) / n));
  const centre = b.vertex(0, -0.45, 0);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = top[j * (n + 1) + i];
      const c = top[j * (n + 1) + i + 1];
      const d = top[(j + 1) * (n + 1) + i + 1];
      const e = top[(j + 1) * (n + 1) + i];
      b.quad(a, e, d, c);
    }
  }
  border.forEach(([i, j], k) => {
    const [i2, j2] = border[(k + 1) % border.length];
    b.quad(top[j * (n + 1) + i], top[j2 * (n + 1) + i2], ring[(k + 1) % ring.length], ring[k]);
    b.tri(centre, ring[k], ring[(k + 1) % ring.length]);
  });
  bottom.length = 0;
  return fit(rotate(orientOutward(b.done()), 0.45, 0.4));
}

/** A hex nut: a chamfer-free hexagon with a bore. */
export function nut(): Model {
  const hex: V2[] = Array.from({ length: 6 }, (_, k): V2 => [Math.cos((k / 6) * TAU + Math.PI / 6), Math.sin((k / 6) * TAU + Math.PI / 6)]);
  // Densify the flats so the walls are not single slivers.
  const outer: V2[] = [];
  hex.forEach((v, k) => {
    const w = hex[(k + 1) % 6];
    for (let i = 0; i < 8; i++) outer.push([v[0] + ((w[0] - v[0]) * i) / 8, v[1] + ((w[1] - v[1]) * i) / 8]);
  });
  return fit(rotate(extrude(outer, [circle(0, 0, 0.5, 48)], 0.8), -0.75, 0.4));
}

/**
 * A turned control knob with chamfers, a groove, a ridge and fillets of
 * mixed sizes, so its edges fold by many different angles (12° to 90°): a
 * crease sweep picks them up a few rings at a time.
 */
export function knob(): Model {
  const p: V2[] = [[0, -1]];
  let heading = 0;
  // Turtle over the profile: turn by `deg` (positive turns towards +y and
  // then inwards), then walk `len`.
  const step = (deg: number, len: number) => {
    heading += (deg * Math.PI) / 180;
    const [r, y] = p[p.length - 1];
    p.push([r + Math.cos(heading) * len, y + Math.sin(heading) * len]);
  };
  step(0, 0.62); // the flat base
  step(60, 0.06); // a 60° bevel, then 30° up the wall
  step(30, 0.22);
  step(45, 0.08); // a 45° chamfer in, then back up
  step(-45, 0.1);
  step(90, 0.07); // a square groove
  step(-90, 0.1);
  step(-90, 0.05);
  for (let k = 0; k < 6; k++) step(15, 0.03); // a soft shoulder fillet, 6 × 15°
  step(0, 0.12);
  step(20, 0.22); // the taper, 20°
  step(-35, 0.05); // a sharp ridge: 35°, 70°, 35°
  step(70, 0.05);
  step(-35, 0.2);
  step(12, 0.08); // a crown of growing folds: 12°, 18°, 25°, 15°
  step(18, 0.08);
  step(25, 0.08);
  step(15, 0.0);
  p.pop();
  p.push([0, p[p.length - 1][1]]); // the flat top, to the pole
  return fit(rotate(orientOutward(lathe(p, 48)), 0.45, 0.3));
}

/** A cast bell, double-walled, turned on a lathe. */
export function bell(): Model {
  const out: V2[] = [];
  for (let i = 0; i <= 30; i++) {
    const t = i / 30;
    out.push([0.18 + 0.62 * t ** 2.2 + 0.08 * Math.sin(t * Math.PI), 0.8 - 1.7 * t]);
  }
  const lip: V2[] = [[out[30][0] + 0.06, -0.92], [out[30][0] + 0.02, -0.98], [out[30][0] - 0.07, -0.96]];
  const inside: V2[] = out
    .slice(3)
    .reverse()
    .map(([r, y]) => [Math.max(0.05, r - 0.08), y + 0.02]);
  const profile: V2[] = [[0, 1], ...[[0.12, 1], [0.15, 0.9]] as V2[], ...out, ...lip, ...inside, [0, inside[inside.length - 1][1]]];
  // The profile runs top to bottom; flip to bottom-up for the lathe.
  const flipped = profile.map(([r, y]) => [r, -y] as V2);
  return fit(rotate(orientOutward(lathe(flipped, 72)), 3.3, 0));
}

/** Flips the winding if the signed volume is negative. */
export function orientOutward(m: Model): Model {
  const p = m.positions;
  const t = m.indices;
  let v = 0;
  for (let k = 0; k < t.length; k += 3) {
    const a = t[k] * 3;
    const b = t[k + 1] * 3;
    const c = t[k + 2] * 3;
    v += p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c]);
  }
  if (v >= 0) return m;
  const flipped = new Uint32Array(t.length);
  for (let k = 0; k < t.length; k += 3) {
    flipped[k] = t[k];
    flipped[k + 1] = t[k + 2];
    flipped[k + 2] = t[k + 1];
  }
  return { positions: p, indices: flipped };
}

export const MODELS: Record<string, () => Model> = {
  gear: () => gear(),
  bracket: () => bracket(),
  knot: () => torusKnot(),
  blob: () => blob(),
  rock: () => rock(),
  blade: () => blade(),
  vase: () => vase(),
  column: () => column(),
  chain: () => chain(),
  dome: () => dome(),
  shell: () => shell(),
  pawn: () => pawn(),
  spring: () => spring(),
  terrain: () => terrain(),
  nut: () => nut(),
  bell: () => bell(),
  knob: () => knob(),
};
