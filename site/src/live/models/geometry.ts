// Small procedural-geometry kit for the live models: closed, indexed,
// consistently wound triangle meshes (outward normals), built in plain
// arrays so they can go straight to Crater.
import { ShapeUtils, Vector2 } from 'three';

export interface Model {
  positions: Float32Array;
  indices: Uint32Array;
}

export type V2 = [number, number];
export type V3 = [number, number, number];

/** Accumulates vertices and triangles. */
export class Builder {
  p: number[] = [];
  t: number[] = [];
  vertex(x: number, y: number, z: number): number {
    this.p.push(x, y, z);
    return this.p.length / 3 - 1;
  }
  tri(a: number, b: number, c: number) {
    this.t.push(a, b, c);
  }
  /** Quad a-b-c-d, counter-clockwise seen from outside. */
  quad(a: number, b: number, c: number, d: number) {
    this.t.push(a, b, c, a, c, d);
  }
  /** Appends another model's triangles (a separate component). */
  add(m: Model) {
    const base = this.p.length / 3;
    for (const v of m.positions) this.p.push(v);
    for (const i of m.indices) this.t.push(i + base);
  }
  done(): Model {
    return { positions: new Float32Array(this.p), indices: new Uint32Array(this.t) };
  }
}

/**
 * A closed tube of rings: `rings[j][i]`, periodic in both i (around) and j
 * (along), as for a torus or a knot. Rings must run counter-clockwise seen
 * along the direction of increasing j.
 */
export function periodicGrid(rings: V3[][]): Model {
  const b = new Builder();
  const n = rings[0].length;
  const m = rings.length;
  for (const ring of rings) for (const v of ring) b.vertex(...v);
  for (let j = 0; j < m; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * n + i;
      const bb = j * n + ((i + 1) % n);
      const c = ((j + 1) % m) * n + ((i + 1) % n);
      const d = ((j + 1) % m) * n + i;
      b.quad(a, d, c, bb);
    }
  }
  return b.done();
}

/**
 * A closed tube of rings open at both ends, each end closed by a fan to one
 * pole: `rings[j][i]`, periodic in i only.
 */
export function cappedGrid(rings: V3[][], bottom: V3, top: V3): Model {
  const b = new Builder();
  const n = rings[0].length;
  const m = rings.length;
  for (const ring of rings) for (const v of ring) b.vertex(...v);
  for (let j = 0; j + 1 < m; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * n + i;
      const bb = j * n + ((i + 1) % n);
      const c = (j + 1) * n + ((i + 1) % n);
      const d = (j + 1) * n + i;
      b.quad(a, bb, c, d);
    }
  }
  const lo = b.vertex(...bottom);
  const hi = b.vertex(...top);
  for (let i = 0; i < n; i++) {
    b.tri(lo, (i + 1) % n, i);
    b.tri(hi, (m - 1) * n + i, (m - 1) * n + ((i + 1) % n));
  }
  return b.done();
}

/**
 * A surface of revolution about y. `profile` runs from the bottom pole up to
 * the top pole as [radius, y]; the first and last radii are the poles (0).
 * `radius(r, theta, j)` may modulate each ring (flutes, breaks).
 */
export function lathe(profile: V2[], segments: number, warp?: (r: number, y: number, theta: number, j: number) => V2): Model {
  const rings: V3[][] = [];
  for (let j = 1; j + 1 < profile.length; j++) {
    const ring: V3[] = [];
    for (let i = 0; i < segments; i++) {
      const th = (i / segments) * Math.PI * 2;
      const [r, y] = warp ? warp(profile[j][0], profile[j][1], th, j) : profile[j];
      ring.push([Math.cos(th) * r, y, -Math.sin(th) * r]);
    }
    rings.push(ring);
  }
  return cappedGrid(rings, [0, profile[0][1], 0], [0, profile[profile.length - 1][1], 0]);
}

/** A planar shape with holes, extruded along z from -depth/2 to depth/2. */
export function extrude(outer: V2[], holes: V2[][], depth: number): Model {
  const ccw = (loop: V2[]) => (ShapeUtils.isClockWise(loop.map(([x, y]) => new Vector2(x, y))) ? [...loop].reverse() : loop);
  const cw = (loop: V2[]) => [...ccw(loop)].reverse();
  const o = ccw(outer);
  const hs = holes.map(cw);
  const b = new Builder();
  const loops = [o, ...hs];
  const bottom: number[][] = [];
  const top: number[][] = [];
  for (const loop of loops) {
    bottom.push(loop.map(([x, y]) => b.vertex(x, y, -depth / 2)));
    top.push(loop.map(([x, y]) => b.vertex(x, y, depth / 2)));
  }
  // Walls: outward for the outer loop (counter-clockwise), into each hole
  // (clockwise), which is outward from the solid in both cases.
  loops.forEach((loop, k) => {
    const n = loop.length;
    for (let i = 0; i < n; i++) b.quad(bottom[k][i], bottom[k][(i + 1) % n], top[k][(i + 1) % n], top[k][i]);
  });
  const flatTop = top.flat();
  const flatBottom = bottom.flat();
  const faces = ShapeUtils.triangulateShape(
    o.map(([x, y]) => new Vector2(x, y)),
    hs.map((h) => h.map(([x, y]) => new Vector2(x, y))),
  );
  for (const [a, c, d] of faces) {
    b.tri(flatTop[a], flatTop[c], flatTop[d]);
    b.tri(flatBottom[a], flatBottom[d], flatBottom[c]);
  }
  return b.done();
}

/** Subdivided icosahedron on the unit sphere (shared vertices). */
export function icosphere(levels: number): Model {
  const t = (1 + Math.sqrt(5)) / 2;
  let p: V3[] = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
    [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  let f = [
    0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
    3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
  ];
  const norm = (v: V3): V3 => {
    const l = Math.hypot(...v);
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  p = p.map(norm);
  for (let level = 0; level < levels; level++) {
    const mid = new Map<string, number>();
    const at = (a: number, c: number) => {
      const key = a < c ? `${a},${c}` : `${c},${a}`;
      let i = mid.get(key);
      if (i === undefined) {
        i = p.length;
        p.push(norm([(p[a][0] + p[c][0]) / 2, (p[a][1] + p[c][1]) / 2, (p[a][2] + p[c][2]) / 2]));
        mid.set(key, i);
      }
      return i;
    };
    const next: number[] = [];
    for (let k = 0; k < f.length; k += 3) {
      const [a, b2, c] = [f[k], f[k + 1], f[k + 2]];
      const ab = at(a, b2);
      const bc = at(b2, c);
      const ca = at(c, a);
      next.push(a, ab, ca, b2, bc, ab, c, ca, bc, ab, bc, ca);
    }
    f = next;
  }
  return { positions: new Float32Array(p.flat()), indices: new Uint32Array(f) };
}

/** Moves every vertex of a model: `fn(x, y, z) -> [x, y, z]`. */
export function mapPositions(m: Model, fn: (x: number, y: number, z: number) => V3): Model {
  const out = new Float32Array(m.positions.length);
  for (let i = 0; i < out.length; i += 3) out.set(fn(m.positions[i], m.positions[i + 1], m.positions[i + 2]), i);
  return { positions: out, indices: m.indices };
}

/** Centres a model and scales it so its longest box extent is `size`. */
export function fit(m: Model, size = 2): Model {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < m.positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], m.positions[i + k]);
      hi[k] = Math.max(hi[k], m.positions[i + k]);
    }
  }
  const s = size / Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  return mapPositions(m, (x, y, z) => [(x - c[0]) * s, (y - c[1]) * s, (z - c[2]) * s]);
}

/** Rotation about x then y, in radians. */
export function rotate(m: Model, rx: number, ry: number): Model {
  const [cx, sx, cy, sy] = [Math.cos(rx), Math.sin(rx), Math.cos(ry), Math.sin(ry)];
  return mapPositions(m, (x, y, z) => {
    const y1 = y * cx - z * sx;
    const z1 = y * sx + z * cx;
    return [x * cy + z1 * sy, y1, -x * sy + z1 * cy];
  });
}

/** Smooth, deterministic 3D value noise built from sines (no tables). */
export function waves(seed: number, octaves: number): (x: number, y: number, z: number) => number {
  const dirs: [number, number, number, number, number][] = [];
  let s = seed * 9301 + 49297;
  const rand = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
  for (let o = 0; o < octaves; o++) {
    for (let k = 0; k < 3; k++) {
      const u = rand() * 2 - 1;
      const a = rand() * Math.PI * 2;
      const r = Math.sqrt(1 - u * u);
      dirs.push([r * Math.cos(a), r * Math.sin(a), u, 1.6 * 2 ** o, rand() * Math.PI * 2]);
    }
  }
  return (x, y, z) => {
    let v = 0;
    for (const [dx, dy, dz, f, ph] of dirs) v += Math.sin((x * dx + y * dy + z * dz) * f + ph) / f;
    return v / 3;
  };
}

/** Area-weighted unit vertex normals of an indexed mesh. */
export function vertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const n = new Float32Array(positions.length);
  for (let f = 0; f < indices.length; f += 3) {
    const a = indices[f] * 3, b = indices[f + 1] * 3, c = indices[f + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [a, b, c]) {
      n[v] += nx;
      n[v + 1] += ny;
      n[v + 2] += nz;
    }
  }
  for (let v = 0; v < n.length; v += 3) {
    const l = Math.hypot(n[v], n[v + 1], n[v + 2]) || 1;
    n[v] /= l;
    n[v + 1] /= l;
    n[v + 2] /= l;
  }
  return n;
}
