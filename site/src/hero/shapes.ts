// The impactors' shapes: closed, consistently wound triangle meshes that the
// Boolean subtracts from the body, so each carves a crater of its own shape
// (a bowl, a square pit, a faceted pyramid, a ring trench, …). Every shape is
// made in a unit frame: centred near the origin, its bounding radius 1, and
// local −y pointing into the body, so spinning it about y never changes how
// deep it reaches.
//
// Each shape also has a signed distance (negative inside) in that frame. The
// page uses it to tell which impactor cut a triangle when a lane reports no
// provenance, for the bowls' normals (−∇d points into the cavity), and on the
// GPU lane, where the result never leaves the GPU, in the shader.

export const KINDS = ['sphere', 'cube', 'pyramid', 'tetra', 'octa', 'cylinder', 'prism', 'torus'] as const;
export type ShapeKind = (typeof KINDS)[number];

export interface UnitShape {
  kind: ShapeKind;
  code: number;
  positions: Float32Array;
  indices: Uint32Array;
  /** Smooth vertex normals (for the ghost's glass rim). */
  normals: Float32Array;
  /** How far the shape reaches below its centre (along −y). */
  down: number;
  /** Curved: its bowl takes smooth normals; else flat facets. */
  smooth: boolean;
}

// Curved shapes' parameters, after normalising to bounding radius 1.
const CYL_SCALE = 1 / Math.hypot(1, 0.4);
const CYL_R = 1 * CYL_SCALE;
const CYL_H = 0.4 * CYL_SCALE;
const TORUS_R = 0.75;
const TORUS_r = 0.25;

/** Convex polyhedra: vertices (before normalising) and triangles. */
const POLY: Partial<Record<ShapeKind, { v: number[][]; f: number[][] }>> = {
  cube: {
    v: [
      [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ],
    f: [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7], [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]],
  },
  // Square pyramid, apex down: a shallow pit with four facets.
  pyramid: {
    v: [[0, -0.3, 0], [-1, 0.15, -1], [1, 0.15, -1], [1, 0.15, 1], [-1, 0.15, 1]],
    f: [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 3, 2], [1, 4, 3]],
  },
  // Tetrahedron, a vertex down, flattened: a triangular, three-faceted pit.
  tetra: {
    v: [
      [0, -0.45, 0],
      [0.943, 0.15, 0],
      [-0.4715, 0.15, 0.8167],
      [-0.4715, 0.15, -0.8167],
    ],
    f: [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]],
  },
  // Octahedron, flattened: a four-faceted pit with a crisp cross.
  octa: {
    v: [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 0.5, 0], [0, -0.5, 0]],
    f: [[4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0], [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3]],
  },
  // Triangular prism lying on an edge: a straight V trench.
  prism: {
    v: [
      [-0.9, -0.3, 0], [-0.9, 0.2, 0.6], [-0.9, 0.2, -0.6],
      [0.9, -0.3, 0], [0.9, 0.2, 0.6], [0.9, 0.2, -0.6],
    ],
    f: [[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]],
  },
};

const cache = new Map<ShapeKind, UnitShape>();
/** Planes (nx, ny, nz, d) of the normalised convex shapes: d(p) = max(n·p − d). */
const planes = new Map<ShapeKind, number[]>();

function finish(kind: ShapeKind, pos: number[], idx: number[], smooth: boolean): UnitShape {
  // Normalise to bounding radius 1 about the origin.
  let bound = 0;
  for (let i = 0; i < pos.length; i += 3) bound = Math.max(bound, Math.hypot(pos[i], pos[i + 1], pos[i + 2]));
  for (let i = 0; i < pos.length; i++) pos[i] /= bound;
  // Outward winding.
  let volume = 0;
  for (let f = 0; f < idx.length; f += 3) {
    const a = idx[f] * 3, b = idx[f + 1] * 3, c = idx[f + 2] * 3;
    volume +=
      pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1]) -
      pos[a + 1] * (pos[b] * pos[c + 2] - pos[b + 2] * pos[c]) +
      pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c]);
  }
  if (volume < 0) for (let f = 0; f < idx.length; f += 3) [idx[f + 1], idx[f + 2]] = [idx[f + 2], idx[f + 1]];
  const normals = new Float32Array(pos.length);
  for (let f = 0; f < idx.length; f += 3) {
    const a = idx[f] * 3, b = idx[f + 1] * 3, c = idx[f + 2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const i of [a, b, c]) { normals[i] += nx; normals[i + 1] += ny; normals[i + 2] += nz; }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= l; normals[i + 1] /= l; normals[i + 2] /= l;
  }
  let down = 0;
  for (let i = 1; i < pos.length; i += 3) down = Math.max(down, -pos[i]);
  return { kind, code: KINDS.indexOf(kind), positions: Float32Array.from(pos), indices: Uint32Array.from(idx), normals, down, smooth };
}

function build(kind: ShapeKind): UnitShape {
  const poly = POLY[kind];
  if (poly) {
    const pos = poly.v.flat();
    const idx = poly.f.flat();
    const shape = finish(kind, pos, idx, false);
    // Face planes of the normalised hull (one per distinct face direction).
    const list: number[] = [];
    const p = shape.positions, ix = shape.indices;
    for (let f = 0; f < ix.length; f += 3) {
      const a = ix[f] * 3, b = ix[f + 1] * 3, c = ix[f + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const l = Math.hypot(nx, ny, nz);
      nx /= l; ny /= l; nz /= l;
      const d = nx * p[a] + ny * p[a + 1] + nz * p[a + 2];
      let seen = false;
      for (let i = 0; i < list.length; i += 4) if (Math.abs(list[i] * nx + list[i + 1] * ny + list[i + 2] * nz - 1) < 1e-6) seen = true;
      if (!seen) list.push(nx, ny, nz, d);
    }
    planes.set(kind, list);
    return shape;
  }
  const pos: number[] = [];
  const idx: number[] = [];
  if (kind === 'sphere') {
    const segs = 32, rings = 16;
    pos.push(0, 1, 0);
    for (let r = 1; r < rings; r++) {
      const th = (Math.PI * r) / rings;
      for (let s = 0; s < segs; s++) {
        const ph = (2 * Math.PI * s) / segs;
        pos.push(Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph));
      }
    }
    pos.push(0, -1, 0);
    const bottom = 1 + (rings - 1) * segs;
    const ring = (r: number, s: number) => 1 + (r - 1) * segs + (s % segs);
    for (let s = 0; s < segs; s++) idx.push(0, ring(1, s + 1), ring(1, s));
    for (let r = 1; r < rings - 1; r++)
      for (let s = 0; s < segs; s++) idx.push(ring(r, s), ring(r, s + 1), ring(r + 1, s + 1), ring(r, s), ring(r + 1, s + 1), ring(r + 1, s));
    for (let s = 0; s < segs; s++) idx.push(bottom, ring(rings - 1, s), ring(rings - 1, s + 1));
    return finish(kind, pos, idx, true);
  }
  if (kind === 'cylinder') {
    const segs = 48;
    pos.push(0, 0.4, 0, 0, -0.4, 0);
    for (let s = 0; s < segs; s++) {
      const a = (2 * Math.PI * s) / segs;
      pos.push(Math.cos(a), 0.4, Math.sin(a), Math.cos(a), -0.4, Math.sin(a));
    }
    const top = (s: number) => 2 + 2 * (s % segs), bot = (s: number) => 3 + 2 * (s % segs);
    for (let s = 0; s < segs; s++) {
      idx.push(0, top(s + 1), top(s));
      idx.push(1, bot(s), bot(s + 1));
      idx.push(top(s), top(s + 1), bot(s + 1), top(s), bot(s + 1), bot(s));
    }
    return finish(kind, pos, idx, true);
  }
  // Torus, lying flat: a ring trench.
  const segs = 48, sides = 16;
  for (let s = 0; s < segs; s++) {
    const a = (2 * Math.PI * s) / segs;
    for (let k = 0; k < sides; k++) {
      const b = (2 * Math.PI * k) / sides;
      const rr = TORUS_R + TORUS_r * Math.cos(b);
      pos.push(rr * Math.cos(a), TORUS_r * Math.sin(b), rr * Math.sin(a));
    }
  }
  const at = (s: number, k: number) => (s % segs) * sides + (k % sides);
  for (let s = 0; s < segs; s++)
    for (let k = 0; k < sides; k++) idx.push(at(s, k), at(s, k + 1), at(s + 1, k + 1), at(s, k), at(s + 1, k + 1), at(s + 1, k));
  return finish(kind, pos, idx, true);
}

export function unitShape(kind: ShapeKind): UnitShape {
  let shape = cache.get(kind);
  if (!shape) {
    shape = build(kind);
    cache.set(kind, shape);
  }
  return shape;
}

/** Signed distance to the unit shape, in its own frame. */
export function shapeDistance(kind: ShapeKind, x: number, y: number, z: number): number {
  switch (kind) {
    case 'sphere':
      return Math.hypot(x, y, z) - 1;
    case 'cylinder': {
      const dx = Math.hypot(x, z) - CYL_R, dy = Math.abs(y) - CYL_H;
      return Math.min(Math.max(dx, dy), 0) + Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
    }
    case 'torus':
      return Math.hypot(Math.hypot(x, z) - TORUS_R, y) - TORUS_r;
    default: {
      unitShape(kind);
      const list = planes.get(kind)!;
      let d = -Infinity;
      for (let i = 0; i < list.length; i += 4) d = Math.max(d, list[i] * x + list[i + 1] * y + list[i + 2] * z - list[i + 3]);
      return d;
    }
  }
}

/** Outward unit normal of the shape's surface near (x, y, z), its frame. */
export function shapeNormal(kind: ShapeKind, x: number, y: number, z: number): [number, number, number] {
  const e = 1e-3;
  const gx = shapeDistance(kind, x + e, y, z) - shapeDistance(kind, x - e, y, z);
  const gy = shapeDistance(kind, x, y + e, z) - shapeDistance(kind, x, y - e, z);
  const gz = shapeDistance(kind, x, y, z + e) - shapeDistance(kind, x, y, z - e);
  const l = Math.hypot(gx, gy, gz) || 1;
  return [gx / l, gy / l, gz / l];
}

/** WGSL: `shapeDistance(code, p)` for every kind, the same as above. */
export function shapeWgsl(): string {
  for (const kind of KINDS) unitShape(kind);
  const f = (v: number) => v.toFixed(7);
  const polyCases = KINDS.filter((k) => planes.has(k))
    .map((k) => {
      const list = planes.get(k)!;
      const terms: string[] = [];
      for (let i = 0; i < list.length; i += 4) terms.push(`dot(vec3f(${f(list[i])}, ${f(list[i + 1])}, ${f(list[i + 2])}), p) - ${f(list[i + 3])}`);
      const body = terms.slice(1).reduce((acc, t) => `max(${acc}, ${t})`, terms[0]);
      return `    case ${KINDS.indexOf(k)}u: { return ${body}; }`;
    })
    .join('\n');
  return /* wgsl */ `
fn shapeDistance(code: u32, p: vec3f) -> f32 {
  switch code {
    case 0u: { return length(p) - 1.0; }
    case 5u: {
      let d = vec2f(length(p.xz) - ${f(CYL_R)}, abs(p.y) - ${f(CYL_H)});
      return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
    }
    case 7u: { return length(vec2f(length(p.xz) - ${f(TORUS_R)}, p.y)) - ${f(TORUS_r)}; }
${polyCases}
    default: { return length(p) - 1.0; }
  }
}
`;
}
