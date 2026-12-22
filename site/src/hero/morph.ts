// The visitor's impactor: one continuous family of closed shapes, a tapered
// superellipsoid, so holding the pointer morphs it smoothly through sphere,
// rounded cube, cube, cylinder, square frustum and octahedron and back.
//
// In its unit frame (half-extent 1 on every axis, local −y into the body):
//
//   F(p) = (|x'|^(2/e2) + |z'|^(2/e2))^(e2/e1) + |y|^(2/e1),  F = 1 on the surface
//
// with x' = x / s(y), z' = z / s(y) and s(y) = 1 − taper·(1 − y)/2, so a taper
// narrows the shape toward its bottom. G = F^(e1/2) − 1 is zero on the surface,
// negative inside and grows about like the distance in shape radii; it serves
// as the shape's signed distance (classification, normals, the GPU shader).
//
// Meshes come from a fixed cube-sphere lattice whose directions are pushed
// out radially onto the surface (the shapes are star-shaped about the
// centre), so every morph state is closed, watertight and consistently wound,
// with the same topology; they are cached by the quantized morph state.
import { shapeDistance, KINDS } from './shapes';

export const MORPH_CODE = KINDS.length;
export type MorphParams = [number, number, number];

/** Key shapes along the morph: [e1, e2, taper]. */
const KEYS: MorphParams[] = [
  [1, 1, 0], // sphere
  [0.5, 0.5, 0], // rounded cube
  [0.2, 0.2, 0], // cube
  [0.2, 1, 0], // cylinder
  [0.25, 2, 0.75], // square frustum, narrow end down
  [2, 2, 0], // octahedron
];
export const MORPH_PERIOD = KEYS.length;
const STEP = 1 / 48;

const smooth = (t: number) => t * t * (3 - 2 * t);

/** The shape's parameters at morph position m (key-shape units, cyclic). */
export function morphParams(m: number): MorphParams {
  const p = ((m % MORPH_PERIOD) + MORPH_PERIOD) % MORPH_PERIOD;
  const i = Math.floor(p);
  const a = KEYS[i], b = KEYS[(i + 1) % MORPH_PERIOD];
  const t = smooth(p - i);
  // Exponents blend in log space, so the sharp shapes get as much time as
  // the round ones.
  const e = (u: number, v: number) => Math.exp(Math.log(u) + (Math.log(v) - Math.log(u)) * t);
  return [e(a[0], b[0]), e(a[1], b[1]), a[2] + (b[2] - a[2]) * t];
}

export function morphDistance(k: MorphParams, x: number, y: number, z: number): number {
  if (x * x + y * y + z * z > 9) return 1;
  const s = Math.max(0.05, 1 - (k[2] * (1 - Math.max(-1, Math.min(1, y)))) / 2);
  const xz = Math.pow(Math.max(1e-6, Math.abs(x / s)), 2 / k[1]) + Math.pow(Math.max(1e-6, Math.abs(z / s)), 2 / k[1]);
  const f = Math.pow(xz, k[1] / k[0]) + Math.pow(Math.max(1e-6, Math.abs(y)), 2 / k[0]);
  return Math.pow(f, k[0] / 2) - 1;
}

/** WGSL twin of morphDistance (k: e1, e2, taper). */
export function morphWgsl(): string {
  return /* wgsl */ `
fn morphDistance(p: vec3f, k: vec3f) -> f32 {
  if (dot(p, p) > 9.0) { return 1.0; }
  let s = max(0.05, 1.0 - k.z * (1.0 - clamp(p.y, -1.0, 1.0)) * 0.5);
  let xz = pow(max(1e-6, abs(p.x / s)), 2.0 / k.y) + pow(max(1e-6, abs(p.z / s)), 2.0 / k.y);
  let f = pow(xz, k.y / k.x) + pow(max(1e-6, abs(p.y)), 2.0 / k.x);
  return pow(f, k.x * 0.5) - 1.0;
}
fn toolDistance(code: u32, p: vec3f, k: vec3f) -> f32 {
  if (code == ${MORPH_CODE}u) { return morphDistance(p, k); }
  return shapeDistance(code, p);
}
`;
}

/** Signed distance of any impactor shape (by code) in its unit frame. */
export function toolDistance(code: number, k: MorphParams | undefined, x: number, y: number, z: number): number {
  return code === MORPH_CODE ? morphDistance(k!, x, y, z) : shapeDistance(KINDS[code], x, y, z);
}

/** Outward unit normal of any impactor shape near (x, y, z), its frame. */
export function toolNormal(code: number, k: MorphParams | undefined, x: number, y: number, z: number): [number, number, number] {
  const e = 1e-3;
  const d = (a: number, b: number, c: number) => toolDistance(code, k, a, b, c);
  const gx = d(x + e, y, z) - d(x - e, y, z);
  const gy = d(x, y + e, z) - d(x, y - e, z);
  const gz = d(x, y, z + e) - d(x, y, z - e);
  const l = Math.hypot(gx, gy, gz) || 1;
  return [gx / l, gy / l, gz / l];
}

export interface MorphMesh {
  /** Cache id: lattice divisions × 1000 + morph key. */
  id: number;
  params: MorphParams;
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  /** Farthest point from the centre (half-extents). */
  bound: number;
}

/** Lattice divisions per cube face edge (6·n²·2 triangles): the cursor's
 * tool, and the lighter one placed impactors keep. */
export const CURSOR_DIVISIONS = 8;
export const PLACED_DIVISIONS = 6;

// A lattice: directions on an equi-angular cube sphere, shared by every
// morph state with that many divisions.
const lattices = new Map<number, { dirs: Float32Array; indices: Uint32Array }>();
function lattice(n: number) {
  let found = lattices.get(n);
  if (found) return found;
  const dirs: number[] = [];
  const index = new Map<string, number>();
  const idx: number[] = [];
  const vertex = (i: number, j: number, k: number) => {
    const key = `${i},${j},${k}`;
    let v = index.get(key);
    if (v === undefined) {
      v = dirs.length / 3;
      index.set(key, v);
      // Equi-angular warp of the cube coordinates, then onto the unit sphere.
      const w = (c: number) => Math.tan((Math.PI / 4) * (c / n));
      const x = w(i), y = w(j), z = w(k);
      const l = Math.hypot(x, y, z);
      dirs.push(x / l, y / l, z / l);
    }
    return v;
  };
  // Six faces: one axis fixed at ±n, the other two over −n..n in steps of 2.
  for (let axis = 0; axis < 3; axis++)
    for (const side of [-n, n]) {
      for (let u = -n; u < n; u += 2)
        for (let v = -n; v < n; v += 2) {
          const at = (uu: number, vv: number) => {
            const c = [0, 0, 0];
            c[axis] = side;
            c[(axis + 1) % 3] = uu;
            c[(axis + 2) % 3] = vv;
            return vertex(c[0], c[1], c[2]);
          };
          const q = [at(u, v), at(u + 2, v), at(u + 2, v + 2), at(u, v + 2)];
          // Outward: (u, v, axis) is right-handed on the + side.
          if (side > 0) idx.push(q[0], q[1], q[2], q[0], q[2], q[3]);
          else idx.push(q[0], q[2], q[1], q[0], q[3], q[2]);
        }
    }
  found = { dirs: Float32Array.from(dirs), indices: Uint32Array.from(idx) };
  lattices.set(n, found);
  return found;
}

const meshes = new Map<number, MorphMesh>();

/** Morph position m snapped to the cache's step. */
function morphKey(m: number): number {
  const p = ((m % MORPH_PERIOD) + MORPH_PERIOD) % MORPH_PERIOD;
  return Math.round(p / STEP) % Math.round(MORPH_PERIOD / STEP);
}

/** The closed mesh of the morph state at m (quantized, cached). */
export function morphMesh(m: number, divisions = CURSOR_DIVISIONS): MorphMesh {
  return morphMeshById(divisions * 1000 + morphKey(m));
}

/** The mesh under a cache id (see MorphMesh.id). */
export function morphMeshById(id: number): MorphMesh {
  let mesh = meshes.get(id);
  if (mesh) return mesh;
  const divisions = Math.floor(id / 1000);
  const params = morphParams((id % 1000) * STEP);
  const { dirs: d, indices } = lattice(divisions);
  const count = d.length / 3;
  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  let bound = 0;
  for (let i = 0; i < count; i++) {
    const dx = d[i * 3], dy = d[i * 3 + 1], dz = d[i * 3 + 2];
    // The surface along this direction: G grows along the ray.
    let lo = 0, hi = 1.8;
    for (let it = 0; it < 26; it++) {
      const t = (lo + hi) / 2;
      if (morphDistance(params, dx * t, dy * t, dz * t) < 0) lo = t;
      else hi = t;
    }
    const t = (lo + hi) / 2;
    bound = Math.max(bound, t);
    positions[i * 3] = dx * t;
    positions[i * 3 + 1] = dy * t;
    positions[i * 3 + 2] = dz * t;
    normals.set(toolNormal(MORPH_CODE, params, dx * t, dy * t, dz * t), i * 3);
  }
  mesh = { id, params, positions, normals, indices, bound };
  if (meshes.size > 400) meshes.clear();
  meshes.set(id, mesh);
  return mesh;
}
