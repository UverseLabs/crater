// What the view draws for a mesh: flat triangles whose normals are smooth
// across soft edges and split at sharp ones, and the shade of its folds. The
// worker makes it for large results, so that the page never waits for it.
import { cavity, normalise } from '../live/cavity';
import type { MeshData } from './types';

export interface Look {
  /** Three corners per triangle. */
  positions: Float32Array;
  normals: Float32Array;
  shade: Float32Array;
  /** One normal per vertex of the mesh, for its outline. */
  vertexNormals: Float32Array;
  /** Centre and radius of a sphere around it. */
  sphere: [number, number, number, number];
}

/** Corners smoother than this share a normal; sharper edges stay sharp. */
const CREASE = Math.cos((35 * Math.PI) / 180);
/** Faces this close to the normal of their vertex are as smooth among each other. */
const SOFT = Math.cos((17.5 * Math.PI) / 180);

export function lookOf({ positions, indices }: MeshData): Look {
  const corners = indices.length;
  const flat = new Float32Array(corners * 3);
  // Face normals: by area, and of length one.
  const face = new Float32Array(corners);
  const unit = new Float32Array(corners);
  const sums = new Float32Array(positions.length);
  for (let i = 0, o = 0; i < corners; i += 3, o += 9) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const ax = (flat[o] = positions[a]), ay = (flat[o + 1] = positions[a + 1]), az = (flat[o + 2] = positions[a + 2]);
    const bx = (flat[o + 3] = positions[b]), by = (flat[o + 4] = positions[b + 1]), bz = (flat[o + 5] = positions[b + 2]);
    const cx = (flat[o + 6] = positions[c]), cy = (flat[o + 7] = positions[c + 1]), cz = (flat[o + 8] = positions[c + 2]);
    const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    const length = Math.sqrt(x * x + y * y + z * z) || 1;
    face[i] = x, face[i + 1] = y, face[i + 2] = z;
    sums[a] += x, sums[a + 1] += y, sums[a + 2] += z;
    sums[b] += x, sums[b + 1] += y, sums[b + 2] += z;
    sums[c] += x, sums[c + 1] += y, sums[c + 2] += z;
    unit[i] = x / length, unit[i + 1] = y / length, unit[i + 2] = z / length;
  }
  const vertexNormals = normalise(sums);

  // Nearly every vertex is soft: all its corners share the vertex's own normal.
  const vertices = positions.length / 3;
  const sharp = new Uint8Array(vertices);
  let split = 0;
  for (let i = 0; i < corners; i++) {
    const v = indices[i], n = v * 3, f = i - (i % 3);
    if (!sharp[v] && unit[f] * vertexNormals[n] + unit[f + 1] * vertexNormals[n + 1] + unit[f + 2] * vertexNormals[n + 2] < SOFT) sharp[v] = 1, split++;
  }
  // The others need to know the faces around them.
  const start = new Uint32Array(split ? vertices + 1 : 0);
  let around = new Uint32Array(0);
  if (split) {
    for (let i = 0; i < corners; i++) if (sharp[indices[i]]) start[indices[i] + 1]++;
    for (let v = 1; v <= vertices; v++) start[v] += start[v - 1];
    around = new Uint32Array(start[vertices]);
    const at = start.slice();
    for (let i = 0; i < corners; i++) if (sharp[indices[i]]) around[at[indices[i]]++] = i - (i % 3);
  }
  const folds = cavity(positions, indices, vertexNormals);
  const normals = new Float32Array(corners * 3);
  const shade = new Float32Array(corners);
  for (let i = 0; i < corners; i++) {
    const v = indices[i], n = v * 3, o = i * 3;
    shade[i] = folds[v];
    if (!sharp[v]) {
      normals[o] = vertexNormals[n], normals[o + 1] = vertexNormals[n + 1], normals[o + 2] = vertexNormals[n + 2];
      continue;
    }
    const f = i - (i % 3);
    const fx = unit[f], fy = unit[f + 1], fz = unit[f + 2];
    let x = 0, y = 0, z = 0;
    // A vertex shared by hundreds of faces (the tip of a cone) costs no more than 64.
    const end = Math.min(start[v + 1], start[v] + 64);
    for (let k = start[v]; k < end; k++) {
      const g = around[k];
      if (fx * unit[g] + fy * unit[g + 1] + fz * unit[g + 2] < CREASE) continue;
      x += face[g], y += face[g + 1], z += face[g + 2];
    }
    const length = Math.sqrt(x * x + y * y + z * z);
    normals[o] = length ? x / length : fx, normals[o + 1] = length ? y / length : fy, normals[o + 2] = length ? z / length : fz;
  }
  return { positions: flat, normals, shade, vertexNormals, sphere: sphereOf(flat) };
}

/** Around the middle of the box, as three does it. */
function sphereOf(p: Float32Array): Look['sphere'] {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
    if (z < z0) z0 = z;
    if (z > z1) z1 = z;
  }
  if (!p.length) return [0, 0, 0, -1];
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2;
  let far = 0;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i] - cx, y = p[i + 1] - cy, z = p[i + 2] - cz;
    far = Math.max(far, x * x + y * y + z * z);
  }
  return [cx, cy, cz, Math.sqrt(far)];
}

const ready = new WeakMap<MeshData, Look>();
/** Above this many triangles the worker makes it. */
const MANY = 10_000;

export const lookNow = (mesh: MeshData): Look => {
  const look = ready.get(mesh);
  // The view keeps what it needs.
  ready.delete(mesh);
  return look ?? lookOf(mesh);
};
export const wantsLook = (mesh: MeshData) => mesh.indices.length / 3 > MANY && !ready.has(mesh);
export const keepLook = (mesh: MeshData, look: Look) => void ready.set(mesh, look);
