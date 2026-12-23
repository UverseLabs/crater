// Small mesh helpers that need no engine.
import { ShapeUtils, Vector2 } from 'three';
import type { MeshData } from './types';

/** `m` (column-major 4x4) applied to every position; a mirror also turns the faces. */
export function transformed(mesh: MeshData, m: ArrayLike<number>): MeshData {
  const p = mesh.positions;
  const positions = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) {
    const [x, y, z] = [p[i], p[i + 1], p[i + 2]];
    positions[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
    positions[i + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    positions[i + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
  }
  return { positions, indices: mirrors(m) ? flipped(mesh.indices) : mesh.indices.slice() };
}

/** Whether a matrix turns left into right. */
const mirrors = (m: ArrayLike<number>) => m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]) < 0;

export function flipped(indices: Uint32Array): Uint32Array {
  const out = indices.slice();
  for (let i = 0; i < out.length; i += 3) [out[i + 1], out[i + 2]] = [out[i + 2], out[i + 1]];
  return out;
}

/** Triangles for faces with any number of corners; `starts` holds where each face begins, and the end. */
export function triangulate(positions: Float32Array, corners: Uint32Array, starts: Uint32Array): Uint32Array {
  const faces = starts.length - 1;
  let total = 0;
  for (let f = 0; f < faces; f++) total += Math.max(0, starts[f + 1] - starts[f] - 2);
  const out = new Uint32Array(total * 3);
  let at = 0;
  for (let f = 0; f < faces; f++) {
    const [from, n] = [starts[f], starts[f + 1] - starts[f]];
    if (n === 3) {
      out.set(corners.subarray(from, from + 3), at);
      at += 3;
    } else if (n > 3) {
      // Seen along the face's own normal, so that a dent in the outline stays a dent.
      const normal = [0, 0, 0];
      for (let i = 0; i < n; i++) {
        const [a, b] = [corners[from + i] * 3, corners[from + ((i + 1) % n)] * 3];
        for (let k = 0; k < 3; k++) {
          const [u, v] = [(k + 1) % 3, (k + 2) % 3];
          normal[k] += (positions[a + u] - positions[b + u]) * (positions[a + v] + positions[b + v]);
        }
      }
      const size = normal.map(Math.abs);
      const drop = size[0] > size[1] && size[0] > size[2] ? 0 : size[1] > size[2] ? 1 : 2;
      const [u, v] = normal[drop] < 0 ? [(drop + 2) % 3, (drop + 1) % 3] : [(drop + 1) % 3, (drop + 2) % 3];
      const outline = Array.from({ length: n }, (_, i) => new Vector2(positions[corners[from + i] * 3 + u], positions[corners[from + i] * 3 + v]));
      let cut = ShapeUtils.triangulateShape(outline, []);
      // A face folded onto itself has no clean cut: use a fan and keep the surface closed.
      if (cut.length !== n - 2) cut = Array.from({ length: n - 2 }, (_, i) => [0, i + 1, i + 2]);
      for (const triangle of cut) for (const i of triangle) out[at++] = corners[from + i];
    }
  }
  return out;
}

export function merged(meshes: MeshData[]): MeshData {
  const positions = new Float32Array(meshes.reduce((n, m) => n + m.positions.length, 0));
  const indices = new Uint32Array(meshes.reduce((n, m) => n + m.indices.length, 0));
  let [v, i] = [0, 0];
  for (const m of meshes) {
    positions.set(m.positions, v * 3);
    for (const index of m.indices) indices[i++] = index + v;
    v += m.positions.length / 3;
  }
  return { positions, indices };
}

/** The faces `keep` accepts, with only the vertices they use. */
export function subset(mesh: MeshData, keep: (face: number) => boolean): MeshData {
  const map = new Int32Array(mesh.positions.length / 3).fill(-1);
  const indices: number[] = [];
  const positions: number[] = [];
  for (let f = 0; f < mesh.indices.length / 3; f++) {
    if (!keep(f)) continue;
    for (let k = 0; k < 3; k++) {
      const v = mesh.indices[f * 3 + k];
      if (map[v] < 0) {
        map[v] = positions.length / 3;
        positions.push(mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2]);
      }
      indices.push(map[v]);
    }
  }
  return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}

/** One mesh per id, the largest first. */
export function partsOf(mesh: MeshData, ids: Uint32Array, count: number): MeshData[] {
  const n = mesh.positions.length / 3;
  const faces: number[][] = Array.from({ length: count }, () => []);
  for (let f = 0; f < ids.length; f++) faces[ids[f]].push(f);
  const map = new Int32Array(n);
  const stamp = new Int32Array(n).fill(-1);
  return faces
    .map((list, part) => {
      const indices = new Uint32Array(list.length * 3);
      const positions: number[] = [];
      list.forEach((f, i) => {
        for (let k = 0; k < 3; k++) {
          const v = mesh.indices[f * 3 + k];
          if (stamp[v] !== part) {
            stamp[v] = part;
            map[v] = positions.length / 3;
            positions.push(mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2]);
          }
          indices[i * 3 + k] = map[v];
        }
      });
      return { positions: new Float32Array(positions), indices };
    })
    .sort((a, b) => b.indices.length - a.indices.length);
}

export interface Box {
  min: [number, number, number];
  max: [number, number, number];
}

export function boxOf(mesh: MeshData): Box {
  const box: Box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
  const p = mesh.positions;
  for (let i = 0; i < p.length; i++) {
    const k = i % 3;
    if (p[i] < box.min[k]) box.min[k] = p[i];
    if (p[i] > box.max[k]) box.max[k] = p[i];
  }
  return box;
}

/** The longest side of the bounding box. */
export function extent(mesh: MeshData): number {
  const { min, max } = boxOf(mesh);
  return Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]) || 1;
}

/** Every edge once, as vertex pairs. */
export function edgesOf(mesh: MeshData): Uint32Array {
  const { indices } = mesh;
  const n = mesh.positions.length / 3;
  const keys = new Float64Array(indices.length);
  for (let t = 0; t < indices.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const [a, b] = [indices[t + k], indices[t + ((k + 1) % 3)]];
      keys[t + k] = a < b ? a * n + b : b * n + a;
    }
  }
  keys.sort();
  const out = new Uint32Array(keys.length * 2);
  let at = 0;
  for (let i = 0; i < keys.length; i++) {
    if (i && keys[i] === keys[i - 1]) continue;
    out[at++] = Math.floor(keys[i] / n);
    out[at++] = keys[i] % n;
  }
  return out.slice(0, at);
}

/** Edge endpoints as six floats each, for ink lines. */
export function segments(mesh: MeshData, edges: Uint32Array): Float32Array {
  const out = new Float32Array(edges.length * 3);
  for (let i = 0; i < edges.length; i++) out.set(mesh.positions.subarray(edges[i] * 3, edges[i] * 3 + 3), i * 3);
  return out;
}

const yToZ = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1];
const zToY = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1];
/** Files with Y up (OBJ, glTF, the samples) stand upright in the tools, where Z is up; saving turns them back. */
export const standUp = (mesh: MeshData) => transformed(mesh, yToZ);
export const layDown = (mesh: MeshData) => transformed(mesh, zToY);
