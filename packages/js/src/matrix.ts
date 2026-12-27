import type { MeshData, Numbers } from './types.ts';

/** The columns are at right angles and equally long, so the matrix moves, turns, mirrors and scales evenly. */
export function scalesEvenly(m: Numbers): boolean {
  const dot = (a: number, b: number) => m[a] * m[b] + m[a + 1] * m[b + 1] + m[a + 2] * m[b + 2];
  const size = (dot(0, 0) + dot(4, 4) + dot(8, 8)) / 3;
  const near = (value: number, target: number) => Math.abs(value - target) <= 1e-6 * size;
  return near(dot(0, 0), size) && near(dot(4, 4), size) && near(dot(8, 8), size) && near(dot(0, 4), 0) && near(dot(4, 8), 0) && near(dot(8, 0), 0);
}

/** The mesh with the matrix worked into its vertices. */
export function transformed(mesh: MeshData, m: Numbers): MeshData {
  const move = (from: Float32Array, to: Float32Array, i: number, n: Numbers, w: number) => {
    const [x, y, z] = [from[i], from[i + 1], from[i + 2]];
    for (let k = 0; k < 3; k++) to[i + k] = n[k] * x + n[4 + k] * y + n[8 + k] * z + n[12 + k] * w;
  };
  const positions = new Float32Array(mesh.positions.length);
  for (let i = 0; i < positions.length; i += 3) move(mesh.positions, positions, i, m, 1);
  // The cofactors: how a matrix turns normals, up to length and side.
  const cofactor = (a: number, b: number) => [m[a + 1] * m[b + 2] - m[a + 2] * m[b + 1], m[a + 2] * m[b] - m[a] * m[b + 2], m[a] * m[b + 1] - m[a + 1] * m[b]];
  const [x, y, z] = [cofactor(4, 8), cofactor(8, 0), cofactor(0, 4)];
  const mirrored = m[0] * x[0] + m[1] * x[1] + m[2] * x[2] < 0;
  const side = mirrored ? -1 : 1;
  const turn = [...x.map((v) => v * side), 0, ...y.map((v) => v * side), 0, ...z.map((v) => v * side), 0, 0, 0, 0, 0];
  const directions = (from: Float32Array | undefined, n: Numbers, stride: number, sign: number) => {
    if (!from) return;
    const to = from.slice();
    for (let i = 0; i < to.length; i += stride) {
      move(from, to, i, n, 0);
      const length = Math.sqrt(to[i] ** 2 + to[i + 1] ** 2 + to[i + 2] ** 2) || 1;
      for (let k = 0; k < 3; k++) to[i + k] /= length;
      if (stride === 4) to[i + 3] *= sign;
    }
    return to;
  };
  let { indices } = mesh;
  if (mirrored) {
    indices = indices.slice();
    for (let t = 0; t < indices.length; t += 3) [indices[t + 1], indices[t + 2]] = [indices[t + 2], indices[t + 1]];
  }
  return { ...mesh, positions, indices, normals: directions(mesh.normals, turn, 3, 1), tangents: directions(mesh.tangents, m, 4, side) };
}
