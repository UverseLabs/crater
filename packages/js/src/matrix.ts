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

/** `a * b`, or `a * inverse(b)`. Nothing when `b` has no inverse. */
export function multiplied(a: Numbers, b: Numbers, inverse = false): number[] | undefined {
  const c = inverse ? inverted(b) : b;
  if (!c) return undefined;
  return Array.from({ length: 16 }, (_, i) => {
    const [row, column] = [i % 4, i - (i % 4)];
    return a[row] * c[column] + a[4 + row] * c[column + 1] + a[8 + row] * c[column + 2] + a[12 + row] * c[column + 3];
  });
}

/** For matrices that have 0, 0, 0, 1 as their last row. */
function inverted(m: Numbers): number[] | undefined {
  const cofactor = (a: number, b: number) => [m[a + 1] * m[b + 2] - m[a + 2] * m[b + 1], m[a + 2] * m[b] - m[a] * m[b + 2], m[a] * m[b + 1] - m[a + 1] * m[b]];
  const rows = [cofactor(4, 8), cofactor(8, 0), cofactor(0, 4)];
  const size = m[0] * rows[0][0] + m[1] * rows[0][1] + m[2] * rows[0][2];
  if (!size) return undefined;
  const out = new Array<number>(16).fill(0);
  out[15] = 1;
  rows.forEach((row, r) => {
    for (let c = 0; c < 3; c++) out[c * 4 + r] = row[c] / size;
    out[12 + r] = -(row[0] * m[12] + row[1] * m[13] + row[2] * m[14]) / size;
  });
  return out;
}

const NOTHING: Numbers = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** `matrix` as `rest * baked`, where `rest` scales evenly and `baked` holds the stretching and shearing. */
export function splitScale(matrix: Numbers): { baked: Numbers; rest: Numbers } {
  if (scalesEvenly(matrix)) return { baked: NOTHING, rest: matrix };
  const lengths = [0, 4, 8].map((c) => Math.hypot(matrix[c], matrix[c + 1], matrix[c + 2]));
  if (lengths.every((length) => length > 0)) {
    const stretch = [lengths[0], 0, 0, 0, 0, lengths[1], 0, 0, 0, 0, lengths[2], 0, 0, 0, 0, 1];
    const rest = multiplied(matrix, stretch, true)!;
    if (scalesEvenly(rest)) return { baked: stretch, rest };
  }
  // Sheared: only the position stays outside.
  const baked = Array.from(matrix);
  baked[12] = baked[13] = baked[14] = 0;
  const rest = Array.from(NOTHING);
  for (const i of [12, 13, 14]) rest[i] = matrix[i];
  return { baked, rest };
}
