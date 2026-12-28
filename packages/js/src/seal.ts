// Closes a mesh completely, whatever the holes look like. Crater's repair fills
// flat holes with a certified result; this fills the others too, with the
// smallest surface that fits the rim, and takes out the faces that no closed
// surface can have. Plain numbers in and out: the worker calls it, and
// scripts/check-seal.mjs runs it without a browser.
import type { MeshData } from './types';

export interface Sealed extends MeshData {
  /** Holes closed. */
  holes: number;
  /** Faces taken out: three or more on one edge, or loose flat scraps. */
  removed: number;
  /** For every face the one of the file, or -1 for a new one. */
  sources: Int32Array;
  /** For every corner of the file the new one, or -1 when it is gone. */
  vertices: Int32Array;
  /** The rims of the closed holes, two corners per edge. */
  rims: Uint32Array;
}

/** Above this many corners the best fill costs too much, and corners are cut off one by one. */
const EXACT_RIM = 160;

const edgeKey = (a: number, b: number, n: number) => (a < b ? a * n + b : b * n + a);

interface Edges {
  /** Every edge once per face, sorted. */
  keys: Float64Array;
  /** Edges with one face. */
  open: Set<number>;
  /** Edges with three or more. */
  crowded: Set<number>;
}

/** Sorted numbers instead of a table: a scan can have more edges than a Map can hold. */
function edgesOf(indices: number[], n: number): Edges {
  const keys = new Float64Array(indices.length);
  for (let t = 0; t < indices.length; t += 3) for (let k = 0; k < 3; k++) keys[t + k] = edgeKey(indices[t + k], indices[t + ((k + 1) % 3)], n);
  keys.sort();
  const [open, crowded] = [new Set<number>(), new Set<number>()];
  for (let i = 0; i < keys.length; ) {
    let end = i + 1;
    while (end < keys.length && keys[end] === keys[i]) end++;
    if (end - i === 1) open.add(keys[i]);
    else if (end - i > 2) crowded.add(keys[i]);
    i = end;
  }
  return { keys, open, crowded };
}

/** The open edges as closed walks without a repeated corner, against the faces beside them. */
function rimsOf(indices: number[], open: Set<number>, n: number): number[][] {
  const next = new Map<number, number[]>();
  for (let t = 0; t < indices.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const [a, b] = [indices[t + k], indices[t + ((k + 1) % 3)]];
      if (!open.has(edgeKey(a, b, n))) continue;
      const list = next.get(b);
      if (list) list.push(a);
      else next.set(b, [a]);
    }
  }
  const rims: number[][] = [];
  for (const start of next.keys()) {
    while (next.get(start)?.length) {
      const path = [start];
      const at = new Map([[start, 0]]);
      for (;;) {
        const to = next.get(path[path.length - 1])?.pop();
        // Faces that disagree about the outside: no closed walk from here.
        if (to === undefined) break;
        const seen = at.get(to);
        if (seen === undefined) {
          at.set(to, path.length);
          path.push(to);
          continue;
        }
        const rim = path.splice(seen);
        for (const v of rim) at.delete(v);
        if (rim.length > 2) rims.push(rim);
        if (!path.length) break;
        at.set(to, path.length);
        path.push(to);
      }
    }
  }
  return rims;
}

/** Math.hypot rounds differently in every browser; a square root does not. */
const lengthOf = (x: number, y: number, z: number) => Math.sqrt(x * x + y * y + z * z);

function areaOf(p: ArrayLike<number>, a: number, b: number, c: number): number {
  const [ux, uy, uz] = [p[b * 3] - p[a * 3], p[b * 3 + 1] - p[a * 3 + 1], p[b * 3 + 2] - p[a * 3 + 2]];
  const [vx, vy, vz] = [p[c * 3] - p[a * 3], p[c * 3 + 1] - p[a * 3 + 1], p[c * 3 + 2] - p[a * 3 + 2]];
  return lengthOf(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
}

/** The triangles of least area across a rim, without an edge the mesh already has. */
function smallest(rim: number[], p: ArrayLike<number>, taken: (a: number, b: number) => boolean): number[] | undefined {
  const m = rim.length;
  const cost = new Float64Array(m * m).fill(Infinity);
  const via = new Int32Array(m * m).fill(-1);
  for (let i = 0; i + 1 < m; i++) cost[i * m + i + 1] = 0;
  for (let gap = 2; gap < m; gap++) {
    for (let i = 0; i + gap < m; i++) {
      const j = i + gap;
      if (gap < m - 1 && taken(rim[i], rim[j])) continue;
      for (let k = i + 1; k < j; k++) {
        const rest = cost[i * m + k] + cost[k * m + j];
        if (rest >= cost[i * m + j]) continue;
        const all = rest + areaOf(p, rim[i], rim[k], rim[j]);
        if (all < cost[i * m + j]) (cost[i * m + j] = all), (via[i * m + j] = k);
      }
    }
  }
  if (!Number.isFinite(cost[m - 1])) return;
  const out: number[] = [];
  const open: [number, number][] = [[0, m - 1]];
  while (open.length) {
    const [i, j] = open.pop()!;
    if (j - i < 2) continue;
    const k = via[i * m + j];
    out.push(rim[i], rim[k], rim[j]);
    open.push([i, k], [k, j]);
  }
  return out;
}

/** A long rim: cuts off the corner with the shortest new edge until few enough are left. */
function shorten(rim: number[], p: ArrayLike<number>, taken: (a: number, b: number) => boolean, add: (a: number, b: number) => void): { rim: number[]; faces: number[] } {
  const faces: number[] = [];
  let left = rim;
  const length = (a: number, b: number) => lengthOf(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
  while (left.length > EXACT_RIM) {
    const m = left.length;
    const order = left.map((_, i) => i).sort((i, j) => length(left[(i + m - 1) % m], left[(i + 1) % m]) - length(left[(j + m - 1) % m], left[(j + 1) % m]));
    // One pass takes a third at most, never two neighbours, so the fill grows inward evenly.
    const gone = new Uint8Array(m);
    let cut = 0;
    for (const i of order) {
      if (cut >= m / 3 || m - cut <= EXACT_RIM) break;
      const [h, j] = [(i + m - 1) % m, (i + 1) % m];
      if (gone[h] || gone[i] || gone[j] || taken(left[h], left[j])) continue;
      gone[i] = 1;
      cut++;
      faces.push(left[h], left[i], left[j]);
      add(left[h], left[j]);
    }
    if (!cut) break;
    left = left.filter((_, i) => !gone[i]);
  }
  return { rim: left, faces };
}

/** Ids of the pieces that share corners, per face. */
function piecesOf(indices: number[], n: number): { ids: Int32Array; count: number } {
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const root = (i: number) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (let t = 0; t < indices.length; t += 3) {
    const r = root(indices[t]);
    parent[root(indices[t + 1])] = r;
    parent[root(indices[t + 2])] = r;
  }
  const names = new Map<number, number>();
  const ids = Int32Array.from({ length: indices.length / 3 }, (_, f) => {
    const r = root(indices[f * 3]);
    if (!names.has(r)) names.set(r, names.size);
    return names.get(r)!;
  });
  return { ids, count: names.size };
}

/** Closes `mesh`, whose equal corners are one and whose faces agree with their neighbours where they can. */
export function seal(mesh: MeshData): Sealed {
  const positions = Array.from(mesh.positions);
  let indices = Array.from(mesh.indices);
  /** Per face: which of the file's own it is, or -1. */
  let own: number[] = Array.from({ length: indices.length / 3 }, (_, f) => f);
  const closed: number[][] = [];
  // Taking out faces opens new holes; a few rounds settle almost every file.
  for (let round = 0; round < 12; round++) {
    // Room for the corners a round can add, so that the keys stay apart.
    const n = positions.length / 3 + indices.length + 1;
    let edges = edgesOf(indices, n);
    const crowded = (t: number) => [0, 1, 2].some((k) => edges.crowded.has(edgeKey(indices[t + k], indices[t + ((k + 1) % 3)], n)));
    const kept: number[] = [];
    const keptOwn: number[] = [];
    for (let t = 0; t < indices.length; t += 3) {
      const [a, b, c] = [indices[t], indices[t + 1], indices[t + 2]];
      if (a !== b && b !== c && c !== a && !crowded(t)) kept.push(a, b, c), keptOwn.push(own[t / 3]);
    }
    if (kept.length !== indices.length) {
      indices = kept;
      own = keptOwn;
      edges = edgesOf(indices, n);
    }
    const rims = rimsOf(indices, edges.open, n);
    if (!rims.length) break;
    // The edges a fill could run into: those between two corners of rims.
    const onRim = new Set(rims.flat());
    const near = new Set<number>();
    for (const key of edges.keys) if (onRim.has(Math.floor(key / n)) && onRim.has(key % n)) near.add(key);
    const taken = (a: number, b: number) => near.has(edgeKey(a, b, n));
    const use = (faces: number[]) => {
      for (let t = 0; t < faces.length; t += 3) for (let k = 0; k < 3; k++) near.add(edgeKey(faces[t + k], faces[t + ((k + 1) % 3)], n));
      for (const v of faces) indices.push(v);
      for (let t = 0; t < faces.length; t += 3) own.push(-1);
    };
    for (const whole of rims) {
      closed.push(whole);
      const { rim, faces } = shorten(whole, positions, taken, (a, b) => near.add(edgeKey(a, b, n)));
      use(faces);
      const fill = rim.length <= EXACT_RIM ? smallest(rim, positions, taken) : undefined;
      if (fill) {
        use(fill);
        continue;
      }
      // Every way across uses an edge that is there already: a new corner in the middle.
      const middle = positions.length / 3;
      const sum = [0, 0, 0];
      for (const v of rim) for (let k = 0; k < 3; k++) sum[k] += positions[v * 3 + k];
      positions.push(...sum.map((s) => s / rim.length));
      use(rim.flatMap((v, i) => [v, rim[(i + 1) % rim.length], middle]));
    }
  }

  // A flat scrap closes to two faces back to back. It holds nothing, so it goes.
  const n = positions.length / 3 + 1;
  const { ids, count } = piecesOf(indices, n);
  const volume = new Float64Array(count);
  const area = new Float64Array(count);
  const origin = new Float64Array(count * 3).fill(NaN);
  for (let f = 0; f < ids.length; f++) {
    const [a, b, c] = [indices[f * 3], indices[f * 3 + 1], indices[f * 3 + 2]];
    const o = ids[f] * 3;
    // Measured from a corner of the piece: exact enough far from zero.
    if (Number.isNaN(origin[o])) for (let k = 0; k < 3; k++) origin[o + k] = positions[a * 3 + k];
    const q = [a, b, c].map((v) => [0, 1, 2].map((k) => positions[v * 3 + k] - origin[o + k]));
    volume[ids[f]] += (q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0])) / 6;
    area[ids[f]] += areaOf(positions, a, b, c);
  }
  const flat = (id: number) => Math.abs(volume[id]) <= 1e-5 * area[id] ** 1.5;
  const solid = indices.filter((_, i) => !flat(ids[Math.floor(i / 3)]));
  const sources = Int32Array.from(own.filter((_, f) => !flat(ids[f])));
  const removed = mesh.indices.length / 3 - sources.reduce((sum, source) => sum + (source < 0 ? 0 : 1), 0);
  indices = solid;

  // Only the corners in use, numbered again.
  const place = new Int32Array(positions.length / 3).fill(-1);
  const corners: number[] = [];
  const out = Uint32Array.from(indices, (v) => {
    if (place[v] < 0) {
      place[v] = corners.length / 3;
      corners.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    }
    return place[v];
  });
  const rims: number[] = [];
  let holes = 0;
  for (const rim of closed) {
    const seen = rim.map((v) => place[v]);
    if (seen.some((v) => v < 0)) continue;
    holes++;
    seen.forEach((v, i) => rims.push(v, seen[(i + 1) % seen.length]));
  }
  return { positions: new Float32Array(corners), indices: out, holes, removed, sources, vertices: place.slice(0, mesh.positions.length / 3), rims: new Uint32Array(rims) };
}
