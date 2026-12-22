// What touches what in one mesh, and the edits that change its triangles.
// Every edit returns a new mesh and the vertices or faces to select in it.
import { ShapeUtils, Vector2, Vector3 } from 'three';
import type { MeshData } from '../tools/types';

export interface Edited {
  mesh: MeshData;
  faces?: Set<number>;
  vertices?: Set<number>;
}

export class Topology {
  readonly faceCount: number;
  readonly vertexCount: number;
  /** Vertex pairs, the smaller index first. */
  readonly edges: Uint32Array;
  readonly edgeCount: number;
  /** The first two faces on each edge, −1 where there is none. */
  readonly edgeFaces: Int32Array;
  readonly faceEdges: Uint32Array;
  readonly normals: Float32Array;
  /** Edges that split a flat four-sided face: drawn and picked as if they were not there. */
  readonly diagonal: Uint8Array;

  constructor(readonly mesh: MeshData) {
    const { positions: p, indices } = mesh;
    const n = (this.vertexCount = p.length / 3);
    const f = (this.faceCount = indices.length / 3);
    // Edges grouped by their smaller vertex, so each search is a handful of entries.
    const start = new Uint32Array(n + 1);
    for (let i = 0; i < indices.length; i++) start[Math.min(indices[i], indices[i - (i % 3) + ((i + 1) % 3)]) + 1]++;
    for (let v = 0; v < n; v++) start[v + 1] += start[v];
    const used = new Uint32Array(n);
    const far = new Uint32Array(indices.length);
    const id = new Uint32Array(indices.length);
    const edges = new Uint32Array(indices.length * 2);
    const faces = new Int32Array(indices.length * 2).fill(-1);
    this.faceEdges = new Uint32Array(indices.length);
    let count = 0;
    for (let i = 0; i < indices.length; i++) {
      const t = i - (i % 3);
      const [a, b] = [indices[i], indices[t + ((i + 1) % 3)]];
      const [lo, hi] = a < b ? [a, b] : [b, a];
      let k = start[lo];
      const end = k + used[lo];
      while (k < end && far[k] !== hi) k++;
      if (k === end) {
        used[lo]++;
        far[k] = hi;
        id[k] = count;
        edges[count * 2] = lo;
        edges[count * 2 + 1] = hi;
        count++;
      }
      const e = (this.faceEdges[i] = id[k]);
      if (faces[e * 2] < 0) faces[e * 2] = t / 3;
      else if (faces[e * 2 + 1] < 0) faces[e * 2 + 1] = t / 3;
    }
    this.edgeCount = count;
    this.edges = edges.slice(0, count * 2);
    this.edgeFaces = faces.slice(0, count * 2);

    this.normals = new Float32Array(f * 3);
    for (let t = 0; t < f; t++) {
      const [a, b, c] = [indices[t * 3] * 3, indices[t * 3 + 1] * 3, indices[t * 3 + 2] * 3];
      const [ux, uy, uz] = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
      const [vx, vy, vz] = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
      const [x, y, z] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      const l = Math.hypot(x, y, z) || 1;
      this.normals.set([x / l, y / l, z / l], t * 3);
    }
    const length = new Float32Array(count);
    for (let e = 0; e < count; e++) {
      const [a, b] = [edges[e * 2] * 3, edges[e * 2 + 1] * 3];
      length[e] = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
    }
    this.diagonal = new Uint8Array(count);
    const longest = (t: number, e: number) => [0, 1, 2].every((k) => this.faceEdges[t * 3 + k] === e || length[this.faceEdges[t * 3 + k]] < length[e] * 0.9999);
    for (let e = 0; e < count; e++) {
      const [s, t] = [faces[e * 2], faces[e * 2 + 1]];
      if (t >= 0 && this.flat(s, t) && longest(s, e) && longest(t, e)) this.diagonal[e] = 1;
    }
  }

  private flat(s: number, t: number) {
    const n = this.normals;
    return n[s * 3] * n[t * 3] + n[s * 3 + 1] * n[t * 3 + 1] + n[s * 3 + 2] * n[t * 3 + 2] > 0.99995;
  }

  /** The edges to draw: all but the diagonals of flat four-sided faces. */
  visibleEdges(): Uint32Array {
    const out: number[] = [];
    for (let e = 0; e < this.edgeCount; e++) if (!this.diagonal[e]) out.push(this.edges[e * 2], this.edges[e * 2 + 1]);
    return new Uint32Array(out);
  }

  /** Walks from face to face across the edges `pass` lets through. */
  private walk(from: Iterable<number>, pass: (e: number, s: number, t: number) => boolean): Set<number> {
    const seen = new Set(from);
    for (const f of seen) {
      for (let k = 0; k < 3; k++) {
        const e = this.faceEdges[f * 3 + k];
        const [s, t] = [this.edgeFaces[e * 2], this.edgeFaces[e * 2 + 1]];
        const other = s === f ? t : s;
        if (other >= 0 && !seen.has(other) && pass(e, f, other)) seen.add(other);
      }
    }
    return seen;
  }

  /** The face as the eye sees it: one triangle, or the two of a flat four-sided face. */
  faceAt = (f: number) => this.walk([f], (e) => !!this.diagonal[e]);
  /** Everything flat around a face. */
  flatAround = (f: number) => this.walk([f], (_e, s, t) => this.flat(s, t));
  /** Everything connected to these faces. */
  linked = (faces: Iterable<number>) => this.walk(faces, () => true);

  facesOf(vertices: Set<number>, all: boolean): Set<number> {
    const { indices } = this.mesh;
    const out = new Set<number>();
    for (let f = 0; f < this.faceCount; f++) {
      const inside = [0, 1, 2].filter((k) => vertices.has(indices[f * 3 + k])).length;
      if (all ? inside === 3 : inside) out.add(f);
    }
    return out;
  }

  verticesOf(faces: Iterable<number>): Set<number> {
    const out = new Set<number>();
    for (const f of faces) for (let k = 0; k < 3; k++) out.add(this.mesh.indices[f * 3 + k]);
    return out;
  }

  /** Vertices on an open edge. */
  openVertices(): Set<number> {
    const out = new Set<number>();
    for (let e = 0; e < this.edgeCount; e++) if (this.edgeFaces[e * 2 + 1] < 0) out.add(this.edges[e * 2]).add(this.edges[e * 2 + 1]);
    return out;
  }

  /** The mean normal of some faces, by area. */
  normalOf(faces: Iterable<number>): Vector3 {
    const { positions: p, indices } = this.mesh;
    const n = new Vector3();
    const [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
    for (const f of faces) {
      a.fromArray(p, indices[f * 3] * 3);
      b.fromArray(p, indices[f * 3 + 1] * 3).sub(a);
      c.fromArray(p, indices[f * 3 + 2] * 3).sub(a);
      n.add(b.cross(c));
    }
    return n.normalize();
  }
}

/** Drops vertices no face uses. */
function compact(positions: ArrayLike<number>, indices: ArrayLike<number>): { mesh: MeshData; map: Int32Array } {
  const map = new Int32Array(positions.length / 3).fill(-1);
  const out: number[] = [];
  const next = new Uint32Array(indices.length);
  for (let i = 0; i < indices.length; i++) {
    const v = indices[i];
    if (map[v] < 0) {
      map[v] = out.length / 3;
      out.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    }
    next[i] = map[v];
  }
  return { mesh: { positions: new Float32Array(out), indices: next }, map };
}

const mapped = (vertices: Iterable<number>, map: Int32Array) => new Set([...vertices].map((v) => map[v]).filter((v) => v >= 0));

export function deleteFaces(t: Topology, faces: Set<number>): Edited {
  const keep: number[] = [];
  for (let f = 0; f < t.faceCount; f++) if (!faces.has(f)) keep.push(t.mesh.indices[f * 3], t.mesh.indices[f * 3 + 1], t.mesh.indices[f * 3 + 2]);
  return { mesh: compact(t.mesh.positions, keep).mesh };
}

/** Lifts faces off the mesh and closes the gap with a wall. The new faces lie where the old ones were. */
export function extrudeFaces(t: Topology, faces: Set<number>): Edited {
  const { positions, indices } = t.mesh;
  const points = [...positions];
  const next = [...indices];
  const twin = new Map<number, number>();
  const lifted = (v: number) => {
    let w = twin.get(v);
    if (w === undefined) {
      twin.set(v, (w = points.length / 3));
      points.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    }
    return w;
  };
  for (const f of faces) {
    for (let k = 0; k < 3; k++) {
      const [a, b] = [indices[f * 3 + k], indices[f * 3 + ((k + 1) % 3)]];
      next[f * 3 + k] = lifted(a);
      const e = t.faceEdges[f * 3 + k];
      const other = t.edgeFaces[e * 2] === f ? t.edgeFaces[e * 2 + 1] : t.edgeFaces[e * 2];
      if (other < 0 || !faces.has(other)) next.push(a, b, lifted(b), a, lifted(b), lifted(a));
    }
  }
  const { mesh } = compact(points, next);
  return { mesh, faces: new Set(faces) };
}

/** Every selected face becomes four; its neighbours follow, so no gap opens. */
export function subdivideFaces(t: Topology, faces: Set<number>): Edited {
  const { positions, indices } = t.mesh;
  const points = [...positions];
  const middle = new Map<number, number>();
  for (const f of faces) {
    for (let k = 0; k < 3; k++) {
      const e = t.faceEdges[f * 3 + k];
      if (middle.has(e)) continue;
      const [a, b] = [t.edges[e * 2] * 3, t.edges[e * 2 + 1] * 3];
      middle.set(e, points.length / 3);
      points.push((positions[a] + positions[b]) / 2, (positions[a + 1] + positions[b + 1]) / 2, (positions[a + 2] + positions[b + 2]) / 2);
    }
  }
  const next: number[] = [];
  const selected = new Set<number>();
  for (let f = 0; f < t.faceCount; f++) {
    const v = [0, 1, 2].map((k) => indices[f * 3 + k]);
    const m = [0, 1, 2].map((k) => middle.get(t.faceEdges[f * 3 + k]));
    const before = next.length / 3;
    const split = m.filter((x) => x !== undefined).length;
    if (split === 0) next.push(...v);
    else if (split === 3) next.push(v[0], m[0]!, m[2]!, m[0]!, v[1], m[1]!, m[2]!, m[1]!, v[2], m[0]!, m[1]!, m[2]!);
    else if (split === 1) {
      const k = m.findIndex((x) => x !== undefined);
      const [a, b, c] = [v[k], v[(k + 1) % 3], v[(k + 2) % 3]];
      next.push(a, m[k]!, c, m[k]!, b, c);
    } else {
      const k = m.findIndex((x) => x === undefined);
      // a–b stays whole; b–c and c–a have middles.
      const [a, b, c, p, q] = [v[k], v[(k + 1) % 3], v[(k + 2) % 3], m[(k + 1) % 3]!, m[(k + 2) % 3]!];
      next.push(q, p, c, a, b, p, a, p, q);
    }
    if (faces.has(f)) for (let g = before; g < next.length / 3; g++) selected.add(g);
  }
  return { mesh: { positions: new Float32Array(points), indices: new Uint32Array(next) }, faces: selected };
}

export function flipFaces(t: Topology, faces: Set<number>): Edited {
  const indices = t.mesh.indices.slice();
  for (const f of faces) [indices[f * 3 + 1], indices[f * 3 + 2]] = [indices[f * 3 + 2], indices[f * 3 + 1]];
  return { mesh: { positions: t.mesh.positions, indices }, faces: new Set(faces) };
}

/** All selected vertices become one, in their middle. */
export function mergeVertices(t: Topology, vertices: Set<number>): Edited {
  const positions = t.mesh.positions.slice();
  const middle = [0, 0, 0];
  for (const v of vertices) for (let k = 0; k < 3; k++) middle[k] += positions[v * 3 + k] / vertices.size;
  const [first] = vertices;
  positions.set(middle, first * 3);
  const next: number[] = [];
  for (let f = 0; f < t.faceCount; f++) {
    const [a, b, c] = [0, 1, 2].map((k) => (vertices.has(t.mesh.indices[f * 3 + k]) ? first : t.mesh.indices[f * 3 + k]));
    if (a !== b && b !== c && c !== a) next.push(a, b, c);
  }
  const { mesh, map } = compact(positions, next);
  return { mesh, vertices: mapped([first], map) };
}

/** Closes the open loops whose vertices are all selected. */
export function fillLoops(t: Topology, vertices: Set<number>): Edited | undefined {
  const { positions, indices } = t.mesh;
  // An open edge runs a → b in its face, so the new face runs b → a.
  const next = new Map<number, number>();
  for (let i = 0; i < indices.length; i++) {
    if (t.edgeFaces[t.faceEdges[i] * 2 + 1] >= 0) continue;
    const [a, b] = [indices[i], indices[i - (i % 3) + ((i + 1) % 3)]];
    if (vertices.has(a) && vertices.has(b)) next.set(b, a);
  }
  const added: number[] = [];
  while (next.size) {
    const [start] = next.keys();
    const loop: number[] = [];
    let v: number | undefined = start;
    while (v !== undefined && next.has(v)) {
      loop.push(v);
      const to: number = next.get(v)!;
      next.delete(v);
      v = to;
    }
    if (v !== start || loop.length < 3) continue;
    // Flattened along the loop's own normal (Newell), then cut into triangles.
    const n = new Vector3();
    const point = (i: number) => new Vector3().fromArray(positions, loop[i % loop.length] * 3);
    for (let i = 0; i < loop.length; i++) {
      const [a, b] = [point(i), point(i + 1)];
      n.add(new Vector3((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y)));
    }
    n.normalize();
    const u = new Vector3(Math.abs(n.x) > 0.8 ? 0 : 1, Math.abs(n.x) > 0.8 ? 1 : 0, 0).cross(n).normalize();
    const w = n.clone().cross(u);
    const flat = loop.map((_, i) => new Vector2(point(i).dot(u), point(i).dot(w)));
    for (const [a, b, c] of ShapeUtils.triangulateShape(flat, [])) added.push(loop[a], loop[b], loop[c]);
  }
  if (!added.length) return;
  const all = new Uint32Array(indices.length + added.length);
  all.set(indices);
  all.set(added, indices.length);
  return { mesh: { positions, indices: all }, faces: new Set(Array.from({ length: added.length / 3 }, (_, i) => t.faceCount + i)) };
}

/** Each selected vertex moves halfway to the middle of its neighbours. */
export function relax(t: Topology, vertices: Set<number>, rounds = 3): Edited {
  let positions = t.mesh.positions;
  for (let r = 0; r < rounds; r++) {
    const sum = new Float32Array(positions.length);
    const count = new Uint16Array(positions.length / 3);
    for (let e = 0; e < t.edgeCount; e++) {
      const [a, b] = [t.edges[e * 2], t.edges[e * 2 + 1]];
      for (const [v, w] of [[a, b], [b, a]]) {
        count[v]++;
        for (let k = 0; k < 3; k++) sum[v * 3 + k] += positions[w * 3 + k];
      }
    }
    const next = positions.slice();
    for (const v of vertices) if (count[v]) for (let k = 0; k < 3; k++) next[v * 3 + k] = (positions[v * 3 + k] + sum[v * 3 + k] / count[v]) / 2;
    positions = next;
  }
  return { mesh: { positions, indices: t.mesh.indices }, vertices: new Set(vertices) };
}

export function splitFaces(t: Topology, faces: Set<number>): { rest: MeshData; part: MeshData } {
  const pick = (inside: boolean) => {
    const list: number[] = [];
    for (let f = 0; f < t.faceCount; f++) if (faces.has(f) === inside) list.push(t.mesh.indices[f * 3], t.mesh.indices[f * 3 + 1], t.mesh.indices[f * 3 + 2]);
    return compact(t.mesh.positions, list).mesh;
  };
  return { rest: pick(false), part: pick(true) };
}
