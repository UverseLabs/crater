// Shared pieces for live drivers: a plaster surface, ink lines and points in
// the plate's model space, and the timing of looping before → after cycles.
// Lines of every kind are `InkLines` (lib/render/ink.ts): CSS-pixel widths,
// a mid-grey rim beside result edges and a weight from the hierarchy.
import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  Mesh,
  Points,
  PointsMaterial,
  Sphere,
  Vector3,
  Group,
} from 'three';
import type { InkOptions, Plate } from '../lib/plate';
import { InkLines, type InkKind } from '../lib/render/ink';
import { crater, meshArrays } from './client';

const INK = 0x050505;

/**
 * A cheap cavity term per vertex, for the studio material's occlusion: how far
 * the edge-adjacent neighbours rise above the vertex's tangent plane (mean
 * cosine of the edge against the area-weighted normal). Creases and folds
 * (neighbours above the plane) darken; convex and flat vertices stay at 1.
 * Scale-free, O(triangles), recomputed with each new shape.
 */
export function cavity(positions: Float32Array, indices: Uint32Array): Float32Array {
  const n = positions.length / 3;
  const normal = new Float32Array(n * 3);
  for (let f = 0; f < indices.length; f += 3) {
    const a = indices[f] * 3, b = indices[f + 1] * 3, c = indices[f + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [a, b, c]) {
      normal[v] += nx;
      normal[v + 1] += ny;
      normal[v + 2] += nz;
    }
  }
  const sum = new Float32Array(n);
  const count = new Uint16Array(n);
  for (let f = 0; f < indices.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const i = indices[f + k] * 3;
      const j = indices[f + ((k + 1) % 3)] * 3;
      const dx = positions[j] - positions[i], dy = positions[j + 1] - positions[i + 1], dz = positions[j + 2] - positions[i + 2];
      const len = Math.hypot(dx, dy, dz) || 1;
      // Edge i→j counted from both ends (the opposite edge sign).
      const di = (normal[i] * dx + normal[i + 1] * dy + normal[i + 2] * dz) / len;
      const dj = -(normal[j] * dx + normal[j + 1] * dy + normal[j + 2] * dz) / len;
      const ni = Math.hypot(normal[i], normal[i + 1], normal[i + 2]) || 1;
      const nj = Math.hypot(normal[j], normal[j + 1], normal[j + 2]) || 1;
      sum[i / 3] += di / ni;
      sum[j / 3] += dj / nj;
      count[i / 3]++;
      count[j / 3]++;
    }
  }
  const out = new Float32Array(n);
  for (let v = 0; v < n; v++) {
    const c = count[v] ? sum[v] / count[v] : 0;
    out[v] = Math.max(0.42, 1 - Math.max(0, c) * 2.2);
  }
  return out;
}

const arrays = new Map<string, Promise<{ positions: Float32Array; indices: Uint32Array }>>();

/** A baked mesh's arrays on the page, registered with the worker once. */
export function useMesh(name: string, meshBase: string): Promise<{ positions: Float32Array; indices: Uint32Array }> {
  if (!arrays.has(name)) {
    arrays.set(
      name,
      crater()
        .registerMesh(name, meshBase)
        .then(() => meshArrays(name, meshBase)),
    );
  }
  return arrays.get(name)!;
}

/** A live plaster mesh in the plate's model space. */
export class LiveSurface {
  readonly mesh: Mesh;
  readonly uniforms: Record<string, { value: number }>;
  constructor(
    private plate: Plate,
    private group: Group,
    ink: InkOptions = {},
    doubleSided = false,
  ) {
    const { material, uniforms } = plate.liveMaterial(ink);
    if (doubleSided) material.side = DoubleSide;
    this.uniforms = uniforms;
    this.mesh = new Mesh(new BufferGeometry(), material);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = false;
    group.add(this.mesh);
  }

  /** One triangle per three indices, or three positions on a flat surface. */
  get triangleCount(): number {
    const g = this.mesh.geometry;
    return (g.index?.count ?? g.getAttribute('position')?.count ?? 0) / 3;
  }

  /** Smooth-shaded indexed mesh. */
  setIndexed(positions: Float32Array, indices: Uint32Array, attributes: Record<string, BufferAttribute> = {}) {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(positions, 3));
    g.setIndex(new BufferAttribute(indices, 1));
    g.setAttribute('aoValue', new BufferAttribute(cavity(positions, indices), 1));
    for (const [name, attribute] of Object.entries(attributes)) g.setAttribute(name, attribute);
    g.computeVertexNormals();
    this.swap(g);
  }

  /** Flat-shaded faces with optional per-face values (`perFace[name][f]`). */
  setFaces(positions: Float32Array, indices: Uint32Array, perFace: Record<string, ArrayLike<number>> = {}) {
    const faces = indices.length / 3;
    const flat = new Float32Array(faces * 9);
    for (let i = 0; i < indices.length; i++) {
      const v = indices[i] * 3;
      flat[i * 3] = positions[v];
      flat[i * 3 + 1] = positions[v + 1];
      flat[i * 3 + 2] = positions[v + 2];
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(flat, 3));
    const ao = cavity(positions, indices);
    const corner = new Float32Array(faces * 3);
    for (let i = 0; i < indices.length; i++) corner[i] = ao[indices[i]];
    g.setAttribute('aoValue', new BufferAttribute(corner, 1));
    for (const [name, values] of Object.entries(perFace)) {
      const a = new Float32Array(faces * 3);
      for (let f = 0; f < faces; f++) a[f * 3] = a[f * 3 + 1] = a[f * 3 + 2] = values[f];
      g.setAttribute(name, new BufferAttribute(a, 1));
    }
    g.computeVertexNormals();
    this.swap(g);
  }

  /** Replaces one per-face attribute of the current flat geometry. */
  updateFaces(name: string, values: ArrayLike<number>) {
    const attribute = this.mesh.geometry.getAttribute(name) as BufferAttribute | undefined;
    if (!attribute) return;
    const a = attribute.array as Float32Array;
    for (let f = 0; f < values.length; f++) a[f * 3] = a[f * 3 + 1] = a[f * 3 + 2] = values[f];
    attribute.needsUpdate = true;
    this.plate.invalidate();
  }

  /** Adds a per-face vec3 attribute (cleanup's centroid explode). */
  setFaceVectors(name: string, values: Float32Array) {
    const faces = values.length / 3;
    const a = new Float32Array(faces * 9);
    for (let f = 0; f < faces; f++) for (let k = 0; k < 3; k++) a.set(values.subarray(f * 3, f * 3 + 3), f * 9 + k * 3);
    this.mesh.geometry.setAttribute(name, new BufferAttribute(a, 3));
  }

  set visible(value: boolean) {
    this.mesh.visible = value;
  }

  private swap(g: BufferGeometry) {
    g.boundingSphere = new Sphere(new Vector3(), 4);
    this.mesh.geometry.dispose();
    this.mesh.geometry = g;
    this.plate.invalidate();
  }

  dispose() {
    this.group.remove(this.mesh);
    this.mesh.geometry.dispose();
    (this.mesh.material as { dispose(): void }).dispose();
  }
}

/**
 * Ink line segments in the plate's model space (endpoints, six floats per
 * segment): `InkLines` (lib/render/ink.ts) at a weight from the hierarchy,
 * `result` edges by default.
 */
export class LiveLines {
  readonly ink: InkLines;
  constructor(group: Group, opacity = 1, kind: InkKind = 'result', options: { overlay?: boolean } = {}) {
    this.ink = new InkLines(group, kind, opacity, options);
  }

  /** Endpoint pairs; `weight` is the count the density rule sees, for a set
   * that draws some edges more than once. */
  setSegments(endpoints: Float32Array, weight?: number) {
    this.ink.setSegments(endpoints, weight);
  }

  /** Edges as vertex-index pairs into `positions`. */
  setEdges(positions: Float32Array, pairs: Uint32Array) {
    this.ink.setEdges(positions, pairs);
  }

  set opacity(value: number) {
    this.ink.opacity = value;
  }

  set visible(value: boolean) {
    this.ink.visible = value;
  }

  dispose() {
    this.ink.dispose();
  }
}

/** Ink points (xyz per point). */
export class LivePoints {
  readonly points: Points;
  constructor(
    private group: Group,
    size = 2.2,
    overlay = false,
  ) {
    this.points = new Points(new BufferGeometry(), new PointsMaterial({
      color: INK, size, sizeAttenuation: false, transparent: true, depthTest: !overlay, depthWrite: !overlay,
    }));
    this.points.frustumCulled = false;
    // After the ink lines' rims and cores (30-32), so a rim never pales a point.
    this.points.renderOrder = 40;
    group.add(this.points);
  }

  set(positions: Float32Array) {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(positions, 3));
    this.points.geometry.dispose();
    this.points.geometry = g;
  }

  set opacity(value: number) {
    (this.points.material as PointsMaterial).opacity = value;
  }

  dispose() {
    this.group.remove(this.points);
    this.points.geometry.dispose();
    (this.points.material as PointsMaterial).dispose();
  }
}

export const smooth = (x: number) => {
  const t = Math.min(1, Math.max(0, x));
  return t * t * (3 - 2 * t);
};

/**
 * A looping one-shot: `before` (the input, marked), the run, `settle` into the
 * result, a hold, and a fade back. Under the pointer the loop stops and the
 * pointer's x scrubs between before (left) and after (right).
 */
export interface CyclePhase {
  /** Loop number (a new input each loop). */
  loop: number;
  /** 0 = before, 1 = after, eased. */
  progress: number;
  /** The run is due in this loop and has not happened yet. */
  runDue: boolean;
}

export class Cycle {
  private ran = -1;
  private loopOffset = 0;
  constructor(
    readonly period = 6,
    /** Fraction of the loop where the run happens. */
    readonly runAt = 0.28,
  ) {}

  phase(t: number, pointer: { x: number } | null): CyclePhase {
    const raw = t / this.period;
    const loop = Math.floor(raw) + this.loopOffset;
    const u = raw - Math.floor(raw);
    let progress: number;
    if (pointer) progress = smooth((pointer.x + 0.6) / 1.2);
    else if (u < this.runAt) progress = 0;
    else if (u < 0.62) progress = smooth((u - this.runAt) / (0.62 - this.runAt));
    else if (u < 0.86) progress = 1;
    else progress = 1 - smooth((u - 0.86) / 0.14);
    const runDue = this.ran !== loop && (pointer !== null || u >= this.runAt * 0.5);
    return { loop, progress, runDue };
  }

  markRan(loop: number) {
    this.ran = loop;
  }

  /** A click: the next run gets a new input now. */
  next() {
    this.loopOffset++;
  }
}

/** Deterministic pseudo-random numbers for a loop's input. */
export function rng(seed: number) {
  let s = (seed * 2654435761) >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 4294967296;
  };
}

/** Column-major 4x4 of a rotation about y and x, then a translation. */
export function pose(yaw: number, pitch: number, tx: number, ty: number, tz: number, scale = 1): Float32Array {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cx = Math.cos(pitch), sx = Math.sin(pitch);
  const k = scale;
  // R = Ry * Rx, columns scaled by k.
  return new Float32Array([
    cy * k, 0, -sy * k, 0,
    sy * sx * k, cx * k, cy * sx * k, 0,
    sy * cx * k, -sx * k, cy * cx * k, 0,
    tx, ty, tz, 1,
  ]);
}

/** Applies a column-major pose to xyz points. */
export function transformPoints(m: ArrayLike<number>, p: Float32Array): Float32Array {
  const out = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    out[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
    out[i + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    out[i + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
  }
  return out;
}

/** Shared open/close for drivers that replace the baked mesh. */
export function takeOver(plate: Plate): () => void {
  plate.setBakedMesh(false);
  plate.setBakedLines(false);
  return () => {
    plate.setBakedMesh(true);
    plate.setBakedLines(true);
  };
}

/** Unique edges of a triangle mesh as endpoint pairs; past `max` edges, only
 * the sharpest folds and the open borders (a dense scan reads as its form). */
export function wireEdges(positions: Float32Array, indices: Uint32Array, max = 2500): Float32Array {
  const vertices = positions.length / 3;
  const faces = indices.length / 3;
  const normal = new Float32Array(faces * 3);
  for (let f = 0; f < faces; f++) {
    const a = indices[f * 3] * 3, b = indices[f * 3 + 1] * 3, c = indices[f * 3 + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    normal.set([nx / len, ny / len, nz / len], f * 3);
  }
  // Per unique edge: its first face, and its fold (2 while open: a border).
  const index = new Map<number, number>();
  const edges: { a: number; b: number; face: number; fold: number }[] = [];
  for (let f = 0; f < faces; f++) {
    for (let k = 0; k < 3; k++) {
      const a = indices[f * 3 + k], b = indices[f * 3 + ((k + 1) % 3)];
      const key = a < b ? a * vertices + b : b * vertices + a;
      const i = index.get(key);
      if (i === undefined) {
        index.set(key, edges.length);
        edges.push({ a, b, face: f, fold: 2 });
      } else if (edges[i].fold === 2) {
        const o = edges[i].face * 3;
        edges[i].fold = 1 - (normal[f * 3] * normal[o] + normal[f * 3 + 1] * normal[o + 1] + normal[f * 3 + 2] * normal[o + 2]);
      }
    }
  }
  let kept = edges;
  if (edges.length > max) kept = [...edges].sort((x, y) => y.fold - x.fold).slice(0, max);
  const out = new Float32Array(kept.length * 6);
  kept.forEach((e, i) => {
    out.set(positions.subarray(e.a * 3, e.a * 3 + 3), i * 6);
    out.set(positions.subarray(e.b * 3, e.b * 3 + 3), i * 6 + 3);
  });
  return out;
}

/**
 * A subtle wireframe of an input that is not otherwise visible (a Boolean
 * cutter, a collision tool, a Minkowski operand, the state before a change):
 * thin translucent ink (`wire` weight) that fades with depth, and fainter
 * still where it passes behind the result, so it never hides it.
 */
export class LiveWire {
  readonly group: Group;
  private ink: InkLines;

  constructor(parent: Group, segments: Float32Array, opacity?: number) {
    this.group = new Group();
    this.ink = new InkLines(this.group, 'wire', 0);
    parent.add(this.group);
    this.set(segments, opacity);
  }

  /** New segments (endpoint pairs, in the wire's own space). */
  set(segments: Float32Array, opacity?: number) {
    this.ink.setSegments(segments);
    this.ink.setFadeRadius(boundingRadius(segments));
    // Denser wires are fainter, so the form reads, not the lines.
    const edges = segments.length / 6;
    this.ink.opacity = opacity ?? Math.min(0.42, Math.max(0.15, 0.42 * Math.sqrt(500 / Math.max(1, edges))));
  }

  /** Counts the wire as in front of the result within `distance` (model
   * units): for an input that lies on the result, like the part before an
   * offset, so it reads as one wire instead of flickering into dashes. */
  slack(distance: number) {
    this.ink.setSlack(distance);
  }

  /** Where the wire's origin sits in the parent's space. */
  at(x: number, y: number, z: number) {
    this.group.position.set(x, y, z);
  }

  /** A full 4x4 column-major pose in the parent's space. */
  pose(m: ArrayLike<number>) {
    this.group.matrixAutoUpdate = false;
    this.group.matrix.fromArray(m as number[]);
    this.group.matrixWorldNeedsUpdate = true;
  }

  dispose() {
    this.group.removeFromParent();
    this.ink.dispose();
  }
}

/** Radius of the bounding sphere about the box centre (three's own). */
function boundingRadius(p: Float32Array): number {
  if (p.length < 3) return 1;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < p.length; i += 3) {
    x0 = Math.min(x0, p[i]); x1 = Math.max(x1, p[i]);
    y0 = Math.min(y0, p[i + 1]); y1 = Math.max(y1, p[i + 1]);
    z0 = Math.min(z0, p[i + 2]); z1 = Math.max(z1, p[i + 2]);
  }
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2;
  let r = 0;
  for (let i = 0; i < p.length; i += 3) r = Math.max(r, (p[i] - cx) ** 2 + (p[i + 1] - cy) ** 2 + (p[i + 2] - cz) ** 2);
  return Math.sqrt(r) || 1;
}

/**
 * Plane sections of a triangle mesh as endpoint pairs: `counts[k]` evenly
 * spaced cuts across the bounds along axis k (x, y, z). A smooth part with
 * no creases reads as its shape this way, in whole contour rings, where a
 * subset of its edges would only be broken texture.
 */
export function sectionWire(positions: Float32Array, indices: Uint32Array, counts: [number, number, number] = [6, 10, 6]): Float32Array {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], positions[i]);
    hi[i % 3] = Math.max(hi[i % 3], positions[i]);
  }
  const out: number[] = [];
  const d = [0, 0, 0];
  for (let axis = 0; axis < 3; axis++) {
    const n = counts[axis];
    const span = hi[axis] - lo[axis];
    if (!(span > 0)) continue;
    for (let c = 1; c <= n; c++) {
      // Cuts sit strictly inside the bounds, off any vertex-aligned level.
      const level = lo[axis] + (span * (c - 0.5)) / n + span * 1e-6;
      for (let f = 0; f < indices.length; f += 3) {
        for (let k = 0; k < 3; k++) d[k] = positions[indices[f + k] * 3 + axis] - level;
        if ((d[0] > 0 && d[1] > 0 && d[2] > 0) || (d[0] < 0 && d[1] < 0 && d[2] < 0)) continue;
        for (let k = 0; k < 3; k++) {
          const a = k;
          const b = (k + 1) % 3;
          if (d[a] > 0 === d[b] > 0) continue;
          const t = d[a] / (d[a] - d[b]);
          const pa = indices[f + a] * 3;
          const pb = indices[f + b] * 3;
          for (let j = 0; j < 3; j++) out.push(positions[pa + j] + (positions[pb + j] - positions[pa + j]) * t);
        }
      }
    }
  }
  // Each straddling triangle gave exactly two crossings: one segment.
  return new Float32Array(out);
}

/** A UV sphere's wire (rings and meridians) of `radius`, as endpoint pairs. */
export function sphereWire(radius: number, segments = 24, rings = 12): Float32Array {
  const out: number[] = [];
  const at = (lat: number, lon: number) => [radius * Math.cos(lat) * Math.cos(lon), radius * Math.sin(lat), radius * Math.cos(lat) * Math.sin(lon)];
  for (let r = 1; r < rings; r++) {
    const lat = -Math.PI / 2 + (Math.PI * r) / rings;
    for (let s = 0; s < segments; s++) out.push(...at(lat, (2 * Math.PI * s) / segments), ...at(lat, (2 * Math.PI * (s + 1)) / segments));
  }
  for (let s = 0; s < segments; s++) {
    const lon = (2 * Math.PI * s) / segments;
    for (let r = 0; r < rings; r++) out.push(...at(-Math.PI / 2 + (Math.PI * r) / rings, lon), ...at(-Math.PI / 2 + (Math.PI * (r + 1)) / rings, lon));
  }
  return new Float32Array(out);
}

export { InkLines, INK_KINDS, type InkKind } from '../lib/render/ink';
