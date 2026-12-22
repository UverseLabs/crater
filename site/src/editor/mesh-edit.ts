// Edit mode: which vertices, edges or faces of one object are selected, how
// they look, and how the pointer finds them.
import { Matrix4, Vector3 } from 'three';
import { segments } from '../tools/mesh';
import type { MeshData } from '../tools/types';
import type { Item, Viewport } from '../tools/viewport';
import { Dots } from './dots';
import type { SceneObject } from './scene';
import { Topology } from './topology';

export type Element = 'vertex' | 'edge' | 'face';

export class MeshEdit {
  topology: Topology;
  mode: Element;
  /** Ids of what the mode says. */
  chosen = new Set<number>();
  private dots = new Dots();

  constructor(
    private view: Viewport,
    readonly item: Item,
    public object: SceneObject,
    mode: Element,
  ) {
    this.mode = mode;
    this.topology = new Topology(object.mesh);
    item.group.add(this.dots.points);
    item.editing = this.topology.visibleEdges();
    this.show();
  }

  /** A new mesh for the same object: after an edit, or after undo. */
  adopt(object: SceneObject, faces?: Set<number>, vertices?: Set<number>) {
    const before = this.topology;
    const changed = object.mesh !== this.object.mesh;
    this.object = object;
    if (changed) this.topology = new Topology(object.mesh);
    if (faces || vertices) this.choose(faces ?? this.topology.facesOf(vertices!, true), vertices ?? this.topology.verticesOf(faces!));
    // The same corners, only elsewhere: the selection still means the same.
    else if (before.faceCount !== this.topology.faceCount || before.vertexCount !== this.topology.vertexCount || before.edgeCount !== this.topology.edgeCount) this.chosen.clear();
    if (changed) this.item.editing = this.topology.visibleEdges();
    this.show();
  }

  private choose(faces: Set<number>, vertices: Set<number>) {
    this.chosen = this.mode === 'face' ? faces : this.mode === 'vertex' ? vertices : this.edgesWithin(vertices);
  }

  private edgesWithin(vertices: Set<number>) {
    const { edges, edgeCount, diagonal } = this.topology;
    const out = new Set<number>();
    for (let e = 0; e < edgeCount; e++) if (!diagonal[e] && vertices.has(edges[e * 2]) && vertices.has(edges[e * 2 + 1])) out.add(e);
    return out;
  }

  /** The vertices that move with the selection. */
  vertices(): Set<number> {
    if (this.mode === 'vertex') return this.chosen;
    if (this.mode === 'face') return this.topology.verticesOf(this.chosen);
    const out = new Set<number>();
    for (const e of this.chosen) out.add(this.topology.edges[e * 2]).add(this.topology.edges[e * 2 + 1]);
    return out;
  }

  /** The faces of the selection: those with all corners in it. */
  faces(): Set<number> {
    return this.mode === 'face' ? this.chosen : this.topology.facesOf(this.vertices(), true);
  }

  /** The faces that go when the selection is deleted. */
  touched(): Set<number> {
    if (this.mode === 'face') return this.chosen;
    if (this.mode === 'vertex') return this.topology.facesOf(this.chosen, false);
    const out = new Set<number>();
    for (const e of this.chosen) for (const f of [this.topology.edgeFaces[e * 2], this.topology.edgeFaces[e * 2 + 1]]) if (f >= 0) for (const g of this.topology.faceAt(f)) out.add(g);
    return out;
  }

  setMode(mode: Element) {
    const [faces, vertices] = [this.faces(), this.vertices()];
    this.mode = mode;
    this.choose(new Set(faces), new Set(vertices));
    this.show();
  }

  get total() {
    const t = this.topology;
    return this.mode === 'vertex' ? t.vertexCount : this.mode === 'face' ? t.faceCount : t.edgeCount;
  }

  // ----------------------------------------------------------- selecting

  all() {
    this.chosen = new Set(Array.from({ length: this.total }, (_, i) => i).filter((i) => this.mode !== 'edge' || !this.topology.diagonal[i]));
    this.show();
  }
  none() {
    this.chosen = new Set();
    this.show();
  }
  invert() {
    const old = this.chosen;
    this.all();
    this.chosen = new Set([...this.chosen].filter((i) => !old.has(i)));
    this.show();
  }
  linked() {
    const t = this.topology;
    const faces = t.linked(this.touched());
    this.choose(faces, t.verticesOf(faces));
    this.show();
  }
  grow() {
    const t = this.topology;
    const faces = t.facesOf(this.vertices(), false);
    this.choose(faces, t.verticesOf(faces));
    this.show();
  }
  openEdges() {
    const open = this.topology.openVertices();
    if (this.mode === 'face') this.mode = 'edge';
    this.choose(new Set(), open);
    if (this.mode === 'edge') this.chosen = new Set([...this.chosen].filter((e) => this.topology.edgeFaces[e * 2 + 1] < 0));
    this.show();
  }

  /** Selects what is under the pointer. */
  click(x: number, y: number, add: boolean, whole = false) {
    const found = this.find(x, y, whole);
    if (!add) this.chosen = new Set(found);
    else {
      const next = new Set(this.chosen);
      const drop = found.length > 0 && found.every((i) => next.has(i)) && !whole;
      for (const i of found) drop ? next.delete(i) : next.add(i);
      this.chosen = next;
    }
    this.show();
  }

  private find(x: number, y: number, whole: boolean): number[] {
    const t = this.topology;
    const hit = this.view.pick(x, y, [this.item]);
    if (this.mode === 'face') return hit ? [...(whole ? t.flatAround(hit.face) : t.faceAt(hit.face))] : [];
    const eye = this.view.camera.position;
    const limit = hit ? hit.point.distanceTo(eye) : Infinity;
    const { screen, depth } = this.projected();
    if (this.mode === 'vertex') {
      let best = 18 * 18;
      let found = -1;
      for (let v = 0; v < t.vertexCount; v++) {
        const d = (screen[v * 2] - x) ** 2 + (screen[v * 2 + 1] - y) ** 2;
        // Not through the model: a little behind the hit is still its own surface.
        if (d >= best || depth[v] > limit * 1.02 + 1e-6) continue;
        best = d;
        found = v;
      }
      return found < 0 ? [] : [found];
    }
    const near = hit ? [...t.faceAt(hit.face)].flatMap((f) => [0, 1, 2].map((k) => t.faceEdges[f * 3 + k])) : Array.from({ length: t.edgeCount }, (_, e) => e);
    let best = 16;
    let found = -1;
    for (const e of near) {
      if (t.diagonal[e]) continue;
      const [a, b] = [t.edges[e * 2] * 2, t.edges[e * 2 + 1] * 2];
      const [dx, dy] = [screen[b] - screen[a], screen[b + 1] - screen[a + 1]];
      const s = Math.max(0, Math.min(1, ((x - screen[a]) * dx + (y - screen[a + 1]) * dy) / (dx * dx + dy * dy || 1)));
      const d = Math.hypot(screen[a] + dx * s - x, screen[a + 1] + dy * s - y);
      if (d < best) [best, found] = [d, e];
    }
    return found < 0 ? [] : [found];
  }

  /** Every vertex in canvas pixels, and its distance from the eye. */
  private projected() {
    const { width, height } = this.view.size;
    const camera = this.view.camera;
    const world = this.item.group.matrixWorld;
    const m = new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(world).elements;
    const eye = camera.position.clone().applyMatrix4(world.clone().invert());
    const p = this.topology.mesh.positions;
    const n = this.topology.vertexCount;
    const screen = new Float32Array(n * 2);
    const depth = new Float32Array(n);
    // Distances in the object's space, brought to the world's by its size.
    const scale = Math.cbrt(Math.abs(world.determinant())) || 1;
    for (let v = 0; v < n; v++) {
      const [x, y, z] = [p[v * 3], p[v * 3 + 1], p[v * 3 + 2]];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      screen[v * 2] = w > 0 ? ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w / 2 + 0.5) * width : -1e6;
      screen[v * 2 + 1] = w > 0 ? (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w / 2) * height : -1e6;
      depth[v] = Math.hypot(x - eye.x, y - eye.y, z - eye.z) * scale;
    }
    return { screen, depth };
  }

  /** Selects what lies in a rectangle; `through` also takes the far side. */
  box(x0: number, y0: number, x1: number, y1: number, add: boolean, through: boolean) {
    const t = this.topology;
    const { screen } = this.projected();
    const inside = (v: number) => screen[v * 2] >= x0 && screen[v * 2] <= x1 && screen[v * 2 + 1] >= y0 && screen[v * 2 + 1] <= y1;
    const facing = new Uint8Array(t.faceCount);
    const world = this.item.group.matrixWorld;
    const mirrored = world.determinant() < 0;
    for (let f = 0; f < t.faceCount; f++) {
      const [a, b, c] = [0, 1, 2].map((k) => t.mesh.indices[f * 3 + k] * 2);
      const area = (screen[b] - screen[a]) * (screen[c + 1] - screen[a + 1]) - (screen[b + 1] - screen[a + 1]) * (screen[c] - screen[a]);
      facing[f] = through || (mirrored ? area > 0 : area < 0) ? 1 : 0;
    }
    const seen = new Uint8Array(t.vertexCount);
    for (let i = 0; i < t.mesh.indices.length; i++) if (facing[(i / 3) | 0]) seen[t.mesh.indices[i]] = 1;
    const next = new Set(add ? this.chosen : []);
    if (this.mode === 'vertex') {
      for (let v = 0; v < t.vertexCount; v++) if (seen[v] && inside(v)) next.add(v);
    } else if (this.mode === 'edge') {
      for (let e = 0; e < t.edgeCount; e++) if (!t.diagonal[e] && seen[t.edges[e * 2]] && seen[t.edges[e * 2 + 1]] && inside(t.edges[e * 2]) && inside(t.edges[e * 2 + 1])) next.add(e);
    } else {
      for (let f = 0; f < t.faceCount; f++) if (facing[f] && [0, 1, 2].every((k) => inside(t.mesh.indices[f * 3 + k]))) next.add(f);
    }
    this.chosen = next;
    this.show();
  }

  // ------------------------------------------------------------- moving

  /** How much each vertex follows: 1 for the selection, less around it within `radius` along the surface. */
  weights(radius: number): Float32Array {
    const t = this.topology;
    const p = t.mesh.positions;
    const far = new Float32Array(t.vertexCount).fill(Infinity);
    for (const v of this.vertices()) far[v] = 0;
    if (radius > 0) {
      const length = new Float32Array(t.edgeCount);
      for (let e = 0; e < t.edgeCount; e++) {
        const [a, b] = [t.edges[e * 2] * 3, t.edges[e * 2 + 1] * 3];
        length[e] = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
      }
      for (let round = 0, moved = true; moved && round < 200; round++) {
        moved = false;
        for (let e = 0; e < t.edgeCount; e++) {
          const [a, b] = [t.edges[e * 2], t.edges[e * 2 + 1]];
          if (far[a] + length[e] < far[b] && far[a] + length[e] < radius) (far[b] = far[a] + length[e]), (moved = true);
          else if (far[b] + length[e] < far[a] && far[b] + length[e] < radius) (far[a] = far[b] + length[e]), (moved = true);
        }
      }
    }
    return far.map((d) => (d === 0 ? 1 : d < radius ? (1 - (d / radius) ** 2) ** 2 : 0));
  }

  /** The mesh with its selection moved by a world transform. */
  moved(delta: Matrix4, weights: Float32Array): MeshData {
    const world = new Matrix4().fromArray(this.object.matrix);
    const m = world.clone().invert().multiply(delta).multiply(world).elements;
    const old = this.topology.mesh.positions;
    const positions = old.slice();
    for (let v = 0; v < weights.length; v++) {
      const w = weights[v];
      if (!w) continue;
      const [x, y, z] = [old[v * 3], old[v * 3 + 1], old[v * 3 + 2]];
      for (let k = 0; k < 3; k++) positions[v * 3 + k] += w * (m[k] * x + m[k + 4] * y + m[k + 8] * z + m[k + 12] - old[v * 3 + k]);
    }
    return { positions, indices: this.topology.mesh.indices };
  }

  middle(): Vector3 {
    const out = new Vector3();
    const list = this.vertices();
    for (const v of list) out.add(new Vector3().fromArray(this.topology.mesh.positions, v * 3));
    return out.divideScalar(list.size || 1).applyMatrix4(new Matrix4().fromArray(this.object.matrix));
  }

  // ------------------------------------------------------------- showing

  /** Draws the selection, on `mesh` while it is being moved. */
  show(mesh: MeshData = this.topology.mesh) {
    const t = this.topology;
    this.dots.points.visible = this.mode === 'vertex';
    if (this.mode === 'vertex') this.dots.set(mesh.positions, this.chosen);
    const lines: number[] = [];
    if (this.mode === 'edge') for (const e of this.chosen) lines.push(t.edges[e * 2], t.edges[e * 2 + 1]);
    if (this.mode === 'face') {
      // The rim of the selected faces.
      for (const f of this.chosen) {
        for (let k = 0; k < 3; k++) {
          const e = t.faceEdges[f * 3 + k];
          const other = t.edgeFaces[e * 2] === f ? t.edgeFaces[e * 2 + 1] : t.edgeFaces[e * 2];
          if (other < 0 || !this.chosen.has(other)) lines.push(t.edges[e * 2], t.edges[e * 2 + 1]);
        }
      }
    }
    this.item.ink.setSegments(segments(mesh, new Uint32Array(lines)));
    if (mesh === t.mesh) {
      const tone = this.mode === 'face' && this.chosen.size ? new Float32Array(t.faceCount).fill(1) : undefined;
      if (tone) for (const f of this.chosen) tone[f] = -0.5;
      this.item.setTone(tone);
    }
    this.view.invalidate();
  }

  leave() {
    this.dots.points.removeFromParent();
    this.item.editing = undefined;
    this.item.ink.setSegments(new Float32Array());
    this.item.setTone(undefined);
  }
}
