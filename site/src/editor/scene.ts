// The scene and its history. States are never changed, only replaced, so undo
// keeps old ones and meshes that did not change are shared between them.
import type { ParamValues } from '../live/params';
import type { MeshData } from '../tools/types';
import type { Unit } from '../tools/units';

/** An operation that stays editable: it works on the result of the ones before it. */
export interface Modifier {
  /** Unique within its object. */
  id: number;
  op: string;
  values: ParamValues;
  on: boolean;
  /** The second object of a Boolean or a Minkowski sum. */
  target?: number;
}

export interface SceneObject {
  id: number;
  name: string;
  /** Without the modifiers. What the view shows comes from stack.ts. */
  mesh: MeshData;
  modifiers?: readonly Modifier[];
  /** Column-major, object to world. */
  matrix: number[];
  visible: boolean;
}

export interface State {
  objects: readonly SceneObject[];
  /** Ids; the last one is the active object. */
  selected: readonly number[];
  /** What one unit of the numbers is. */
  unit: Unit;
}

/** An object from a file or the clipboard. Its id, if any, is only what targets refer to. */
export type Loose = Omit<SceneObject, 'id'> & { id?: number };

export const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const STEPS = 200;
const BYTES = 768 * 1024 * 1024;

export class Scene {
  private history: { label: string; state: State; merge?: string; time?: number }[] = [{ label: '', state: { objects: [], selected: [], unit: 'mm' } }];
  private at = 0;
  private nextId = 1;
  /** Told about every new state; `content` is false when only the selection changed. */
  onChange: (content: boolean) => void = () => {};

  get state(): State {
    return this.history[this.at].state;
  }
  get objects() {
    return this.state.objects;
  }
  get selection(): SceneObject[] {
    return this.state.selected.map((id) => this.get(id)!).filter(Boolean);
  }
  get active(): SceneObject | undefined {
    return this.selection.at(-1);
  }
  get(id: number) {
    return this.objects.find((o) => o.id === id);
  }
  get undoLabel() {
    return this.at > 0 ? this.history[this.at].label : undefined;
  }
  get redoLabel() {
    return this.history[this.at + 1]?.label;
  }

  /** Starts over with these objects, without a way back. */
  reset(objects: Loose[], selected = 0, unit: Unit = 'mm') {
    const list = this.adopt(objects, false);
    this.history = [{ label: '', state: { objects: list, selected: list.slice(0, selected).map((o) => o.id), unit } }];
    this.at = 0;
    this.onChange(true);
  }

  /** New ids; targets among the same objects follow, others stay or, in a new scene, go. */
  private adopt(objects: Loose[], keep: boolean): SceneObject[] {
    const list = objects.map((o) => ({ ...o, id: this.nextId++ }));
    const ids = new Map(objects.map((o, i) => [o.id, list[i].id]));
    return list.map((o) => (o.modifiers?.length ? { ...o, modifiers: o.modifiers.map((m) => (m.target === undefined ? m : { ...m, target: ids.get(m.target) ?? (keep ? m.target : undefined) })) } : o));
  }

  /** Changes with the same `merge` in quick succession (a slider on the move) are one step. */
  commit(label: string, next: Partial<State>, merge?: string) {
    const last = this.history[this.at];
    const time = performance.now();
    const state = { ...this.state, ...next };
    this.history.length = this.at + 1;
    if (merge && last.merge === merge && time - last.time! < 1000) this.history[this.at] = { ...last, state, time };
    else {
      this.history.push({ label, state, merge, time });
      this.at++;
    }
    this.trim();
    this.onChange(true);
  }

  /** Forgets the oldest steps when there are too many or their meshes take too much memory. */
  private trim() {
    const seen = new Set<MeshData>();
    let bytes = 0;
    let first = this.history.length;
    while (first > 0 && this.history.length - first < STEPS) {
      for (const { mesh } of this.history[first - 1].state.objects) {
        if (seen.has(mesh)) continue;
        seen.add(mesh);
        bytes += mesh.positions.byteLength + mesh.indices.byteLength;
      }
      // The step before stays reachable, however large.
      if (bytes > BYTES && this.history.length - first >= 2) break;
      first--;
    }
    this.history.splice(0, first);
    this.at -= first;
  }

  /** Selecting is not a step of its own. */
  select(ids: readonly number[]) {
    if (ids.length === this.state.selected.length && ids.every((id, i) => id === this.state.selected[i])) return;
    this.history[this.at] = { ...this.history[this.at], state: { ...this.state, selected: ids } };
    this.onChange(false);
  }

  undo() {
    if (this.at > 0) this.go(this.at - 1);
  }
  redo() {
    if (this.at < this.history.length - 1) this.go(this.at + 1);
  }
  private go(at: number) {
    this.at = at;
    this.onChange(true);
  }

  add(label: string, objects: (Omit<Loose, 'matrix' | 'visible'> & Partial<SceneObject>)[]): SceneObject[] {
    const list = this.adopt(objects.map((o) => ({ matrix: IDENTITY, visible: true, ...o })), true);
    for (const o of list) o.name = this.free(o.name);
    this.commit(label, { objects: [...this.objects, ...list], selected: list.map((o) => o.id) });
    return list;
  }

  update(label: string, changes: Map<number, Partial<SceneObject>>, merge?: string) {
    this.commit(label, { objects: this.objects.map((o) => (changes.has(o.id) ? { ...o, ...changes.get(o.id) } : o)) }, merge);
  }

  /** Puts `parts` in the place of one object, and removes others. The first part keeps its id, so what refers to it still does. */
  replace(label: string, id: number, parts: Omit<SceneObject, 'id'>[], remove: number[] = []) {
    const list = parts.map((p, i) => ({ ...p, id: i ? this.nextId++ : id }));
    this.commit(label, { objects: this.objects.flatMap((o) => (o.id === id ? list : remove.includes(o.id) ? [] : [o])), selected: list.map((o) => o.id) });
  }

  remove(ids: readonly number[]) {
    this.commit('Delete', { objects: this.objects.filter((o) => !ids.includes(o.id)), selected: [] });
  }

  /** “Cube”, “Cube 2”, “Cube 3” … */
  private free(name: string): string {
    const taken = new Set(this.objects.map((o) => o.name));
    if (!taken.has(name)) return name;
    const base = name.replace(/ \d+$/, '');
    for (let i = 2; ; i++) if (!taken.has(`${base} ${i}`)) return `${base} ${i}`;
  }
}
