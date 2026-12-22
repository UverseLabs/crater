// The modifiers of every object, calculated. Each step works on the result of
// the one before it and is kept, so a change recalculates only what follows
// it, and undo, redo and reordering show at once what was there before.
//
// The steps see the object at its size in the scene but without its place and
// turn: lengths mean what they say, and moving an object costs nothing.
import { Matrix4 } from 'three';
import { frame, isIdentity, tidy } from '../tools/frame';
import type { ParamSpec } from '../live/params';
import { toolById } from '../tools/catalog';
import { Cancelled, engine, friendly } from '../tools/engine';
import { keepLook, wantsLook } from '../tools/look';
import { transformed } from '../tools/mesh';
import { ops, type Input } from '../tools/ops';
import { isClosed, type Facts, type MeshData } from '../tools/types';
import { Working } from '../tools/working';
import type { Modifier, SceneObject } from './scene';

/** One finished modifier. */
export interface Step {
  /** What it leaves for the next one; its own input when it could not work. */
  mesh: MeshData;
  /** To look at instead (hollow, cut open). */
  preview?: MeshData;
  specs: ParamSpec[];
  note?: string;
  ms: number;
  error?: string;
  /** Which of the two objects is not watertight. */
  open?: 'first' | 'second';
}

interface Need {
  object: number;
  modifier: Modifier;
  mesh: MeshData;
  /** The second object where it is; not made for an operation that places it itself. */
  other?: MeshData;
  /** The second object before it was moved into place: the same facts, already known. */
  source?: MeshData;
  /** For an operation that places it: the object at its size, and place and turn. */
  tool?: MeshData;
  at?: number[];
  key: string;
}

interface Result {
  mesh: MeshData;
  view: MeshData;
  /** The end of the stack as a next modifier would see it. */
  end: MeshData;
}

/** A small memory per mesh that never drops what the current pass uses. */
class Kept<T> {
  private maps = new WeakMap<MeshData, Map<string, { value: T; pass: number }>>();
  constructor(private limit: number) {}
  get(mesh: MeshData, key: string, pass: number): T | undefined {
    const entry = this.maps.get(mesh)?.get(key);
    if (entry) entry.pass = pass;
    return entry?.value;
  }
  set(mesh: MeshData, key: string, value: T, pass: number): T {
    let map = this.maps.get(mesh);
    if (!map) this.maps.set(mesh, (map = new Map()));
    map.delete(key);
    map.set(key, { value, pass });
    for (const [k, entry] of map) if (map.size > this.limit && entry.pass !== pass) map.delete(k);
    return value;
  }
}

export const active = (o: SceneObject) => (o.modifiers ?? []).filter((m) => m.on);

export class Stack {
  private steps = new Kept<Step>(8);
  private moved = new Kept<MeshData>(4);
  private ids = new WeakMap<MeshData, number>();
  private nextId = 1;
  private pass = 0;
  private results = new Map<number, Result>();
  private known = new Map<string, Step>();
  private busy = false;
  private stale = false;
  private stopping = false;
  private waiting: (() => void)[] = [];
  /** What is being calculated now. */
  running?: Need & { since: number };
  /** How long the operations of the last round took, and which they were. */
  spent = { ms: 0, ops: [] as string[] };
  /** Where objects are while the pointer still moves them. */
  private live?: Map<number, number[]>;

  constructor(
    private objects: () => readonly SceneObject[],
    private factsOf: (mesh: MeshData) => Promise<Facts>,
    private tell: {
      /** Some results are new. */
      changed: () => void;
      progress: (object: number, modifier: number, text: string, bar: HTMLElement) => void;
      /** The visitor stopped this one. */
      stopped: (object: number, modifier: number) => void;
    },
  ) {}

  /** The object with its modifiers, in its own space. */
  mesh(o: SceneObject): MeshData {
    return active(o).length ? (this.results.get(o.id)?.mesh ?? o.mesh) : o.mesh;
  }
  /** The same to look at. */
  view(o: SceneObject): MeshData {
    return active(o).length ? (this.results.get(o.id)?.view ?? o.mesh) : o.mesh;
  }
  step(o: SceneObject, m: Modifier): Step | undefined {
    return this.known.get(`${o.id}/${m.id}`);
  }

  /** What a next modifier of this object would work on. */
  async inputFor(o: SceneObject): Promise<Input> {
    await this.settled();
    const mesh = this.walk(o, this.objects()).result?.end ?? o.mesh;
    return { mesh, facts: await this.factsOf(mesh) };
  }

  /** The object after its first `count` modifiers, in its own space. */
  async upTo(o: SceneObject, count: number): Promise<MeshData> {
    await this.settled();
    const { result } = this.walk({ ...o, modifiers: o.modifiers!.slice(0, count) }, this.objects());
    return result?.mesh ?? o.mesh;
  }

  /** Objects another one uses as its tool: a part of the work, not of the result. */
  helpers(): Set<number> {
    const all = this.objects();
    return new Set(all.flatMap((o) => active(o).flatMap((m) => (m.target !== undefined && all.some((x) => x.id === m.target) ? [m.target] : []))));
  }

  /** Whether `a` needs the result of `b`. */
  uses(a: SceneObject, b: SceneObject, seen = new Set<number>()): boolean {
    if (seen.has(a.id)) return false;
    seen.add(a.id);
    return (a.modifiers ?? []).some((m) => {
      if (m.target === undefined) return false;
      const t = this.objects().find((o) => o.id === m.target);
      return !!t && (t.id === b.id || this.uses(t, b, seen));
    });
  }

  get dragging() {
    return !!this.live;
  }

  settled(): Promise<void> {
    return this.busy ? new Promise((resolve) => this.waiting.push(resolve)) : Promise.resolve();
  }

  /** While the pointer drags: the results follow, as fast as they can. */
  drag(matrices?: Map<number, number[]>) {
    if (!matrices && !this.live) return;
    this.live = matrices;
    if (this.objects().some((o) => active(o).length)) this.update();
  }

  stop() {
    this.stopping = true;
    engine.cancel();
  }

  /** Call after every change of the scene. */
  update() {
    const all = this.snapshot();
    this.publish(all);
    if (!this.busy) return void this.work();
    this.stale = true;
    // A long calculation that nobody waits for any more.
    const { running } = this;
    if (running && performance.now() - running.since > 1500 && !all.some((o) => this.walk(o, all).need?.key === running.key)) engine.cancel();
  }

  private snapshot(): readonly SceneObject[] {
    const { live } = this;
    return live ? this.objects().map((o) => (live.has(o.id) ? { ...o, matrix: live.get(o.id)! } : o)) : this.objects();
  }

  private async work() {
    if (!this.snapshot().some((o) => active(o).length)) return;
    this.busy = true;
    do {
      const again = this.stale;
      this.stale = false;
      this.pass++;
      const all = this.snapshot();
      // The round before ended with an older scene on show. All of this one may be known
      // already, and then nothing below would show it.
      if (again) this.publish(all);
      const start = performance.now();
      const spent = { ms: 0, ops: [] as string[] };
      for (;;) {
        const need = all.map((o) => this.walk(o, all).need).find(Boolean);
        if (!need) break;
        try {
          await this.calculate(need);
          await this.look(all);
          spent.ms += this.steps.get(need.mesh, need.key, this.pass)?.ms ?? 0;
          spent.ops.push(need.modifier.op);
          this.spent = spent;
        } catch {
          // Only a stop gets here. Whoever asked for something else gets it in the next round.
          this.stale = true;
          if (this.stopping) this.tell.stopped(need.object, need.modifier.id);
          this.stopping = false;
          break;
        }
        this.publish(all);
        // During a drag every round is finished, or a long stack would never show.
        if (this.stale && performance.now() - start > 1500) break;
      }
    } while (this.stale);
    this.busy = false;
    for (const resolve of this.waiting.splice(0)) resolve();
    this.tell.changed();
  }

  /** What the view draws for new results, made in the worker while the page goes on. */
  private async look(all: readonly SceneObject[]) {
    for (const o of all) {
      if (!active(o).length) continue;
      const view = this.walk(o, all).result?.view;
      if (!view || view === this.results.get(o.id)?.view || !wantsLook(view)) continue;
      keepLook(view, (await engine.call('look', { mesh: view })).value);
    }
  }

  private publish(all: readonly SceneObject[]) {
    for (const id of this.results.keys()) if (!all.some((o) => o.id === id)) this.results.delete(id);
    for (const k of this.known.keys()) if (!all.some((o) => o.modifiers?.some((m) => k === `${o.id}/${m.id}`))) this.known.delete(k);
    for (const o of all) {
      if (!o.modifiers?.length) {
        this.results.delete(o.id);
        continue;
      }
      const { result, steps } = this.walk(o, all);
      for (const [m, step] of steps) this.known.set(`${o.id}/${m}`, step);
      if (result) this.results.set(o.id, result);
    }
    this.tell.changed();
  }

  /** Follows a stack through what is already calculated, up to the first gap. */
  private walk(o: SceneObject, all: readonly SceneObject[], trail: number[] = []): { result?: Result; need?: Need; steps: Map<number, Step> } {
    const { inverse, size, back } = frame(o.matrix);
    const same = isIdentity(size);
    const start = same ? o.mesh : this.place(o.mesh, size);
    const steps = new Map<number, Step>();
    let mesh = start;
    let preview: MeshData | undefined;
    for (const m of active(o)) {
      let other: MeshData | undefined;
      let source: MeshData | undefined;
      let between: number[] | undefined;
      let tool: MeshData | undefined;
      let at: number[] | undefined;
      if (toolById.get(m.op)!.pair) {
        const t = all.find((x) => x.id === m.target);
        if (!t || t.id === o.id || trail.includes(t.id)) {
          steps.set(m.id, { mesh, specs: [], ms: 0, error: 'Choose a second object.' });
          continue;
        }
        const inner = this.walk(t, all, [...trail, o.id]);
        if (!inner.result) return { need: inner.need, steps };
        source = inner.result.mesh;
        between = tidy(inverse.clone().multiply(new Matrix4().fromArray(t.matrix)));
        if (isIdentity(between)) other = source;
        else if (m.op !== 'boolean') other = this.place(source, between);
        else {
          // A Boolean places its tool itself, and is much faster when only place and turn
          // are new. A stretch it cannot do; that one stays the same during a move.
          const own = frame(t.matrix);
          tool = isIdentity(own.size) ? source : this.place(source, own.size);
          at = tidy(inverse.clone().multiply(own.rigid));
        }
      }
      const key = `${m.op} ${JSON.stringify(m.values)} ${this.id(mesh)} ${source ? `${this.id(source)} ${between}` : ''}`;
      const step = this.steps.get(mesh, key, this.pass);
      if (!step) return { need: { object: o.id, modifier: m, mesh, other, source, tool, at, key }, steps };
      steps.set(m.id, step);
      mesh = step.mesh;
      preview = step.preview;
    }
    const own = (x: MeshData) => (x === start ? o.mesh : same ? x : this.place(x, back()));
    return { result: { mesh: own(mesh), view: own(preview ?? mesh), end: mesh }, steps };
  }

  private id(mesh: MeshData): number {
    let id = this.ids.get(mesh);
    if (!id) this.ids.set(mesh, (id = this.nextId++));
    return id;
  }

  private place(mesh: MeshData, matrix: ArrayLike<number>): MeshData {
    const key = Array.from(matrix).join();
    return this.moved.get(mesh, key, this.pass) ?? this.moved.set(mesh, key, transformed(mesh, matrix), this.pass);
  }

  private async calculate(need: Need) {
    const { mesh, other, source, tool, at, modifier, object, key } = need;
    this.running = { ...need, since: performance.now() };
    const def = ops[modifier.op];
    const work = new Working(modifier.op, source ? [mesh, source] : [mesh], (text, bar) => this.tell.progress(object, modifier.id, text, bar));
    let step: Step = { mesh, specs: [], ms: 0 };
    try {
      const input: Input = { mesh, facts: await this.factsOf(mesh) };
      if (source) input.other = { mesh: other ?? source, facts: await this.factsOf(source), ...(tool ? { source: tool, matrix: at } : {}) };
      step.specs = def.params(input);
      const open = def.closed && !isClosed(input.facts) ? 'first' : def.closed === 'both' && !isClosed(input.other!.facts) ? 'second' : undefined;
      if (open) step = { ...step, open, error: 'needs a watertight model.' };
      else {
        const values = { ...Object.fromEntries(step.specs.map((s) => [s.key, s.value])), ...modifier.values };
        const { mesh: result, preview, note, ms } = await def.run(input, values);
        work.end(ms);
        step = { ...step, mesh: result!, preview, note, ms };
      }
    } catch (error) {
      if (error instanceof Cancelled) throw error;
      step.error = friendly(error);
    } finally {
      work.end();
      this.running = undefined;
    }
    this.steps.set(mesh, key, step, this.pass);
  }
}
