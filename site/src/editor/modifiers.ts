// The list of an object's modifiers: a card each, in the order they work.
// Cards stay the same elements while their settings change, so a slider that
// is being dragged is never replaced under the pointer.
import type { ParamSpec, ParamValues } from '../live/params';
import { toolById } from '../tools/catalog';
import { icon } from '../tools/icons';
import { duration, MODIFIERS } from '../tools/ops';
import { $, element, iconButton, Options, sayIn, showMenu, type MenuEntry } from '../tools/ui';
import type { Modifier, SceneObject } from './scene';
import type { Stack } from './stack';

export interface ModifierHost {
  stack: Stack;
  change: (label: string, object: number, modifiers: Modifier[], merge?: string) => void;
  add: (op: string) => void;
  apply: (object: number, count: number) => void;
  /** Puts a repair before the one that needs a closed model. */
  repair: (object: number, modifier: Modifier, which: 'first' | 'second') => void;
  swap: (object: number, modifier: Modifier) => void;
  /** What the second object can be. */
  partners: (object: SceneObject) => SceneObject[];
}

interface Card {
  el: HTMLElement;
  id: number;
  eye: HTMLButtonElement;
  name: HTMLButtonElement;
  body: HTMLElement;
  select?: HTMLSelectElement;
  settings: HTMLElement;
  options?: Options;
  /** The specs the controls were made from. */
  shape: string;
  status: HTMLElement;
}

export class Modifiers {
  readonly el = element('div', 'modifiers');
  private list = element('ol', 'modifier-list');
  private empty = element('p', 'tool-status', 'Modifiers change the shape and keep the mesh. Reorder them, switch them off or remove them at any time.');
  private cards = new Map<number, Card>();
  private object?: SceneObject;
  private folded = new Set<string>();

  constructor(private host: ModifierHost) {
    const add = element('button', 'button button--line modifier-add', 'Add a modifier');
    add.type = 'button';
    add.addEventListener('click', () => showMenu(add, this.addMenu()));
    this.el.append(this.empty, this.list, add);
  }

  private addMenu(): MenuEntry[] {
    return [...MODIFIERS].map((op) => {
      const t = toolById.get(op)!;
      return { label: t.name, icon: t.icon, tip: t.tip, disabled: t.pair && !this.host.partners(this.object!).length, run: () => this.host.add(op) };
    });
  }

  show(o: SceneObject) {
    if (o.id !== this.object?.id) this.cards.clear();
    this.object = o;
    const modifiers = o.modifiers ?? [];
    this.empty.hidden = modifiers.length > 0;
    for (const id of this.cards.keys()) if (!modifiers.some((m) => m.id === id)) this.cards.delete(id);
    const els = modifiers.map((m) => {
      let card = this.cards.get(m.id);
      if (!card) this.cards.set(m.id, (card = this.card(m)));
      this.sync(card, m);
      return card.el;
    });
    // Moving an element in the page ends a drag on it: only when the order is new.
    if (els.length !== this.list.children.length || els.some((el, i) => el !== this.list.children[i])) this.list.replaceChildren(...els);
  }

  /** Opens one card of the object on show and goes to it. */
  reveal(id: number) {
    this.folded.delete(`${this.object!.id}/${id}`);
    this.show(this.object!);
    const card = this.cards.get(id);
    card?.el.scrollIntoView({ block: 'nearest' });
    card?.name.focus({ preventScroll: true });
  }

  /** Folds every card the object has now. */
  fold(o: SceneObject) {
    for (const m of o.modifiers ?? []) this.folded.add(`${o.id}/${m.id}`);
  }

  progress(modifier: number, text: string, bar: HTMLElement): boolean {
    const card = this.cards.get(modifier);
    if (!card?.el.isConnected) return false;
    sayIn(card.status, text, 'Stop', () => this.host.stack.stop(), bar);
    return true;
  }

  private only(id: number) {
    this.fold(this.object!);
    this.folded.delete(`${this.object!.id}/${id}`);
    this.show(this.object!);
  }

  private modifier(id: number) {
    return this.object!.modifiers!.find((m) => m.id === id)!;
  }
  private replace(label: string, id: number, next: Partial<Modifier>, merge?: string) {
    this.host.change(label, this.object!.id, this.object!.modifiers!.map((m) => (m.id === id ? { ...m, ...next } : m)), merge);
  }
  private move(id: number, to: number) {
    const list = [...this.object!.modifiers!];
    const from = list.findIndex((m) => m.id === id);
    if (to < 0 || to >= list.length || to === from) return;
    list.splice(to, 0, ...list.splice(from, 1));
    this.host.change('Reorder', this.object!.id, list);
  }

  private card(m: Modifier): Card {
    const t = toolById.get(m.op)!;
    const el = element('li', 'modifier');
    el.dataset.modifier = m.op;
    const head = element('div', 'modifier-head');
    const grip = iconButton('grip', `Move ${t.name}`, { tip: 'Drag to change the order, or use the arrow keys.', className: 'modifier-grip' });
    const name = element('button', 'modifier-name', `${icon(t.icon, 18)}<span>${t.name}</span>${icon('more', 16)}`);
    name.type = 'button';
    name.dataset.tip = t.tip;
    const eye = iconButton('eye', 'Switch off');
    const more = iconButton('dots', `More for ${t.name}`);
    head.append(grip, name, eye, more);
    const body = element('div', 'modifier-body');
    const settings = element('div', 'tool-settings');
    const status = element('p', 'tool-status modifier-status');
    status.setAttribute('role', 'status');
    el.append(head, body);
    const card: Card = { el, id: m.id, eye, name, body, settings, shape: '', status };
    if (t.pair) {
      const field = element('label', 'control modifier-target', `<span class="control-label">${t.pair.second}</span><span class="select"><select></select></span>`);
      card.select = $<HTMLSelectElement>('select', field);
      card.select.addEventListener('change', () => this.replace(t.name, m.id, { target: Number(card.select!.value) }));
      body.append(field);
    }
    body.append(settings, status);
    name.addEventListener('click', () => {
      const key = `${this.object!.id}/${m.id}`;
      if (!this.folded.delete(key)) this.folded.add(key);
      this.sync(card, this.modifier(m.id));
    });
    eye.addEventListener('click', () => {
      const { on } = this.modifier(m.id);
      this.replace(`${on ? 'Switch off' : 'Switch on'} ${t.name}`, m.id, { on: !on });
    });
    more.addEventListener('click', () => {
      const list = this.object!.modifiers!;
      const at = list.findIndex((x) => x.id === m.id);
      showMenu(more, [
        { label: 'Move up', disabled: !at, run: () => this.move(m.id, at - 1) },
        { label: 'Move down', disabled: at === list.length - 1, run: () => this.move(m.id, at + 1) },
        ...(t.pair ? [{ label: 'Swap the two objects', disabled: this.modifier(m.id).target === undefined, run: () => this.host.swap(this.object!.id, this.modifier(m.id)) }] : []),
        ...(list.length > 1 ? [{ label: 'Fold the others', run: () => this.only(m.id) }] : []),
        'line',
        { label: 'Apply', tip: at ? 'Writes this one and those above it into the mesh. The shape stays the same.' : 'Writes it into the mesh. The shape stays the same.', run: () => this.host.apply(this.object!.id, at + 1) },
        'line',
        { label: 'Remove', icon: 'trash', run: () => this.host.change(`Remove ${t.name}`, this.object!.id, this.object!.modifiers!.filter((x) => x.id !== m.id)) },
      ]);
    });
    grip.addEventListener('keydown', (e) => {
      const by = { ArrowUp: -1, ArrowDown: 1 }[e.key];
      if (!by) return;
      e.preventDefault();
      e.stopPropagation();
      this.move(m.id, this.object!.modifiers!.findIndex((x) => x.id === m.id) + by);
      grip.focus();
    });
    grip.addEventListener('pointerdown', (e) => this.drag(card, grip, e));
    return card;
  }

  /** The cards fold while one is dragged, so a long list fits a short panel. */
  private drag(card: Card, grip: HTMLElement, down: PointerEvent) {
    if (down.button) return;
    down.preventDefault();
    grip.focus({ preventScroll: true });
    grip.setPointerCapture(down.pointerId);
    const from = this.object!.modifiers!.findIndex((m) => m.id === card.id);
    let to = from;
    this.list.classList.add('is-sorting');
    card.el.classList.add('is-moving');
    const cards = [...this.list.children] as HTMLElement[];
    const height = card.el.offsetHeight;
    const place = (e: PointerEvent) => {
      const top = this.list.getBoundingClientRect().top;
      const y = Math.max(0, Math.min((cards.length - 1) * height, e.clientY - top - height / 2));
      to = Math.round(y / height);
      cards.forEach((el, i) => {
        const shift = i === from ? y - from * height : i > from && i <= to ? -height : i < from && i >= to ? height : 0;
        el.style.transform = shift ? `translateY(${shift}px)` : '';
      });
    };
    const end = (keep: boolean) => {
      grip.removeEventListener('pointermove', place);
      grip.removeEventListener('pointerup', drop);
      grip.removeEventListener('pointercancel', leave);
      window.removeEventListener('keydown', escape, true);
      this.list.classList.remove('is-sorting');
      card.el.classList.remove('is-moving');
      for (const el of cards) el.style.transform = '';
      if (keep) this.move(card.id, to);
      grip.focus({ preventScroll: true });
    };
    const drop = () => end(true);
    const leave = () => end(false);
    const escape = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.stopPropagation();
      end(false);
    };
    place(down);
    grip.addEventListener('pointermove', place);
    grip.addEventListener('pointerup', drop);
    grip.addEventListener('pointercancel', leave);
    window.addEventListener('keydown', escape, true);
  }

  private sync(card: Card, m: Modifier) {
    const t = toolById.get(m.op)!;
    const { stack } = this.host;
    const o = this.object!;
    const folded = this.folded.has(`${o.id}/${m.id}`);
    card.el.classList.toggle('is-off', !m.on);
    card.body.hidden = folded;
    card.name.setAttribute('aria-expanded', String(!folded));
    const label = m.on ? 'Switch off' : 'Switch on';
    if (card.eye.getAttribute('aria-label') !== label) {
      card.eye.innerHTML = icon(m.on ? 'eye' : 'eye-off');
      card.eye.setAttribute('aria-label', label);
      card.eye.dataset.tip = label;
    }
    if (card.select) {
      const list = this.host.partners(o);
      const names = `${m.target}|${list.map((x) => `${x.id} ${x.name}`).join('|')}`;
      if (card.select.dataset.names !== names) {
        card.select.dataset.names = names;
        card.select.replaceChildren(...list.map((x) => new Option(x.name, String(x.id), false, x.id === m.target)));
        if (!list.some((x) => x.id === m.target)) {
          card.select.prepend(new Option('Choose…', '', true, true));
          card.select.options[0].disabled = true;
        }
      }
    }
    const step = stack.step(o, m);
    if (step?.specs.length) this.controls(card, m, step.specs);
    const running = stack.running?.object === o.id && stack.running.modifier.id === m.id;
    // The working line of a running one stays until its result is here.
    if (running && card.status.querySelector('.working-bar')) return;
    if (!m.on) return sayIn(card.status, '');
    if (!step) return;
    if (step.open) {
      const name = step.open === 'first' ? 'The model is' : `${this.host.partners(o).find((x) => x.id === m.target)?.name ?? 'The second object'} is`;
      return sayIn(card.status, `${name} not watertight here, and ${t.name} needs a closed one.`, 'Make it watertight', () => this.host.repair(o.id, m, step.open!));
    }
    sayIn(card.status, step.error ?? [step.note, step.ms ? duration(step.ms) : ''].filter(Boolean).join('   '));
  }

  private controls(card: Card, m: Modifier, specs: ParamSpec[]) {
    // The value may come from another size of model: the range reaches to it.
    const fit = specs.map((s) => {
      const v = m.values[s.key];
      return (s.kind === 'range' || s.kind === 'stepper') && typeof v === 'number' ? { ...s, value: v, min: Math.min(s.min, v), max: Math.max(s.max, v) } : s;
    });
    const shape = JSON.stringify(fit.map((s) => ({ ...s, value: 0 })));
    const held = card.settings.matches(':active') && !!card.options;
    if (shape !== card.shape && !held) {
      card.shape = shape;
      card.options = new Options(fit.map((s) => ({ ...s, value: m.values[s.key] ?? s.value }) as ParamSpec), (values) => this.input(card.id, values));
      card.settings.replaceChildren(card.options.el);
    }
    for (const s of fit) {
      const v = m.values[s.key] ?? s.value;
      if (card.options!.values[s.key] !== v) card.options!.set(s.key, v);
    }
  }

  private input(id: number, values: ParamValues) {
    const m = this.modifier(id);
    this.replace(toolById.get(m.op)!.name, id, { values: { ...m.values, ...values } }, `${this.object!.id}/${id}`);
  }
}
