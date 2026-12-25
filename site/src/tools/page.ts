// One operation, one page: open a model, set it, save it.
import '../styles/tokens.css';
import '../styles/base.css';
import '../styles/home.css';
import '../styles/vs.css';
import '../styles/live.css';
import '../styles/tools.css';
import { Matrix4, Object3D, Quaternion, Vector3 } from 'three';
import { mountLogos } from '../lib/common';
import { mountTheme } from '../lib/theme';
import { used } from '../lib/visits';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { toolById, type Tool } from './catalog';
import { Cancelled, engine, friendly } from './engine';
import { Working } from './working';
import { ACCEPT, download, FORMATS, holdsObjects, modelsIn, onDrop, READABLE, readFile, readSample, saveAs, shadedPly, type Format, type NamedMesh } from './files';
import { styleGizmo } from './gizmo';
import { icon } from './icons';
import type { LocaleCode } from './locales';
import { frame, isIdentity, tidy } from './frame';
import { keepLook, wantsLook } from './look';
import { extent, merged, transformed } from './mesh';
import { duration, figure, number, ops, plural, toneOf, toSvg, type Op, type Outcome } from './ops';
import { carried, carry } from './store';
import type { Unit } from './units';
import { OriginHandle } from './origin';
import { isClosed, triangles, type Facts, type MeshData, type Shape } from './types';
import { $, element, iconButton, mountTips, Options, pickFiles, starLink } from './ui';
import { Item, Viewport } from './viewport';

mountTheme();
mountLogos();
mountTips();

interface Slot {
  label: string;
  row: HTMLElement;
  name: string;
  mesh?: MeshData;
  facts?: Facts;
  item?: Item;
  matrix: Matrix4;
  /** Ours, not the visitor's: it follows the other model. */
  sample: boolean;
}

const convert: Op = {
  params: () => [
    {
      kind: 'choice', key: 'unit', label: 'Unit', value: '1',
      hint: 'Slicers read millimetres. GLB, glTF, FBX, DAE and Blender files usually count in metres, so a part from there opens a thousand times too small.',
      options: [{ value: '1', label: 'Keep' }, { value: '1000', label: 'm → mm' }, { value: '10', label: 'cm → mm' }, { value: '25.4', label: 'in → mm' }],
    },
  ],
  run: async ({ mesh, facts }, { unit }) => ({
    mesh, ms: 0,
    rows: [['Triangles', number(triangles(mesh))], ['New size', facts.max.map((v, k) => figure((v - facts.min[k]) * Number(unit))).join(' × ')]],
  }),
};
const SHAPES: [Shape, string][] = [['sphere', 'Sphere'], ['cube', 'Cube'], ['cylinder', 'Cylinder'], ['cone', 'Cone'], ['torus', 'Torus']];

class ToolPage {
  private op: Op;
  private view: Viewport;
  private slots: Slot[];
  private options?: Options;
  private result?: Item;
  private outcome?: Outcome;
  private running = false;
  private stale = false;
  private showOriginal = false;
  private format: Format = 'stl';
  private gizmo?: TransformControls;
  private status: HTMLElement;
  private rows: HTMLElement;
  private time: HTMLElement;
  private settings: HTMLElement;
  private save: HTMLButtonElement;
  private thanks = element('p', 'tool-thanks');
  private apply?: HTMLButtonElement;
  private generation = 0;
  /** The file opened last: what its format counts in, a remark, and its separate objects. */
  private unit?: Unit;
  private note?: string;
  private objects?: NamedMesh[];

  constructor(
    private root: HTMLElement,
    private tool: Tool,
  ) {
    this.op = ops[tool.id] ?? convert;
    this.view = new Viewport($<HTMLCanvasElement>('canvas', root));
    const labels = tool.pair ? [tool.pair.first, tool.pair.second] : ['Model'];
    const panel = $('.tool-panel', root);
    const files = element('div', 'tool-files');
    this.slots = labels.map((label, i) => {
      const row = element('div', 'tool-slot', `<span class="tool-slot-name"><small>${label}</small><b>Loading…</b></span>`);
      const open = element('button', `button ${i ? 'button--line' : 'button--dark'}`);
      open.type = 'button';
      open.textContent = tool.pair ? 'Open' : 'Open a file';
      open.dataset.tip = `${READABLE}, up to 256 MB. You can also drop it on the page.`;
      open.addEventListener('click', async () => {
        const files = await pickFiles(ACCEPT, true);
        if (files.length) void this.open(modelsIn(files)[0], i, files);
      });
      row.append(open);
      files.append(row);
      return { label, row, name: '', matrix: new Matrix4(), sample: true };
    });
    this.settings = element('div', 'tool-settings');
    this.rows = element('dl', 'tool-rows');
    this.status = element('p', 'tool-status');
    this.status.setAttribute('role', 'status');
    this.time = element('span', 'tool-time');
    this.save = element('button', 'button button--dark');
    this.save.type = 'button';
    panel.append(files, this.settings, this.rows, this.status, this.saving());
    this.toolbar();
    this.placing();
    onDrop(root, (files) => {
      const list = modelsIn(files);
      list.slice(0, this.slots.length).forEach((file, i) => void this.open(file, list.length === 1 && this.slots[1] && !this.slots[0].sample ? 1 : i, files));
    });
    this.rememberOnLeave();
  }

  // ---------------------------------------------------------------- view

  private toolbar() {
    const bar = element('div', 'viewer-tools');
    const group = element('div', 'segmented tool-shading');
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-label', 'Shading');
    for (const [value, label, name, tip] of [
      ['solid', 'Solid', 'solid', 'Solid'],
      ['edges', 'Triangles', 'edges', 'Solid with its triangles'],
      ['xray', 'See through', 'xray', 'See through'],
    ] as const) {
      const b = element('button', '', icon(name, 18));
      b.type = 'button';
      b.role = 'radio';
      b.setAttribute('aria-label', label);
      b.dataset.tip = tip;
      b.setAttribute('aria-checked', String(value === 'solid'));
      b.addEventListener('click', () => {
        group.querySelectorAll('button').forEach((o) => o.setAttribute('aria-checked', String(o === b)));
        this.view.setShading(value);
      });
      group.append(b);
    }
    const spacer = element('span', 'tool-spacer');
    bar.append(group, spacer);
    if (!['check', 'convert', 'align'].includes(this.tool.id)) {
      const before = element('button', 'tool-before');
      before.type = 'button';
      before.textContent = 'Before';
      before.dataset.tip = 'Shows the model as it was. Click again for the result.';
      before.setAttribute('aria-pressed', 'false');
      before.addEventListener('click', () => {
        this.showOriginal = !this.showOriginal;
        before.setAttribute('aria-pressed', String(this.showOriginal));
        this.show();
      });
      bar.append(before);
    }
    const frame = iconButton('frame', 'Fit to view');
    frame.addEventListener('click', () => this.view.look('home'));
    bar.append(frame, this.time);
    const size = element('span', 'grid-size');
    size.dataset.tip = 'The width of a grid square. Files hold no unit, so millimetres are assumed.';
    if (this.tool.id === 'units') size.dataset.tip = 'The width of a grid square, in the new unit.';
    let shown = '';
    this.view.onFrame.add(() => {
      if (shown !== this.view.gridText) size.textContent = `Grid ${(shown = this.view.gridText)}`;
    });
    this.root.querySelector('.tool-stage')!.append(size);
    this.root.querySelector('.tool-stage')!.prepend(bar);
  }

  /** The second model can be moved where that changes the answer. */
  private placing() {
    if (this.tool.id === 'units') {
      this.zero = new OriginHandle(this.view, (point) => this.options?.move('point', point));
      return;
    }
    if (!['boolean', 'align'].includes(this.tool.id)) return;
    const slot = () => this.slots[this.tool.id === 'align' ? 0 : 1];
    const gizmo = (this.gizmo = new TransformControls(this.view.camera, this.view.canvas));
    styleGizmo(gizmo, this.view, { letters: true });
    gizmo.addEventListener('dragging-changed', (e) => (this.view.controls.enabled = !e.value));
    gizmo.addEventListener('objectChange', () => {
      const o = this.handle;
      o.updateMatrix();
      slot().matrix.copy(o.matrix).multiply(this.fromMiddle);
      slot().item!.matrix = slot().matrix.elements;
      this.changed();
    });
    this.view.scene.add(this.handle, gizmo.getHelper());
    const group = element('div', 'segmented tool-modes');
    for (const [mode, label, name] of [
      ['translate', 'Move', 'move'],
      ['rotate', 'Rotate', 'rotate'],
      ['scale', 'Scale', 'scale'],
    ] as const) {
      if (this.tool.id === 'align' && mode === 'scale') continue;
      const b = element('button', '', icon(name, 18));
      b.type = 'button';
      b.setAttribute('aria-label', label);
      b.setAttribute('aria-pressed', String(mode === 'translate'));
      b.dataset.tip = `${label} the ${slot().label === 'Tool' ? 'tool' : 'model that moves'}`;
      b.addEventListener('click', () => {
        group.querySelectorAll('button').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
        gizmo.setMode(mode);
        this.view.invalidate();
      });
      group.append(b);
    }
    this.root.querySelector('.tool-spacer')!.before(group);
  }
  /** The arrows that move the origin, and the size the view was framed for. */
  private zero?: OriginHandle;
  private framed = 1;
  private handle = new Object3D();
  private fromMiddle = new Matrix4();

  /** Puts the gizmo at the middle of the movable model. */
  private attach() {
    const slot = this.slots[this.tool.id === 'align' ? 0 : 1];
    if (!this.gizmo || !slot.item) return;
    const middle = slot.item.surface.geometry.boundingSphere!.center;
    this.fromMiddle.makeTranslation(-middle.x, -middle.y, -middle.z);
    const m = slot.matrix.clone().multiply(new Matrix4().makeTranslation(middle));
    m.decompose(this.handle.position, this.handle.quaternion, this.handle.scale);
    this.handle.updateMatrixWorld(true);
    this.gizmo.attach(this.handle);
  }

  // ---------------------------------------------------------------- files

  async start() {
    const given = await carried().catch(() => undefined);
    if (given?.length) {
      this.objects = given;
      const mesh = given.length === 1 ? given[0].mesh : merged(given.map((g) => g.mesh));
      await this.fill(0, { name: given[0].name, mesh }, false);
    } else await this.fill(0, await readSample(this.tool.samples[0]), true);
  }

  private async open(file: File, index: number, beside: File[] = []) {
    this.say(`Reading ${file.name}…`);
    try {
      const { objects, unit, note } = await readFile(file, beside);
      if (index === 0) Object.assign(this, { unit, note, objects });
      const name = objects.length === 1 ? objects[0].name : file.name.replace(/\.[^.]+$/, '');
      used(`${this.tool.name}: opened a file`);
      await this.fill(index, { name, mesh: objects.length === 1 ? objects[0].mesh : merged(objects.map((o) => o.mesh)) }, false);
    } catch (error) {
      if (!(error instanceof Cancelled)) this.say(friendly(error, file.size));
    }
  }

  private async fill(index: number, { name, mesh }: NamedMesh, sample: boolean) {
    const slot = this.slots[index];
    const generation = ++this.generation;
    // A long calculation on the old model is of no use now.
    if (this.running) engine.cancel();
    const { value: facts } = await engine.call('facts', { mesh });
    if (generation !== this.generation) return;
    Object.assign(slot, { name, mesh, facts, sample, matrix: new Matrix4() });
    if (slot.item) this.view.remove(slot.item);
    slot.item = this.view.add(mesh);
    if (this.tool.pair) await this.companion(index);
    this.label();
    if (index === 0 || !this.options) this.setUp();
    this.attach();
    const spheres = this.slots.filter((s) => s.item).map((s) => s.item!);
    if (this.tool.id !== 'units') this.view.floor = Math.min(...this.slots.filter((s) => s.facts).map((s) => s.facts!.min[2]));
    if (this.result) this.result.group.visible = false;
    this.view.look('home', this.view.sphere(this.tool.id === 'boolean' ? [this.slots[0].item!] : spheres), false);
    this.outcome = undefined;
    this.changed(true);
  }

  /** A second model of ours that makes sense beside the visitor's. */
  private async companion(filled: number) {
    const other = this.slots[1 - filled];
    const own = this.slots[filled];
    if (!other.sample && other.mesh) return;
    const { min, max } = own.facts!;
    const size = extent(own.mesh!);
    const matrix = new Matrix4();
    let next: NamedMesh;
    if (this.tool.id === 'align') {
      // The same thing, turned and moved: what two scans look like.
      const turn = new Matrix4().compose(new Vector3(size * 0.16, size * 0.1, size * 0.05), new Quaternion().setFromAxisAngle(new Vector3(0.3, 0.2, 1).normalize(), 0.32), new Vector3(1, 1, 1));
      next = { name: 'A moved copy', mesh: own.mesh! };
      if (filled === 0) {
        own.matrix.copy(turn);
        own.item!.matrix = own.matrix.elements;
      } else matrix.copy(turn);
    } else if (this.tool.id === 'compare') {
      next = { name: 'A simplified copy', mesh: (await engine.call('simplify', { mesh: own.mesh!, ratio: 0.06, fitted: false })).value };
    } else {
      const share = this.tool.id === 'boolean' ? 0.44 : 0.16;
      next = { name: 'Sphere', mesh: (await engine.call('primitive', { shape: 'sphere', size: size * share, detail: this.tool.id === 'boolean' ? 32 : 12 })).value };
      if (this.tool.id === 'boolean') matrix.makeTranslation(max[0] - (max[0] - min[0]) * 0.2, min[1] + (max[1] - min[1]) * 0.3, max[2] - (max[2] - min[2]) * 0.16);
    }
    await this.put(other, next, matrix);
  }

  private async put(slot: Slot, { name, mesh }: NamedMesh, matrix: Matrix4) {
    const { value: facts } = await engine.call('facts', { mesh });
    Object.assign(slot, { name, mesh, facts, sample: true, matrix });
    if (slot.item) this.view.remove(slot.item);
    slot.item = this.view.add(mesh);
    slot.item.matrix = matrix.elements;
  }

  private label() {
    for (const [i, slot] of this.slots.entries()) {
      if (!slot.mesh) continue;
      const name = $('b', slot.row);
      // Not for translating, neither by us nor by the browser.
      if (slot.sample) name.removeAttribute('translate');
      else name.setAttribute('translate', 'no');
      name.textContent = slot.name;
      name.title = slot.name;
      $('small', slot.row).textContent = `${this.tool.pair ? `${slot.label}, ` : slot.sample ? 'Sample, ' : ''}${plural(triangles(slot.mesh), 'triangle')}`;
      const shapes = i === 1 && ['boolean', 'minkowski'].includes(this.tool.id);
      if (!shapes) continue;
      let select = slot.row.nextElementSibling as HTMLElement | null;
      if (!select) {
        select = element('div', 'segmented tool-shapes');
        for (const [shape, label] of SHAPES) {
          if (this.tool.id === 'minkowski' && shape === 'torus') continue;
          const b = element('button', '', icon(shape as 'sphere', 18));
          b.type = 'button';
          b.setAttribute('aria-label', label);
          b.dataset.tip = label;
          b.dataset.shape = label;
          b.addEventListener('click', () => void this.shape(shape, label));
          select.append(b);
        }
        slot.row.after(select);
      }
      select.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(slot.sample && b.dataset.shape === slot.name)));
    }
  }

  private async shape(shape: Shape, name: string) {
    const share = this.tool.id === 'boolean' ? 0.44 : 0.16;
    const { value } = await engine.call('primitive', { shape, size: extent(this.slots[0].mesh!) * share, detail: this.tool.id === 'boolean' ? 32 : 12 });
    await this.put(this.slots[1], { name, mesh: value }, this.slots[1].matrix);
    this.label();
    this.attach();
    this.changed();
  }

  // ---------------------------------------------------------------- work

  private setUp() {
    const [a] = this.slots;
    const kept = this.options?.values;
    const input = { mesh: a.mesh!, facts: a.facts! };
    this.options = new Options(this.op.params(input), () => this.changed(), this.op.link?.(input));
    // Choices survive a new model; lengths follow its size.
    for (const s of this.options.model.specs) if (kept && s.key in kept && s.kind !== 'numbers' && kept[s.key] !== 'custom' && (s.kind !== 'range' || s.unit)) this.options.set(s.key, kept[s.key]);
    this.settings.replaceChildren(this.options.el);
    if (this.op.manual) {
      this.apply = element('button', 'button button--dark tool-run');
      this.apply.type = 'button';
      this.apply.textContent = this.op.verb!;
      this.apply.addEventListener('click', () => void this.run());
      this.settings.append(this.apply);
    }
  }

  /** A setting or a model changed: work again, once, with the newest values. */
  private changed(fresh = false) {
    if (this.op.plane) {
      const [a] = this.slots;
      this.view.setPlane(this.op.plane({ mesh: a.mesh!, facts: a.facts! }, this.options!.values), extent(a.mesh!) * 1.35);
    }
    if (this.op.manual) {
      this.outcome = { ms: 0 };
      this.show();
      return this.say(fresh ? 'Place the model roughly, then press Align.' : '');
    }
    void this.run();
  }

  private async run() {
    if (this.running) {
      this.stale = true;
      return;
    }
    const [a, b] = this.slots;
    if (!a.mesh || (this.tool.pair && !b.mesh)) return;
    const open = this.op.closed && [a, ...(this.op.closed === 'both' ? [b] : [])].find((s) => !isClosed(s.facts!));
    if (open) {
      this.outcome = undefined;
      this.show();
      this.say(`${this.op.closed === 'both' ? `“${open.name}”` : 'This model'} has open edges, and this tool needs a watertight one.`, 'Make it watertight', 'watertight');
      return;
    }
    this.running = true;
    this.stale = false;
    const generation = this.generation;
    const work = new Working(this.tool.id, this.slots.flatMap((s) => s.mesh ?? []), (text, bar) => {
      this.root.classList.add('is-busy');
      this.say(text, 'Stop', () => engine.cancel(), bar);
    });
    try {
      const moved = (s: Slot) => (s.matrix.equals(new Matrix4()) ? s.mesh! : transformed(s.mesh!, s.matrix.elements));
      // The Boolean places its tool itself: much faster while only the place changes.
      const own = b && this.tool.id === 'boolean' ? frame(b.matrix.elements) : undefined;
      const other = b && { ...(own && isIdentity(own.size) ? { mesh: b.mesh!, source: b.mesh!, matrix: tidy(own.rigid) } : { mesh: moved(b) }), facts: b.facts! };
      const outcome = await this.op.run({ mesh: moved(a), facts: a.facts!, other }, { ...this.options!.values });
      const seen = outcome.preview ?? outcome.mesh;
      if (seen && generation === this.generation && wantsLook(seen)) keepLook(seen, (await engine.call('look', { mesh: seen })).value);
      work.end(outcome.ms);
      if (generation === this.generation) {
        if (outcome.pose) {
          a.matrix.premultiply(new Matrix4().fromArray(outcome.pose));
          a.item!.matrix = a.matrix.elements;
          this.attach();
        }
        this.outcome = outcome;
        this.show();
        this.say(outcome.note || this.hint());
      }
    } catch (error) {
      if (generation === this.generation) {
        this.outcome = undefined;
        this.show();
        this.say(error instanceof Cancelled ? 'Stopped. Change a setting to start again.' : friendly(error));
      }
    } finally {
      work.end();
      this.running = false;
      this.root.classList.remove('is-busy');
    }
    if (this.stale || generation !== this.generation) void this.run();
  }

  /** What the page holds as its result, ready to save. */
  private product(): NamedMesh[] | undefined {
    const [a] = this.slots;
    const o = this.outcome;
    if (!a.mesh || !o) return;
    if (this.tool.id === 'convert') {
      const k = Number(this.options!.values.unit);
      const list = a.sample || !this.objects ? [{ name: a.name, mesh: a.mesh }] : this.objects;
      return k === 1 ? list : list.map((part) => ({ name: part.name, mesh: transformed(part.mesh, new Matrix4().makeScale(k, k, k).elements) }));
    }
    if (o.parts && o.parts.length > 1) return o.parts.map((mesh, i) => ({ name: `${a.name} ${i + 1}`, mesh }));
    const mesh = o.mesh ?? o.parts?.[0] ?? (this.tool.id === 'align' ? transformed(a.mesh, a.matrix.elements) : a.mesh);
    return [{ name: a.name, mesh }];
  }

  /** The model as the page shows it, with a shade per face. */
  private picture(o: Outcome): { mesh: MeshData; tone?: Float32Array } | undefined {
    if (o.place) return;
    const source = this.slots[0].mesh!;
    if (o.tone) return { mesh: o.mesh ?? source, tone: o.tone };
    if (!o.parts) return o.preview || o.mesh ? { mesh: o.preview ?? o.mesh! } : undefined;
    let parts = o.parts;
    if (this.tool.id === 'split' && parts.length === 2) {
      // A gap shows the cut.
      const { normal } = this.op.plane!({ mesh: source, facts: this.slots[0].facts! }, this.options!.values);
      const gap = extent(source) * 0.05;
      parts = parts.map((p, i) => transformed(p, new Matrix4().makeTranslation(new Vector3(...normal).multiplyScalar(i ? -gap : gap)).elements));
    }
    const mesh = merged(parts);
    const tone = new Float32Array(triangles(mesh));
    let at = 0;
    parts.forEach((p, i) => tone.fill(this.tool.id === 'split' ? 1 : toneOf(i), at, (at += triangles(p))));
    return { mesh, tone };
  }

  private show() {
    const [a, b] = this.slots;
    const o = this.outcome;
    const both = this.tool.id === 'align';
    const picture = o && !this.showOriginal ? this.picture(o) : undefined;
    if (picture) {
      this.result ??= this.view.add(picture.mesh);
      this.result.setMesh(picture.mesh, picture.tone);
      this.result.ink.setSegments(o!.lines ?? new Float32Array());
    }
    if (this.result) this.result.group.visible = !!picture;
    a.item!.group.visible = !picture;
    a.item!.ink.setSegments(o?.lines && !picture && !this.showOriginal ? o.lines : new Float32Array());
    a.item!.ink.visible = true;
    if (this.tool.id === 'slice') a.item!.setTone(undefined);
    if (b?.item) {
      b.item.group.visible = both || this.tool.id === 'boolean';
      b.item.ghost = !both && !!picture;
      if (both) b.item.setTone(new Float32Array(triangles(b.mesh!)).fill(0.2));
    }
    // The sheet would hide the gap between two halves.
    if (this.tool.id === 'split' && picture) this.view.setPlane();
    this.rows.replaceChildren(...(o?.rows ?? []).flatMap(([k, v]) => [element('dt', '', k), element('dd', '', v)]));
    this.time.textContent = o?.ms ? duration(o.ms) : '';
    this.time.dataset.tip = 'Time Crater took on this device, in WebAssembly on one CPU thread.';
    this.save.disabled = !o;
    this.root.dataset.state = o ? 'ready' : 'empty';
    this.saveLabel();
    if (this.zero) this.showPlace(o);
    this.view.invalidate();
  }

  /** Units and origin: the model grows where it is, and the grid goes to the new zero. */
  private showPlace(o?: Outcome) {
    const { factor, shift } = (!this.showOriginal && o?.place) || { factor: 1, shift: [0, 0, 0] };
    const values = this.options!.values;
    const point = shift.map((v) => 0 - v);
    this.slots[0].item!.matrix = new Matrix4().makeScale(factor, factor, factor).elements;
    this.view.unit = (this.showOriginal ? values.from : values.to) as Unit;
    this.view.origin = point;
    this.zero!.point = this.showOriginal || !o ? undefined : point;
    // Twenty-five times larger: the view goes along.
    if (factor !== this.framed) this.view.look('keep', undefined, false);
    this.framed = factor;
  }

  // ---------------------------------------------------------------- saving

  private saving(): HTMLElement {
    const foot = element('div', 'tool-save');
    const special = this.tool.id === 'slice' ? 'SVG' : ['curvature', 'compare'].includes(this.tool.id) ? 'PLY with shades' : undefined;
    if (!special && this.tool.id !== 'check') {
      const formats = element('div', 'segmented');
      formats.setAttribute('role', 'radiogroup');
      formats.setAttribute('aria-label', 'File format');
      if (['separate', 'segment'].includes(this.tool.id)) this.format = 'obj';
      for (const f of FORMATS) {
        const b = element('button');
        b.type = 'button';
        b.role = 'radio';
        b.textContent = f.label;
        b.dataset.tip = f.tip;
        b.setAttribute('aria-checked', String(f.id === this.format));
        b.addEventListener('click', () => {
          this.format = f.id;
          if (!this.running && this.outcome && this.hint()) this.say(this.hint());
          formats.querySelectorAll('button').forEach((o) => o.setAttribute('aria-checked', String(o === b)));
          this.saveLabel();
        });
        formats.append(b);
      }
      foot.append(formats);
    }
    if (this.tool.id !== 'check') foot.append(this.save);
    this.save.textContent = `Save ${special ?? ''}`.trim();
    this.save.addEventListener('click', () => void this.download());
    const edit = element('a', 'tool-edit', 'Continue in the editor');
    edit.href = './editor/';
    this.thanks.append('Free and open source. ', starLink('Star Crater on GitHub'), ' to help others find it.');
    this.thanks.hidden = true;
    foot.append(edit, this.thanks);
    return foot;
  }

  private saveLabel() {
    const n = this.outcome?.parts?.length ?? 1;
    if (['slice', 'curvature', 'compare', 'check'].includes(this.tool.id)) return;
    this.save.textContent = n > 1 ? `Save ${plural(n, 'part')}${holdsObjects(this.format) ? '' : ' (ZIP)'}` : `Save ${this.format.toUpperCase()}`;
  }

  /** What to know about the open file, when there is nothing to say about the result. */
  private hint(): string {
    if (this.slots[0].sample) return '';
    const small = this.tool.id === 'convert' && this.unit === 'm' && ['stl', '3mf'].includes(this.format) && this.options?.values.unit === '1';
    return [this.note, small && 'This file counts in metres. For 3D printing, choose m → mm.'].filter(Boolean).join(' ');
  }

  private async download() {
    const parts = this.product();
    const o = this.outcome;
    if (!parts || !o) return;
    const [a] = this.slots;
    used(`${this.tool.name}: ${a.sample ? 'saved the sample' : 'saved a result'}`);
    try {
      if (o.layers) download(toSvg(o.layers, this.options!.values.axis as string), `${a.name}-slice.svg`, 'image/svg+xml');
      else if (['curvature', 'compare'].includes(this.tool.id)) download(shadedPly(a.mesh!, o.tone!) as BlobPart, `${a.name}-${this.tool.id}.ply`);
      else if (this.tool.id !== 'convert') await saveAs(parts, this.format, `${a.name}-${this.tool.id}`);
      else await saveAs(holdsObjects(this.format) ? parts : [{ name: a.name, mesh: merged(parts.map((p) => p.mesh)) }], this.format, a.name);
      this.thanks.hidden = false;
    } catch (error) {
      this.say(friendly(error));
    }
  }

  /** Links to the editor and the other tools take the result along. */
  private rememberOnLeave() {
    document.addEventListener('click', (e) => {
      const link = (e.target as Element).closest<HTMLAnchorElement>('a[href]');
      if (!link || e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey) return;
      const path = new URL(link.href).pathname;
      if (!/\/(editor|tools\/[\w-]+)\/$/.test(path)) return;
      const parts = this.product() ?? (this.slots[0].mesh && [{ name: this.slots[0].name, mesh: this.slots[0].mesh }]);
      // A sample needs no company: the next page has a better one.
      if (!parts || (this.slots[0].sample && !path.endsWith('/editor/'))) return;
      e.preventDefault();
      void carry(parts)
        .catch(() => {})
        .then(() => (location.href = link.href));
    });
  }

  private say(message: string, action?: string, act?: string | (() => void), bar?: HTMLElement) {
    // The button stays the same one while the seconds count, so a click never misses it.
    const running = bar && this.status.querySelector('.working-bar');
    if (running) {
      this.status.firstChild!.textContent = message;
      running.replaceWith(bar);
      return;
    }
    this.status.textContent = message;
    if (!action) return;
    if (typeof act === 'string') {
      const link = element('a', '', action);
      link.href = `./tools/${toolById.get(act)!.slug}/`;
      this.status.append(' ', link);
    } else {
      const b = element('button', 'tool-link', action);
      b.type = 'button';
      b.addEventListener('click', act!);
      this.status.append(' ', b);
      if (bar) this.status.append(bar);
    }
  }
}

const root = $('[data-tool-app]');
const language = document.documentElement.lang;
if (language !== 'en') {
  // Without its words the tool still works, in English.
  await import('./interface-text').then((m) => m.translate(root, language as LocaleCode)).catch(() => {});
}
try {
  const page = new ToolPage(root, toolById.get(root.dataset.toolApp!)!);
  page.start().catch((error) => ($('.tool-status', root).textContent = friendly(error)));
} catch {
  $('.tool-panel', root).innerHTML = '<p class="tool-status">This tool needs WebGL 2, which is switched off in this browser.</p>';
}
