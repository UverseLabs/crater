// The editor: Blender's ways of working with a tenth of its buttons.
import '../styles/tokens.css';
import '../styles/base.css';
import '../styles/live.css';
import '../styles/tools.css';
import '../styles/editor.css';
import { compass } from './compass';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { mountLogos } from '../lib/common';
import { mountTheme } from '../lib/theme';
import { used } from '../lib/visits';
import { GROUPS, tools, toolById } from '../tools/catalog';
import { Cancelled, engine, friendly } from '../tools/engine';
import { Working } from '../tools/working';
import { ACCEPT, FORMATS, modelsIn, onDrop, READABLE, readFile, readSample, saveAs, stem, type Format, type NamedMesh } from '../tools/files';
import { icon, type IconName } from '../tools/icons';
import { boxOf, extent, merged, transformed, type Box } from '../tools/mesh';
import { duration, figure, LENGTHS, MODIFIERS, number, ops, placeOf, plural, toneOf, type Input, type Outcome } from '../tools/ops';
import { carried, deleteProject, listProjects } from '../tools/store';
import { isClosed, triangles, type Facts, type MeshData, type Shape } from '../tools/types';
import { $, dialog, element, folding, iconButton, menuOpen, mountTips, Options, pickFiles, sayIn, showMenu, starLink, type MenuEntry } from '../tools/ui';
import { type Item, type Shading, type Side, Viewport } from '../tools/viewport';
import { OriginHandle } from '../tools/origin';
import { UNIT_NAMES, type Unit } from '../tools/units';
import { MeshEdit, type Element } from './mesh-edit';
import { Modifiers } from './modifiers';
import { Numbers } from './numbers';
import { Project, unpack } from './project';
import { IDENTITY, Scene, type Modifier, type SceneObject } from './scene';
import { sizer } from './sizer';
import { active, Stack } from './stack';
import { deleteFaces, extrudeFaces, fillLoops, flipFaces, mergeVertices, relax, splitFaces, subdivideFaces, type Edited } from './topology';
import { type Kind, type Target, Transformer } from './transform';

mountTheme();
mountLogos();
mountTips();

const mac = /Mac|iP(hone|ad)/.test(navigator.platform);
const key = (k: string) => (mac ? k.replace('Ctrl ', '⌘').replace('Shift ', '⇧').replace('Alt ', '⌥') : k);
type Tool = 'select' | 'box' | Kind;
const SHAPES: [Shape, string][] = [['cube', 'Cube'], ['sphere', 'Sphere'], ['cylinder', 'Cylinder'], ['cone', 'Cone'], ['torus', 'Torus'], ['capsule', 'Capsule'], ['plane', 'Plane']];
const SAMPLES: [string, string][] = [['signed', 'Cat'], ['meshops', 'Duck'], ['repair', 'Horse with holes'], ['segmentation', 'Hand plane'], ['geodesic', 'Shell'], ['components', 'Lantern']];

/** An operation being set up: the result shows, the scene is untouched. */
interface Running {
  id: string;
  objects: SceneObject[];
  options: Options;
  outcome?: Outcome;
  busy: boolean;
  stale: boolean;
  preview?: Item;
  keepTool: boolean;
  /** The scale the view was last framed for. */
  framed?: number;
  closed: boolean;
}

/** Every key as a cap of its own; what the mouse does stays text. */
const caps = (keys: string) =>
  keys
    .split(/(\b(?:Shift|Ctrl|Alt|Tab)\b|[⌘⇧⌥]|\b[A-Z0-9]\b)/)
    .map((part, i) => (i % 2 ? `<kbd>${part}</kbd>` : part.replace(/^[,\s]+$/, '').replace(/,/g, '').trim()))
    .filter(Boolean)
    .map((part) => (part.startsWith('<') ? part : `<span>${part}</span>`))
    .join('');

class Editor {
  private scene = new Scene();
  private view: Viewport;
  private items = new Map<number, Item>();
  private project: Project;
  private transformer: Transformer;
  /** The arrows that move the origin. */
  private zero: OriginHandle;
  private tool: Tool = 'select';
  private shading: Shading = 'solid';
  private edit?: MeshEdit;
  private element: Element = 'face';
  private soft = { on: false, radius: 0 };
  private op?: Running;
  private tab: 'tools' | 'modifiers' | 'object' = 'tools';
  private stack: Stack;
  private numbers: Numbers;
  private modifiers: Modifiers;
  /** Short panels: the transform fields share a tab. */
  private narrow = matchMedia('(max-width: 860px)');
  /** The status line tells about a modifier out of sight. */
  private telling = false;
  private facts = new WeakMap<MeshData, Facts>();
  private clipboard: SceneObject[] = [];
  private pointer = { x: 0, y: 0 };
  /** Ours, untouched: the first file a visitor opens takes its place. */
  /** The scene of a first visit; the first model of one's own takes its place. */
  private sample?: readonly SceneObject[];

  private bar = $('.editor-bar');
  private side = $('.editor-side');
  private stage = $('.editor-stage');
  private status = $('.editor-status > span');
  private counts = $('.editor-status > span + span');
  private outliner = element('ul', 'outliner');
  private panel = element('div', 'editor-panel');
  private saved = element('span', 'editor-saved');
  private name = element('button', 'editor-name');
  private toolButtons = new Map<Tool, HTMLButtonElement>();
  private modes!: HTMLElement;
  private elements!: HTMLElement;
  private shadings!: HTMLElement;
  private undoButton = iconButton('undo', 'Undo', { key: key('Ctrl Z') });
  private redoButton = iconButton('redo', 'Redo', { key: key('Ctrl Shift Z') });

  constructor() {
    this.view = new Viewport($<HTMLCanvasElement>('canvas', this.stage));
    this.project = new Project(
      () => this.scene.objects,
      () => this.view.snapshot(),
      (state) => {
        this.saved.textContent = { saving: 'Saving…', saved: 'Saved in this browser', failed: 'Not saved' }[state];
        this.saved.dataset.tip = state === 'failed' ? 'The browser’s storage is full or switched off. Save a project file instead (File menu).' : 'Every change is kept in this browser, on this device. Nothing is uploaded.';
      },
    );
    this.stack = new Stack(() => this.scene.objects, (mesh) => this.factsOf(mesh), {
      changed: () => this.recalculated(),
      progress: (object, modifier, text, bar) => {
        if (this.scene.active?.id === object && this.modifiers.progress(modifier, text, bar)) return;
        this.telling = true;
        this.say(`${this.scene.get(object)?.name}: ${text}`);
      },
      stopped: (object, modifier) => {
        const o = this.scene.get(object);
        if (o) this.scene.update('Switch off', new Map([[object, { modifiers: o.modifiers?.map((m) => (m.id === modifier ? { ...m, on: false } : m)) }]]));
        this.say('Stopped, and switched the modifier off.');
      },
    });
    this.numbers = new Numbers((label, matrix, merge) => {
      const o = this.scene.active;
      if (o) this.scene.update(label, new Map([[o.id, { matrix }]]), merge && `${o.id} ${merge}`);
    }, (matrix) => {
      const o = this.scene.active;
      const item = o && this.items.get(o.id);
      if (!o || !item) return;
      item.matrix = matrix ?? o.matrix;
      this.stack.drag(matrix && new Map([[o.id, matrix]]));
      this.transformer.hidden = !!matrix;
      if (!matrix) this.showNumbers(o);
    }, () => this.originMenu());
    this.modifiers = new Modifiers({
      stack: this.stack,
      change: (label, object, modifiers, merge) => this.scene.update(label, new Map([[object, { modifiers }]]), merge),
      add: (op) => void this.addModifier(op),
      apply: (object, count) => void this.applyModifiers(object, count),
      repair: (object, modifier, which) => this.repairFor(object, modifier, which),
      swap: (object, modifier) => this.swapModifier(object, modifier),
      partners: (o) => this.scene.objects.filter((x) => x.id !== o.id && !this.stack.uses(x, o)),
    });
    sizer($('[data-editor]'), this.side);
    this.narrow.addEventListener('change', () => this.drawPanel());
    this.transformer = new Transformer(
      this.view,
      () => this.target(),
      (text) => this.say(text ? `${text}   ·   X Y Z axis, numbers, Enter to keep, Esc to cancel` : ''),
    );
    this.zero = new OriginHandle(this.view, (point) => this.op?.options.move('point', point));
    this.buildBar();
    this.buildTools();
    this.buildStage();
    this.side.append(this.outliner, this.panel);
    this.scene.onChange = (content) => this.refresh(content);
    this.stage.append(this.pace);
    this.pointers();
    window.addEventListener('keydown', (e) => this.keydown(e));
    window.addEventListener('keyup', (e) => (this.transformer.snap = e.ctrlKey || e.metaKey));
    onDrop(this.stage, (files) => void this.import(files));
  }

  async start() {
    const given = await carried().catch(() => undefined);
    if (given?.length) {
      this.project.fresh(given[0].name);
      this.scene.reset(given.map((g) => ({ ...g, matrix: IDENTITY, visible: true })), 1);
      this.project.changed();
    } else {
      const last = await this.project.last();
      if (last) this.scene.reset(last, 0, this.project.unit);
      else {
        this.project.fresh();
        const cat = await readSample('signed');
        // On the grid, in the middle.
        const { min, max } = boxOf(cat.mesh);
        const matrix = new Matrix4().makeTranslation(-(min[0] + max[0]) / 2, -(min[1] + max[1]) / 2, -min[2]).elements;
        const mesh = transformed(cat.mesh, matrix);
        // A ball cuts it, ready to be dragged through.
        const { min: low, max: high } = boxOf(mesh);
        const size = high.map((v, k) => v - low[k]);
        const ball = (await engine.call('primitive', { shape: 'sphere', size: Math.max(...size) * 0.42, detail: 32 })).value;
        const place = new Matrix4().makeTranslation(high[0] - size[0] * 0.2, low[1] + size[1] * 0.3, high[2] - size[2] * 0.2).elements;
        this.scene.reset([
          { id: 2, name: 'Ball', mesh: ball, matrix: place, visible: true },
          { id: 1, name: 'Cat', mesh, matrix: IDENTITY, visible: true, modifiers: [{ id: 1, op: 'boolean', on: true, target: 2, values: { operation: 'difference' } }] },
        ], 1);
        this.sample = this.scene.objects;
        this.setTool('move');
        this.say('');
      }
    }
    this.name.textContent = this.project.name;
    this.view.look('home', undefined, false);
  }

  // =============================================================== interface

  private buildBar() {
    const menus: [string, () => (MenuEntry | 'line')[]][] = [
      ['File', () => this.fileMenu()],
      ['Edit', () => this.editMenu()],
      ['Add', () => this.addMenu()],
      ['Object', () => this.objectMenu()],
      ['View', () => this.viewMenu()],
      ['Help', () => this.helpMenu()],
    ];
    const nav = $('.editor-menus', this.bar);
    for (const [label, entries] of menus) {
      const b = element('button', '', label);
      b.type = 'button';
      b.setAttribute('aria-haspopup', 'menu');
      b.addEventListener('click', () => showMenu(b, entries()));
      // With one menu open, the pointer opens the next.
      b.addEventListener('pointerenter', (e) => {
        if (e.pointerType === 'mouse' && menuOpen() && b.getAttribute('aria-expanded') !== 'true') showMenu(b, entries());
      });
      nav.append(b);
    }
    const project = $('.editor-project', this.bar);
    this.name.type = 'button';
    this.name.dataset.tip = 'Rename the project';
    this.name.addEventListener('click', () =>
      this.rename(this.name, this.project.name, (value) => {
        this.project.name = value;
        this.name.textContent = value;
        this.project.changed();
      }),
    );
    project.append(this.name, this.saved);
    this.undoButton.addEventListener('click', () => this.undo());
    this.redoButton.addEventListener('click', () => this.redo());
    const save = element('button', 'button button--dark editor-export', 'Export');
    save.type = 'button';
    save.dataset.tip = 'Save as STL, 3MF, OBJ, PLY, GLB, glTF or USDZ';
    save.dataset.key = key('Ctrl E');
    save.addEventListener('click', () => this.export());
    $('.theme-toggle', this.bar).after(save);
    project.after(this.undoButton, this.redoButton);
  }

  private buildTools() {
    const column = $('.editor-tools');
    const add = (tool: Tool, name: IconName, label: string, tip: string, shortcut: string) => {
      const b = iconButton(name, label, { tip, key: shortcut });
      b.addEventListener('click', () => this.setTool(tool));
      this.toolButtons.set(tool, b);
      column.append(b);
    };
    add('select', 'select', 'Select', 'Click to select, Shift to add. Drag to turn the view.', 'Q');
    add('box', 'box', 'Box select', 'Drag a frame around things. Also Shift and drag with any tool.', 'B');
    column.append(element('hr'));
    add('move', 'move', 'Move', 'Drag an arrow. Ctrl snaps to the grid.', 'G');
    add('rotate', 'rotate', 'Rotate', 'Drag a ring. Ctrl snaps to 15°.', 'R');
    add('scale', 'scale', 'Scale', 'Drag a handle, or the middle for all sides.', 'S');
    column.append(element('hr'));
    const shapes = iconButton('plus', 'Add a shape', { key: 'Shift A' });
    shapes.setAttribute('aria-haspopup', 'menu');
    shapes.addEventListener('click', () => showMenu(shapes, this.addMenu()));
    column.append(shapes);
    this.setTool('select');
  }

  private buildStage() {
    const top = element('div', 'editor-over');
    const segmented = (label: string, options: [value: string, icon: IconName | '', text: string, tip: string, key?: string][], pick: (value: string) => void) => {
      const group = element('div', 'segmented');
      group.setAttribute('role', 'radiogroup');
      group.setAttribute('aria-label', label);
      for (const [value, name, text, tip, shortcut] of options) {
        const b = element('button', '', name ? icon(name, 18) : text);
        b.type = 'button';
        b.role = 'radio';
        b.dataset.value = value;
        b.setAttribute('aria-label', text);
        b.dataset.tip = tip;
        if (shortcut) b.dataset.key = shortcut;
        b.addEventListener('click', () => pick(value));
        group.append(b);
      }
      return group;
    };
    this.modes = segmented('Mode', [['object', '', 'Object', 'Work with whole objects', 'Tab'], ['edit', '', 'Edit', 'Work with the vertices, edges and faces of the selected object', 'Tab']], (v) => (v === 'edit') !== !!this.edit && this.toggleEdit());
    this.elements = segmented('Select by', [['vertex', 'vertex', 'Vertices', 'Vertices', '1'], ['edge', 'edge', 'Edges', 'Edges', '2'], ['face', 'face', 'Faces', 'Faces. A double click takes everything flat around it.', '3']], (v) => this.setElement(v as Element));
    this.shadings = segmented('Shading', [['solid', 'solid', 'Solid', 'Solid'], ['edges', 'edges', 'Triangles', 'Solid with its triangles'], ['wire', 'wireframe', 'Wireframe', 'Wireframe'], ['xray', 'xray', 'See through', 'See through. A frame then also takes what is behind.', 'Alt Z']], (v) => this.setShading(v as Shading));
    const ortho = iconButton('ortho', 'Without perspective', { tip: 'Parallel lines stay parallel', key: '5' });
    ortho.setAttribute('aria-pressed', 'false');
    ortho.id = 'ortho';
    ortho.addEventListener('click', () => this.toggleOrtho());
    const frame = iconButton('frame', 'Focus', { tip: 'Brings the selection close. With nothing selected, shows everything.', key: 'F' });
    frame.addEventListener('click', () => this.frame());
    top.append(this.modes, this.elements, element('span', 'tool-spacer'), this.shadings, ortho, frame);
    this.stage.append(top, compass(this.view));
    this.buildGridSize();
    this.setShading('solid');
  }

  /** The length of a grid square, and what one unit of the numbers is. */
  private buildGridSize() {
    const b = element('button', 'grid-size');
    b.type = 'button';
    b.setAttribute('aria-haspopup', 'menu');
    b.dataset.tip = 'The width of a grid square. Click to choose what one unit is.';
    b.addEventListener('click', () =>
      showMenu(
        b,
        (Object.keys(UNIT_NAMES) as Unit[]).map((unit) => ({
          label: UNIT_NAMES[unit],
          checked: this.scene.state.unit === unit,
          tip: 'Only names the numbers. To convert the model, use Units and origin.',
          run: () => {
            if (this.op) this.closeOp(true);
            if (unit !== this.scene.state.unit) this.scene.commit('Name the unit', { unit });
          },
        })),
      ),
    );
    let shown = '';
    this.view.onFrame.add(() => {
      if (shown !== this.view.gridText) b.textContent = `Grid ${(shown = this.view.gridText)}`;
    });
    $('.editor-status').append(b);
  }

  private rename(el: HTMLElement, value: string, done: (value: string) => void) {
    const input = element('input', 'rename');
    input.value = value;
    input.setAttribute('aria-label', 'Name');
    el.replaceWith(input);
    input.focus();
    input.select();
    let over = false;
    const finish = (keep: boolean) => {
      if (over) return;
      over = true;
      input.replaceWith(el);
      const next = input.value.trim().slice(0, 80);
      if (keep && next && next !== value) done(next);
    };
    input.addEventListener('blur', () => finish(true));
    input.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') finish(true);
      if (e.key === 'Escape') finish(false);
    });
  }

  private say(text: string, link?: HTMLElement) {
    this.status.textContent = text || this.hint();
    if (link) this.status.append(' ', link);
  }

  /** What the mouse does now: the line to come back to. */
  private hint(): string {
    if (this.op) return 'Drag to look around. Nothing changes until you apply it.';
    if (!this.scene.objects.length) return 'Drop a file into the view, or add a shape.';
    if (this.edit && !this.edit.chosen.size && active(this.edit.object).length) return 'This is the mesh without its modifiers. They are back when you leave edit mode.';
    if (this.edit) return this.edit.chosen.size ? 'G move, R rotate, S scale, E extrude. Right-click for more.' : `Click ${{ vertex: 'a vertex', edge: 'an edge', face: 'a face' }[this.edit.mode]} to select it, Shift adds.`;
    if (this.sample && this.scene.selection.length) return 'Drag an arrow: the cut follows. Drop a file to start with your own model.';
    if (this.tool === 'box') return 'Drag a frame around what you want to select.';
    return this.scene.selection.length ? 'Double-click a model to edit its mesh. Right-click for more.' : 'Click a model to select it. Drag turns the view, right drag moves it.';
  }

  // ================================================================== menus

  private fileMenu(): (MenuEntry | 'line')[] {
    return [
      { label: 'New project', icon: 'file', run: () => this.newProject() },
      { label: 'Open…', icon: 'folder', key: key('Ctrl O'), tip: `${READABLE.replace(' or ', ', ')}, or a .crater project`, run: () => void this.openFiles() },
      { label: 'Projects in this browser…', run: () => void this.projects() },
      'line',
      { label: 'Save project file', icon: 'save', key: key('Ctrl S'), tip: 'A .crater file on your disk, with every object. Good for a backup or another computer.', run: () => void this.saveFile() },
      { label: 'Export…', key: key('Ctrl E'), run: () => void this.export() },
    ];
  }

  private editMenu(): (MenuEntry | 'line')[] {
    const any = this.scene.selection.length > 0;
    return [
      { label: `Undo ${(this.scene.undoLabel ?? '').toLowerCase()}`.trim(), icon: 'undo', key: key('Ctrl Z'), disabled: !this.scene.undoLabel, run: () => this.undo() },
      { label: `Redo ${(this.scene.redoLabel ?? '').toLowerCase()}`.trim(), icon: 'redo', key: key('Ctrl Shift Z'), disabled: !this.scene.redoLabel, run: () => this.redo() },
      'line',
      { label: 'Copy', key: key('Ctrl C'), disabled: !any, run: () => this.copy() },
      { label: 'Paste', key: key('Ctrl V'), disabled: !this.clipboard.length, run: () => this.paste() },
      { label: 'Duplicate', icon: 'duplicate', key: 'Shift D', disabled: !any || !!this.edit, run: () => this.duplicate() },
      { label: 'Delete', icon: 'trash', key: 'X', disabled: !any, run: () => this.remove() },
      'line',
      { label: 'Select all', key: 'A', run: () => this.selectAll() },
      { label: 'Select nothing', key: 'Alt A', run: () => this.selectNone() },
      { label: 'Invert selection', key: key('Ctrl I'), run: () => this.invert() },
    ];
  }

  private addMenu(): (MenuEntry | 'line')[] {
    return [...SHAPES.map(([shape, label]) => ({ label, icon: shape as IconName, run: () => void this.addShape(shape, label) })), 'line' as const, { label: 'From a file…', icon: 'folder' as const, run: () => void this.openFiles() }, { label: 'A sample…', run: () => this.samples() }];
  }

  private objectMenu(): (MenuEntry | 'line')[] {
    const n = this.scene.selection.length;
    const mirror = (k: number) => ({ label: `Mirror ${'XYZ'[k]}`, disabled: !n, run: () => this.place('Mirror', (_o) => new Matrix4().makeScale(k === 0 ? -1 : 1, k === 1 ? -1 : 1, k === 2 ? -1 : 1), true) });
    return [
      { label: 'Place on the grid', disabled: !n, tip: 'Moves it up or down until it stands on the ground', run: () => this.place('Place on the grid', (_o, box) => new Matrix4().makeTranslation(0, 0, -box.min[2])) },
      { label: 'Move to the middle', disabled: !n, run: () => this.place('Move to the middle', (_o, box) => new Matrix4().makeTranslation(-(box.min[0] + box.max[0]) / 2, -(box.min[1] + box.max[1]) / 2, 0)) },
      mirror(0),
      mirror(1),
      mirror(2),
      { label: 'Make the scale permanent', disabled: !n, tip: 'Writes position, rotation and scale into the mesh. The shape stays where it is.', run: () => this.bake() },
      { label: 'Origin to the middle', disabled: !n, tip: 'The model stays where it is. Position and rotation count from its middle.', run: () => this.origin(false) },
      { label: 'Apply the modifiers', disabled: !this.scene.selection.some((o) => active(o).length), tip: 'Writes them into the mesh. The shape stays the same.', run: () => void this.applyAll() },
      'line',
      { label: 'Join into one', disabled: n < 2, key: key('Ctrl J'), tip: 'One object with all their triangles. To melt them together, use Boolean.', run: () => void this.join() },
      { label: 'Hide', disabled: !n, key: 'H', run: () => this.hide() },
      { label: 'Show all', key: 'Alt H', disabled: this.scene.objects.every((o) => o.visible), run: () => this.showAll() },
      'line',
      { label: this.edit ? 'Leave edit mode' : 'Edit the mesh', key: 'Tab', disabled: !n && !this.edit, run: () => this.toggleEdit() },
    ];
  }

  private viewMenu(): (MenuEntry | 'line')[] {
    const look = (label: string, side: Side, k: string) => ({ label, key: k, run: () => this.view.look(side) });
    return [
      { label: 'Focus on the selection', icon: 'frame', key: 'F', disabled: !this.scene.selection.length, run: () => this.frame() },
      { label: 'Show everything', key: 'Shift F', disabled: !this.scene.objects.length, run: () => this.view.look('keep') },
      look('From an angle', 'home', 'Home'),
      'line',
      look('Front', 'front', 'Alt 1'),
      look('Right', 'right', 'Alt 3'),
      look('Top', 'top', 'Alt 7'),
      look('Back', 'back', ''),
      look('Left', 'left', ''),
      look('Bottom', 'bottom', ''),
      'line',
      { label: 'Without perspective', key: '5', checked: this.view.orthographic, run: () => this.toggleOrtho() },
      { label: 'See through', key: 'Alt Z', checked: this.shading === 'xray', run: () => this.setShading(this.shading === 'xray' ? 'solid' : 'xray') },
    ];
  }

  private helpMenu(): (MenuEntry | 'line')[] {
    return [
      { label: 'Keyboard and mouse', key: '?', run: () => this.shortcuts() },
      'line',
      { label: 'All free tools', run: () => (location.href = './tools/') },
      { label: 'About Crater', run: () => (location.href = './') },
      { label: 'Source on GitHub', run: () => void $<HTMLAnchorElement>('.github-link', this.bar).click() },
    ];
  }

  private context(at: { x: number; y: number }) {
    const run = (action: (typeof this.edits)[number]) => ({ label: action.label, icon: action.icon, key: action.key, disabled: !this.edit!.chosen.size && !action.free, run: action.run });
    if (this.edit) return showMenu(at, [{ label: 'Focus', icon: 'frame', key: 'F', run: () => this.frame() }, 'line', ...this.edits.map(run)]);
    const any = this.scene.selection.length > 0;
    showMenu(
      at,
      any
        ? [
            { label: 'Focus', icon: 'frame', key: 'F', run: () => this.frame() },
            { label: 'Edit the mesh', key: 'Tab', run: () => this.toggleEdit() },
            { label: 'Duplicate', icon: 'duplicate', key: 'Shift D', run: () => this.duplicate() },
            { label: 'Place on the grid', run: () => this.place('Place on the grid', (_o, box) => new Matrix4().makeTranslation(0, 0, -box.min[2])) },
            { label: 'Join into one', disabled: this.scene.selection.length < 2, key: key('Ctrl J'), run: () => void this.join() },
            { label: 'Hide', key: 'H', run: () => this.hide() },
            'line',
            { label: 'Delete', icon: 'trash', key: 'X', run: () => this.remove() },
          ]
        : this.addMenu(),
    );
  }

  // ================================================================== state

  /** Brings the view and the panels in line with the scene. */
  private refresh(content = true) {
    if (content) {
      // Moved is still the sample; anything more is the visitor's own work.
      const { objects } = this.scene;
      if (this.sample?.length !== objects.length || this.sample.some((o, i) => o.mesh !== objects[i].mesh || o.modifiers !== objects[i].modifiers)) this.sample = undefined;
      if (this.op) this.closeOp();
      this.project.unit = this.view.unit = this.scene.state.unit;
      const seen = new Set<number>();
      for (const o of this.scene.objects) {
        seen.add(o.id);
        let item = this.items.get(o.id);
        if (!item) {
          this.items.set(o.id, (item = this.view.add(o.mesh)));
          item.surface.userData.id = o.id;
        }
        item.matrix = o.matrix;
        item.group.visible = o.visible;
      }
      for (const [id, item] of this.items) {
        if (seen.has(id)) continue;
        this.view.remove(item);
        this.items.delete(id);
      }
      this.stack.update();
      this.meshes();
      if (this.edit) {
        const o = this.scene.get(this.edit.object.id);
        if (o?.visible) this.edit.adopt(o);
        else this.leaveEdit();
      }
      this.project.changed();
    }
    for (const [id, item] of this.items) item.selected = !this.edit && this.scene.state.selected.includes(id);
    this.undoButton.disabled = !this.scene.undoLabel;
    this.redoButton.disabled = !this.scene.redoLabel;
    this.drawOutliner();
    this.drawPanel();
    this.count();
    if (!this.op) this.say('');
    this.transformer.refresh();
  }

  /** Every object as it looks with its modifiers; what cuts another one only as a wire. */
  private meshes() {
    const helpers = this.stack.helpers();
    for (const o of this.scene.objects) {
      const item = this.items.get(o.id);
      const editing = this.edit?.object.id === o.id;
      if (!item || (editing && this.pending)) continue;
      const mesh = editing ? o.mesh : this.stack.view(o);
      if (item.mesh !== mesh) item.setMesh(mesh);
      const ghost = helpers.has(o.id) && !editing;
      if (!this.op && this.ghosts.has(o.id) !== ghost) {
        item.ghost = ghost;
        if (ghost) this.ghosts.add(o.id);
        else this.ghosts.delete(o.id);
      }
    }
  }
  private ghosts = new Set<number>();

  /** The stack has something new, or came to rest. */
  private recalculated() {
    this.meshes();
    this.showPace();
    const o = this.scene.active;
    if (o && !this.op && !this.edit) {
      this.modifiers.show(o);
      if (!this.transformer.active && !this.transformer.dragging) this.showNumbers(o);
    }
    if (this.telling && !this.stack.running) {
      this.telling = false;
      this.say('');
    }
    this.count();
    this.transformer.refresh();
  }

  /** How fast the result follows, while something is dragged. */
  private pace = element('p', 'editor-pace');
  private paceEnds = 0;
  private showPace() {
    const { ms, ops: done } = this.stack.spent;
    if (!this.stack.dragging || !done.length) return;
    this.pace.textContent = `${done.length > 1 ? plural(done.length, 'operation') : toolById.get(done[0])!.name} in ${duration(ms)}`;
    this.pace.classList.add('on');
    clearTimeout(this.paceEnds);
    this.paceEnds = window.setTimeout(() => this.pace.classList.remove('on'), 1500);
  }

  private boxes = new WeakMap<MeshData, Box>();
  private showNumbers(o: SceneObject, matrix = o.matrix) {
    const mesh = this.stack.mesh(o);
    let box = this.boxes.get(mesh);
    if (!box) this.boxes.set(mesh, (box = boxOf(mesh)));
    this.numbers.show(matrix, box);
  }

  private count() {
    if (this.edit) {
      const name = { vertex: ['vertex', 'vertices'], edge: ['edge', 'edges'], face: ['triangle', 'triangles'] }[this.edit.mode];
      this.counts.textContent = `${number(this.edit.chosen.size)} of ${plural(this.edit.total, name[0], name[1])}`;
      return;
    }
    const list = this.scene.selection.length ? this.scene.selection : this.scene.objects;
    this.counts.textContent = list.length ? `${this.scene.selection.length ? '' : 'All: '}${plural(list.length, 'object')}, ${plural(list.reduce((n, o) => n + triangles(this.stack.mesh(o)), 0), 'triangle')}` : '';
  }

  private drawOutliner() {
    const { objects, selected } = { objects: this.scene.objects, selected: this.scene.state.selected };
    const helpers = this.stack.helpers();
    this.outliner.replaceChildren(
      ...objects.map((o) => {
        const row = element('li', selected.includes(o.id) ? 'is-on' : '');
        if (!o.visible) row.classList.add('is-hidden');
        const pick = element('button', 'outliner-name', `${icon(helpers.has(o.id) ? 'boolean' : 'object', 16)}<span></span>`);
        pick.type = 'button';
        if (helpers.has(o.id)) pick.dataset.tip = `Used by ${objects.filter((x) => active(x).some((m) => m.target === o.id)).map((x) => x.name).join(', ')}. It is not exported on its own.`;
        const label = $('span', pick);
        label.textContent = o.name;
        pick.setAttribute('aria-pressed', String(selected.includes(o.id)));
        pick.addEventListener('click', (e) => {
          if (e.detail > 1) return;
          if (this.edit) this.leaveEdit();
          this.scene.select(e.shiftKey || e.metaKey || e.ctrlKey ? (selected.includes(o.id) ? selected.filter((id) => id !== o.id) : [...selected, o.id]) : [o.id]);
        });
        const eye = iconButton(o.visible ? 'eye' : 'eye-off', o.visible ? 'Hide' : 'Show');
        eye.addEventListener('click', () => this.scene.update(o.visible ? 'Hide' : 'Show', new Map([[o.id, { visible: !o.visible }]])));
        const focus = iconButton('frame', `Focus on ${o.name}`, { tip: 'Focus' });
        focus.classList.add('outliner-focus');
        focus.disabled = !o.visible;
        focus.addEventListener('click', () => this.frame([o]));
        row.append(pick, focus, eye);
        row.addEventListener('dblclick', (e) => {
          if ((e.target as HTMLElement).closest('.tool-icon')) return;
          const current = [...this.outliner.children][objects.indexOf(o)];
          this.rename($('.outliner-name', current), o.name, (name) => this.scene.update('Rename', new Map([[o.id, { name }]])));
        });
        return row;
      }),
    );
    if (!objects.length) this.outliner.append(element('li', 'outliner-empty', 'Drop a file into the view, or add a shape.'));
  }

  private async factsOf(mesh: MeshData): Promise<Facts> {
    let facts = this.facts.get(mesh);
    if (!facts) this.facts.set(mesh, (facts = (await engine.call('facts', { mesh })).value));
    return facts;
  }

  // ================================================================== panel

  private drawPanel() {
    if (this.op) return;
    if (this.edit) return this.panel.replaceChildren(...this.editPanel());
    const o = this.scene.active;
    if (!this.tabs) {
      this.tabs = element('div', 'segmented panel-tabs');
      this.tabs.setAttribute('role', 'tablist');
      for (const [id, label] of [['tools', 'Tools'], ['modifiers', 'Modifiers'], ['object', 'Object']] as const) {
        const b = element('button', '', label);
        b.type = 'button';
        b.role = 'tab';
        b.dataset.tab = id;
        b.addEventListener('click', () => {
          this.tab = id;
          this.drawPanel();
        });
        this.tabs.append(b);
      }
    }
    for (const b of this.tabs.querySelectorAll('button')) {
      const on = b.dataset.tab === this.tab;
      b.setAttribute('aria-selected', String(on));
      b.setAttribute('aria-checked', String(on));
      if (b.dataset.tab === 'modifiers') b.innerHTML = `Modifiers${o?.modifiers?.length ? ` <small>${o.modifiers.length}</small>` : ''}`;
    }
    if (o) {
      this.showNumbers(o);
      this.modifiers.show(o);
    }
    const none = (text: string) => element('p', 'tool-status', text);
    const content = {
      tools: () => this.toolList(),
      modifiers: () => (o ? this.modifiers.el : none('Select an object to give it modifiers.')),
      object: () => (o ? this.objectPanel(o) : none('Select an object to see its numbers.')),
    }[this.tab]();
    const uses = o ? this.usesOf(o) : [];
    this.uses.replaceChildren(...uses);
    const parts = [...(o && !this.narrow.matches ? [this.numbers.el] : []), ...(uses.length ? [this.uses] : []), this.tabs, content];
    // What is already there stays: a field keeps its focus, a slider its drag.
    const now = [...this.panel.children];
    if (now.length !== parts.length || parts.slice(0, -1).some((p, i) => p !== now[i])) this.panel.replaceChildren(...parts);
    else if (now.at(-1) !== content) now.at(-1)!.replaceWith(content);
  }
  private tabs?: HTMLElement;

  /** What works with this object: "Cuts Cat", which leads to that modifier. */
  private uses = element('div', 'panel-uses');
  private usesOf(o: SceneObject): HTMLElement[] {
    return this.scene.objects.flatMap((user) =>
      active(user).filter((m) => m.target === o.id && user.id !== o.id).map((m) => {
        const how = m.op === 'boolean' ? { union: 'Joined to', intersection: 'Overlapped with' }[m.values.operation as string] ?? 'Cuts' : 'Added around';
        const b = element('button', '', `${icon(toolById.get(m.op)!.icon, 18)}<span>${how} <u></u></span>`);
        b.type = 'button';
        $('u', b).textContent = user.name;
        b.dataset.tip = `Shows the ${toolById.get(m.op)!.name} of ${user.name}.`;
        b.addEventListener('click', () => {
          this.tab = 'modifiers';
          this.scene.select([user.id]);
          this.modifiers.reveal(m.id);
        });
        return b;
      }),
    );
  }

  private toolList(): HTMLElement {
    const box = element('div', 'tool-list');
    const none = !this.scene.selection.length;
    for (const group of GROUPS) {
      const grid = element('div', 'tool-grid');
      const title = element('h2');
      title.append(folding(group, group, (open) => (grid.hidden = !open)));
      box.append(title);
      for (const t of tools.filter((x) => x.group === group && !x.pageOnly)) {
        const b = element('button', '', `${icon(t.icon)}<span>${t.name}</span>`);
        b.type = 'button';
        b.dataset.op = t.id;
        const lonely = t.pair && this.scene.objects.filter((o) => o.visible).length < 2;
        b.dataset.tip = none ? `${t.tip} Select an object first.` : lonely ? `${t.tip} Needs a second object.` : t.tip;
        // Not `disabled`: the tooltip says what is missing.
        b.setAttribute('aria-disabled', String(none || !!lonely));
        b.addEventListener('click', () => !(none || lonely) && void this.openOp(t.id));
        grid.append(b);
      }
      box.append(grid);
    }
    return box;
  }

  private objectPanel(o: SceneObject): HTMLElement {
    const box = element('div', 'object-panel');
    if (this.narrow.matches) box.append(this.numbers.el);
    const mesh = this.stack.mesh(o);
    const scale = new Vector3();
    new Matrix4().fromArray(o.matrix).decompose(new Vector3(), new Quaternion(), scale);
    const rows = element('dl', 'tool-rows');
    const fill = (list: [string, string][]) => rows.replaceChildren(...list.flatMap(([k, v]) => [element('dt', '', k), element('dd', '', v)]));
    const basics: [string, string][] = [['Triangles', number(triangles(mesh))], ['Vertices', number(mesh.positions.length / 3)]];
    fill(basics);
    void this.factsOf(mesh).then((facts) => {
      const grow = Math.abs(new Matrix4().fromArray(o.matrix).determinant());
      const even = Math.max(...scale.toArray().map(Math.abs)) / Math.min(...scale.toArray().map(Math.abs)) < 1.0001;
      fill([
        ...basics,
        ['Watertight', isClosed(facts) ? 'Yes' : 'No'],
        ...(facts.openEdges ? [['Open edges', number(facts.openEdges)] as [string, string]] : []),
        ...(isClosed(facts) ? [['Volume', figure(Math.abs(facts.volume) * grow)] as [string, string]] : []),
        // Stretched unevenly, the area is not a simple product.
        ...(even ? [['Surface area', figure(facts.area * grow ** (2 / 3))] as [string, string]] : []),
      ]);
    });
    box.append(rows);
    return box;
  }

  // ============================================================= operations

  private asked?: object;
  private async openOp(id: string) {
    if (MODIFIERS.has(id)) return this.addModifier(id);
    const t = toolById.get(id)!;
    const chosen = this.scene.selection;
    let objects = [chosen.at(-1)!];
    if (t.pair) {
      const others = this.scene.objects.filter((o) => o.visible);
      const second = chosen.length > 1 ? chosen : [others.filter((o) => o !== chosen[0]).at(-1)!, chosen[0]];
      // The older object is the model, the newer one works on it.
      objects = second.slice(0, 2).sort((a, b) => others.indexOf(a) - others.indexOf(b));
    }
    this.closeOp();
    const asked = (this.asked = {});
    const input = await this.inputOf(objects);
    if (id === 'units') this.together(input);
    // Meanwhile another one was opened, or an undo took the object away.
    if (asked !== this.asked || objects.some((o) => this.scene.get(o.id) !== o)) return;
    const options = new Options(ops[id].params(input), () => void this.runOp(), ops[id].link?.(input));
    const op: Running = (this.op = { id, objects, options, busy: false, stale: false, keepTool: false, closed: false });
    this.transformer.tool = undefined;
    this.drawOp();
    this.say('');
    if (ops[id].manual) this.sayOp('Place the model roughly, then press Align.');
    else void this.runOp(op);
  }

  private async inputOf(objects: SceneObject[]): Promise<Input> {
    await this.stack.settled();
    const one = async (o: SceneObject) => {
      const mesh = this.worldMesh(o);
      return { mesh, facts: await this.factsOf(mesh) };
    };
    const [first, other] = await Promise.all(objects.map(one));
    return { ...first, other };
  }

  /** Units and origin work on the whole selection, and know the unit once it was set. */
  private together(input: Input) {
    if (this.scene.selection.length) input.box = this.boxAround(this.scene.selection);
    if (this.scene.state.unit !== 'mm') input.unit = this.scene.state.unit;
  }

  /** Lengths in the settings are lengths in the scene, so operations see the mesh as it stands there. */
  private worldMeshes = new WeakMap<MeshData, { key: string; mesh: MeshData }>();
  private worldMesh(o: SceneObject): MeshData {
    const id = o.matrix.join();
    const own = this.stack.mesh(o);
    if (id === IDENTITY.join()) return own;
    const kept = this.worldMeshes.get(own);
    if (kept?.key === id) return kept.mesh;
    const mesh = transformed(own, o.matrix);
    this.worldMeshes.set(own, { key: id, mesh });
    return mesh;
  }

  private drawOp() {
    const op = this.op!;
    const t = toolById.get(op.id)!;
    const head = element('header', 'op-head');
    const back = iconButton('back', 'Back to the tools', { key: 'Esc' });
    back.addEventListener('click', () => this.closeOp(true));
    const title = element('h2', '', t.name);
    const info = element('button', 'info', icon('info', 14));
    info.type = 'button';
    info.dataset.tip = t.tip;
    info.setAttribute('aria-label', `About ${t.name}`);
    title.append(info);
    head.append(back, title);
    const pair = element('div', 'op-pair');
    if (t.pair) {
      [t.pair.first, t.pair.second].forEach((label, i) => {
        const field = element('label', 'control', `<span class="control-label">${label}</span><span class="select"><select></select></span>`);
        const select = $<HTMLSelectElement>('select', field);
        for (const o of this.scene.objects.filter((x) => x.visible)) select.add(new Option(o.name, String(o.id), false, o.id === op.objects[i].id));
        select.addEventListener('change', () => {
          const next = this.scene.get(Number(select.value))!;
          // The same object twice makes no sense: they change places.
          if (next.id === op.objects[1 - i].id) op.objects.reverse();
          else op.objects[i] = next;
          this.drawOp();
          if (!ops[op.id].manual) void this.runOp();
        });
        pair.append(field);
      });
      const swap = element('button', 'tool-link', 'Swap');
      swap.type = 'button';
      swap.addEventListener('click', () => {
        op.objects.reverse();
        this.drawOp();
        if (!ops[op.id].manual) void this.runOp();
      });
      pair.append(swap);
    }
    const settings = element('div', 'tool-settings');
    settings.append(op.options.el);
    const foot = element('div', 'op-foot');
    const shows = ['check', 'curvature', 'compare', 'slice'].includes(op.id);
    if (!shows) {
      const apply = element('button', 'button button--dark', ops[op.id].verb ?? 'Apply');
      apply.type = 'button';
      apply.dataset.key = 'Enter';
      apply.id = 'op-apply';
      apply.disabled = !op.outcome && !ops[op.id].manual;
      apply.addEventListener('click', () => void this.applyOp());
      foot.append(apply);
    }
    const cancel = element('button', 'button button--line', shows ? 'Done' : 'Cancel');
    cancel.type = 'button';
    cancel.addEventListener('click', () => this.closeOp(true));
    foot.append(cancel);
    if (shows && op.id !== 'check') {
      const page = element('a', 'tool-edit', op.id === 'slice' ? 'Save as SVG on its own page' : 'Save the shades on its own page');
      page.href = `./tools/${t.slug}/`;
      page.addEventListener('click', (e) => {
        e.preventDefault();
        void import('../tools/store').then(async ({ carry }) => {
          await carry([{ name: op.objects[0].name, mesh: this.worldMesh(op.objects[0]) }]);
          location.href = page.href;
        });
      });
      foot.append(page);
    }
    this.panel.replaceChildren(head, pair, settings, element('dl', 'tool-rows'), element('p', 'tool-status op-status'), foot);
  }

  private sayOp(text: string, action?: string, run?: () => void, bar?: HTMLElement) {
    const line = this.panel.querySelector('.op-status');
    if (line) sayIn(line, text, action, run, bar);
  }

  private async runOp(op = this.op!) {
    if (op.busy) {
      op.stale = true;
      return;
    }
    op.busy = true;
    op.stale = false;
    const { id, objects } = op;
    const def = ops[id];
    const work = new Working(id, objects.map((o) => o.mesh), (text, bar) => op === this.op && this.sayOp(text, 'Stop', () => engine.cancel(), bar));
    try {
      const input = await this.inputOf(objects);
      if (op !== this.op) return;
      if (id === 'units') this.together(input);
      const broken = def.closed && [[objects[0], input.facts] as const, ...(def.closed === 'both' ? [[objects[1], input.other!.facts] as const] : [])].find(([, facts]) => !isClosed(facts));
      if (broken) {
        work.end();
        this.showOp(op);
        if (op === this.op) this.sayOp(`${broken[0].name} is not watertight, and this needs a closed model.`, 'Make it watertight', () => {
          this.closeOp();
          this.scene.select([broken[0].id]);
          void this.openOp('watertight');
        });
        return;
      }
      const values = { ...op.options.values };
      const outcome = await def.run(input, values);
      work.end(outcome.ms);
      if (op !== this.op) return;
      op.outcome = outcome;
      if (outcome.pose) return this.keepPose(op);
      this.showOp(op, input);
      this.sayOp([outcome.note, outcome.ms ? duration(outcome.ms) : ''].filter(Boolean).join('   '));
    } catch (error) {
      if (op !== this.op) return;
      op.outcome = undefined;
      this.showOp(op);
      this.sayOp(error instanceof Cancelled ? 'Stopped. Change a setting to start again.' : friendly(error));
    } finally {
      work.end();
      op.busy = false;
      if (op.stale && op === this.op) void this.runOp(op);
    }
  }

  /** The result in place of the objects it came from. */
  private showOp(op: Running, input?: Input) {
    const o = op.outcome;
    const [first, second] = op.objects;
    const def = ops[op.id];
    if (o?.place) {
      // Only another size and place: the objects themselves show it.
      const place = this.placeFor(op);
      for (const x of place.objects) this.items.get(x.id)!.matrix = place.matrix.clone().multiply(new Matrix4().fromArray(x.matrix)).elements;
      const point = o.place.shift.map((v) => 0 - v);
      this.view.unit = op.options.values.to as Unit;
      this.view.origin = this.zero.point = point;
      // The grid goes to the new zero. Only another size moves the view.
      if (place.factor !== (op.framed ?? 1)) this.view.look('keep', this.view.sphere(place.objects.map((x) => this.items.get(x.id)!)), false);
      op.framed = place.factor;
    }
    let mesh = o?.place ? undefined : o?.preview ?? o?.mesh ?? (o?.tone ? input!.mesh : undefined);
    let tone = o?.tone;
    if (o?.parts && !tone) {
      mesh = merged(o.parts);
      tone = new Float32Array(triangles(mesh));
      let at = 0;
      o.parts.forEach((p, i) => tone!.fill(op.id === 'split' ? (i ? 0.45 : 1) : toneOf(i), at, (at += triangles(p))));
    }
    if (!mesh && o?.lines) mesh = input!.mesh;
    if (mesh) {
      op.preview ??= this.view.add(mesh);
      op.preview.setMesh(mesh, tone);
      op.preview.ink.setSegments(o!.lines ?? new Float32Array());
    }
    if (op.preview) op.preview.group.visible = !!mesh;
    this.items.get(first.id)!.group.visible = !mesh;
    for (const item of this.items.values()) item.selected = false;
    if (second) {
      const item = this.items.get(second.id)!;
      item.ghost = !!mesh && op.id !== 'compare';
      item.group.visible = op.id !== 'compare';
    }
    this.view.setPlane(def.plane && input ? def.plane(input, op.options.values) : undefined, extent(input?.mesh ?? first.mesh) * 1.35);
    this.panel.querySelector('.tool-rows')?.replaceChildren(...(o?.rows ?? []).flatMap(([k, v]) => [element('dt', '', k), element('dd', '', v)]));
    const apply = this.panel.querySelector<HTMLButtonElement>('#op-apply');
    if (apply) apply.disabled = !this.changes(op);
    this.view.invalidate();
  }

  /** Whether the result is anything but the object as it was. */
  private changes(op: Running) {
    const o = op.outcome;
    return !!o && ((o.parts?.length ?? 0) > 1 || (!!o.mesh && o.mesh !== this.worldMesh(op.objects[0])));
  }

  private keepPose(op: Running) {
    const o = op.objects[0];
    const matrix = new Matrix4().fromArray(op.outcome!.pose!).multiply(new Matrix4().fromArray(o.matrix)).toArray();
    const note = op.outcome!.note;
    this.scene.update('Align', new Map([[o.id, { matrix }]]));
    this.say(note ?? '');
  }

  private async applyOp() {
    const op = this.op;
    if (!op) return;
    if (ops[op.id].manual) return void this.runOp(op);
    // A click right after a change of a setting waits for its result.
    while (op.busy && op === this.op) await new Promise((r) => setTimeout(r, 30));
    const { outcome, objects, id } = op;
    if (op !== this.op || !outcome || !this.changes(op)) return;
    if (outcome.place) return this.applyPlace(op);
    const [first] = objects;
    const back = new Matrix4().fromArray(first.matrix).invert().elements;
    const local = (mesh: MeshData) => (first.matrix.join() === IDENTITY.join() ? mesh : transformed(mesh, back));
    const list = outcome.parts ?? [outcome.mesh!];
    const name = (i: number) => (list.length === 1 ? first.name : `${first.name} ${i + 1}`);
    this.scene.replace(toolById.get(id)!.name, first.id, list.map((mesh, i) => ({ name: name(i), mesh: local(mesh), matrix: first.matrix, visible: true })));
    this.say(`${toolById.get(id)!.name} done. ${outcome.note ?? ''}`);
  }

  private closeOp(redraw = false) {
    const op = this.op;
    if (!op) return;
    this.op = undefined;
    if (op.busy) engine.cancel();
    if (op.preview) this.view.remove(op.preview);
    this.view.setPlane();
    for (const x of op.objects) {
      const item = this.items.get(x.id);
      const o = this.scene.get(x.id);
      if (!item) continue;
      item.ghost = this.ghosts.has(x.id);
      item.group.visible = o?.visible ?? false;
    }
    if (op.outcome?.place) {
      for (const o of this.scene.objects) this.items.get(o.id)!.matrix = o.matrix;
      this.zero.point = undefined;
      this.view.origin = [0, 0, 0];
      this.view.unit = this.scene.state.unit;
      if (redraw && (op.framed ?? 1) !== 1) this.view.look('keep', this.view.sphere(), false);
    }
    this.meshes();
    this.setTool(this.tool);
    if (redraw) this.refresh(false);
  }

  /** The selection with everything that cuts it, moved and sized together. */
  private placeFor(op: Running) {
    const objects = new Set<SceneObject>();
    const add = (o?: SceneObject) => {
      if (!o || objects.has(o)) return;
      objects.add(o);
      for (const m of o.modifiers ?? []) if (m.target !== undefined) add(this.scene.get(m.target));
    };
    const chosen = this.scene.selection.length ? this.scene.selection : op.objects;
    chosen.forEach(add);
    const { factor, shift } = placeOf(op.options.values);
    return { objects: [...objects], factor, shift, matrix: new Matrix4().makeScale(factor, factor, factor) };
  }

  /** The size goes into the mesh, so the scale stays what it was; lengths in modifiers grow along. */
  private applyPlace(op: Running) {
    const { objects, factor, shift, matrix } = this.placeFor(op);
    const unit = op.options.values.to as Unit;
    matrix.setPosition(shift[0], shift[1], shift[2]);
    const grow = new Matrix4().makeScale(factor, factor, factor);
    const smaller = grow.clone().invert();
    const changes = new Map<number, Partial<SceneObject>>(
      objects.map((o) => [
        o.id,
        {
          mesh: factor === 1 ? o.mesh : transformed(o.mesh, grow.elements),
          matrix: matrix.clone().multiply(new Matrix4().fromArray(o.matrix)).multiply(smaller).toArray(),
          ...(o.modifiers && { modifiers: o.modifiers.map((m) => ({ ...m, values: Object.fromEntries(Object.entries(m.values).map(([k, v]) => [k, LENGTHS.has(k) ? (v as number) * factor : v])) })) }),
        },
      ]),
    );
    this.scene.commit('Units and origin', { objects: this.scene.objects.map((o) => ({ ...o, ...changes.get(o.id) })), unit });
    // Everything moved to the new zero, and the view with it.
    this.view.shift(shift);
    this.say('Units and origin done.');
  }

  // =============================================================== modifiers

  /** A new modifier at the end of the stack of the selected object. */
  private async addModifier(op: string) {
    const t = toolById.get(op)!;
    const chosen = this.scene.selection;
    if (!chosen.length) return this.say('Select an object first.');
    let model = chosen.at(-1)!;
    let targets: (number | undefined)[] = [undefined];
    if (t.pair) {
      const all = this.scene.objects.filter((o) => o.visible);
      const helpers = this.stack.helpers();
      const free = all.filter((o) => o !== chosen[0]);
      // The older object is the model, the newer ones work on it.
      const set = (chosen.length > 1 ? [...chosen] : [chosen[0], free.filter((o) => !helpers.has(o.id)).at(-1) ?? free.at(-1)].filter((o) => !!o)).sort((a, b) => all.indexOf(a) - all.indexOf(b));
      if (set.length < 2) return this.say(`${t.name} needs a second object.`);
      // Two objects cannot both work on each other.
      model = set.find((o) => set.every((x) => x === o || !this.stack.uses(x, o)))!;
      targets = set.filter((o) => o !== model).map((o) => o.id);
    }
    const input = await this.stack.inputFor(model);
    const o = this.scene.get(model.id);
    if (!o) return;
    const values = Object.fromEntries(ops[op].params(input).map((s) => [s.key, s.key === 'open' ? false : s.value]));
    const first = Math.max(0, ...(o.modifiers ?? []).map((m) => m.id)) + 1;
    const modifiers: Modifier[] = [...(o.modifiers ?? []), ...targets.map((target, i) => ({ id: first + i, op, values, on: true, target }))];
    this.tab = 'modifiers';
    // The new one has the room; the others fold.
    this.modifiers.fold(o);
    this.scene.commit(`Add ${t.name}`, { objects: this.scene.objects.map((x) => (x === o ? { ...o, modifiers } : x)), selected: [o.id] });
    this.panel.querySelector('.modifier:last-child')?.scrollIntoView({ block: 'nearest' });
  }

  private async applyModifiers(id: number, count: number) {
    const o = this.scene.get(id);
    if (!o?.modifiers) return;
    const mesh = await this.stack.upTo(o, count);
    // Meanwhile something else happened to it.
    if (this.scene.get(id) !== o) return;
    const done = o.modifiers.slice(0, count);
    if (done.some((m) => m.on && this.stack.step(o, m)?.error)) return this.say('One of these modifiers could not work. Fix or remove it first.');
    const modifiers = [...done.filter((m) => !m.on), ...o.modifiers.slice(count)];
    const objects = this.scene.objects.map((x) => (x === o ? { ...o, mesh, modifiers } : x));
    // A cutter has done its work, unless another object still uses it.
    const used = new Set(objects.flatMap((x) => (x.modifiers ?? []).map((m) => m.target)));
    const gone = new Set(done.filter((m) => m.on && m.op === 'boolean' && !used.has(m.target)).map((m) => m.target));
    this.scene.commit('Apply', { objects: objects.filter((x) => !gone.has(x.id)), selected: [id] });
    this.say('Applied.');
  }
  private async applyAll() {
    for (const { id } of this.scene.selection) await this.applyModifiers(id, this.scene.get(id)?.modifiers?.length ?? 0);
  }

  private repairFor(id: number, modifier: Modifier, which: 'first' | 'second') {
    const o = this.scene.get(which === 'first' ? id : (modifier.target ?? -1));
    if (!o) return;
    const list = [...(o.modifiers ?? [])];
    const repair: Modifier = { id: Math.max(0, ...list.map((m) => m.id)) + 1, op: 'watertight', values: {}, on: true };
    list.splice(which === 'first' ? list.findIndex((m) => m.id === modifier.id) : list.length, 0, repair);
    this.scene.update('Add Make watertight', new Map([[o.id, { modifiers: list }]]));
  }

  private swapModifier(id: number, modifier: Modifier) {
    const [o, t] = [this.scene.get(id), this.scene.get(modifier.target ?? -1)];
    if (!o || !t) return;
    const rest = o.modifiers!.filter((m) => m.id !== modifier.id);
    const other = (m: Modifier) => (m.target === undefined ? undefined : this.scene.get(m.target));
    if (rest.some((m) => other(m) === t || (other(m) && this.stack.uses(other(m)!, t)))) return this.say(`Another modifier of ${o.name} still uses ${t.name}.`);
    const list = [...(t.modifiers ?? []), { ...modifier, id: Math.max(0, ...(t.modifiers ?? []).map((m) => m.id)) + 1, target: o.id }];
    this.scene.commit('Swap', { objects: this.scene.objects.map((x) => (x === o ? { ...o, modifiers: rest } : x === t ? { ...t, modifiers: list } : x)), selected: [t.id] });
  }

  // =============================================================== edit mode

  /** What edit mode can do, for the panel, the right-click menu and the keys. */
  private edits: { label: string; icon: IconName; key?: string; tip: string; free?: boolean; run: () => void }[] = [
    { label: 'Extrude', icon: 'extrude', key: 'E', tip: 'Pulls the faces out and builds walls behind them.', run: () => this.extrude() },
    { label: 'Inset', icon: 'hollow', key: 'I', tip: 'Makes a smaller copy of the faces inside them.', run: () => this.inset() },
    { label: 'Subdivide', icon: 'subdivide', tip: 'Four triangles out of each selected one.', run: () => this.change('Subdivide', (e) => subdivideFaces(e.topology, e.faces()), true) },
    { label: 'Smooth', icon: 'smooth', tip: 'Evens out the selected part.', run: () => this.change('Smooth', (e) => relax(e.topology, e.vertices())) },
    { label: 'Merge', icon: 'vertex', key: 'M', tip: 'Joins the selected vertices into one, in their middle.', run: () => this.change('Merge', (e) => mergeVertices(e.topology, e.vertices())) },
    { label: 'Fill', icon: 'face', key: 'Shift F', tip: 'Closes selected open edges with new faces.', run: () => this.fill() },
    { label: 'Flip', icon: 'convert', tip: 'Turns the faces around: inside becomes outside.', run: () => this.change('Flip', (e) => flipFaces(e.topology, e.faces()), true) },
    { label: 'Separate', icon: 'separate', key: 'P', tip: 'Makes the selected faces an object of their own.', run: () => this.separate() },
    { label: 'Delete', icon: 'trash', key: 'X', tip: 'Removes the selection and the faces on it.', run: () => this.remove() },
  ];

  private toggleEdit() {
    if (this.edit) return this.leaveEdit(true);
    const o = this.scene.active;
    if (!o || !o.visible) return this.say('Select an object first.');
    if (this.op) this.closeOp();
    this.scene.select([o.id]);
    if (!this.soft.radius) this.soft.radius = extent(this.worldMesh(o)) * 0.15;
    const item = this.items.get(o.id)!;
    item.setMesh(o.mesh);
    if (this.ghosts.delete(o.id)) item.ghost = false;
    this.edit = new MeshEdit(this.view, this.items.get(o.id)!, o, this.element);
    this.stage.classList.add('is-editing');
    this.sync();
    this.refresh(false);
  }

  private leaveEdit(redraw = false) {
    this.edit?.leave();
    this.edit = undefined;
    this.meshes();
    this.stage.classList.remove('is-editing');
    this.sync();
    if (redraw) this.refresh(false);
  }

  private setElement(mode: Element) {
    this.element = mode;
    if (!this.edit) return;
    this.edit.setMode(mode);
    this.sync();
    this.refresh(false);
  }

  private sync() {
    const mark = (group: HTMLElement, value: string) => group.querySelectorAll('button').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.value === value)));
    mark(this.modes, this.edit ? 'edit' : 'object');
    mark(this.elements, this.edit?.mode ?? this.element);
    mark(this.shadings, this.shading);
  }

  private editPanel(): HTMLElement[] {
    const edit = this.edit!;
    const box = element('div', 'tool-list');
    const grid = element('div', 'tool-grid');
    for (const action of this.edits) {
      const b = element('button', '', `${icon(action.icon)}<span>${action.label}</span>`);
      b.type = 'button';
      b.dataset.tip = action.tip;
      if (action.key) b.dataset.key = action.key;
      b.setAttribute('aria-disabled', String(!edit.chosen.size));
      b.addEventListener('click', () => edit.chosen.size && action.run());
      grid.append(b);
    }
    const select = element('div', 'tool-grid');
    for (const [label, name, tip, shortcut, run] of [
      ['All', 'object', 'Selects the whole mesh', 'A', () => edit.all()],
      ['Invert', 'convert', 'Selects everything that is not', key('Ctrl I'), () => edit.invert()],
      ['Linked', 'align', 'Everything connected to the selection', 'L', () => edit.linked()],
      ['Grow', 'offset', 'One ring more around the selection', '+', () => edit.grow()],
      ['Open edges', 'edge', 'The rims of all holes, ready to fill', '', () => edit.openEdges()],
    ] as [string, IconName, string, string, () => void][]) {
      const b = element('button', '', `${icon(name)}<span>${label}</span>`);
      b.type = 'button';
      b.dataset.tip = tip;
      if (shortcut) b.dataset.key = shortcut;
      b.addEventListener('click', () => {
        run();
        this.element = edit.mode;
        this.sync();
        this.refresh(false);
      });
      select.append(b);
    }
    box.append(element('h2', '', 'Edit'), grid, element('h2', '', 'Select'), select);
    const size = extent(this.worldMesh(edit.object));
    const step = 10 ** Math.floor(Math.log10(size) - 2);
    const options = new Options(
      [
        { kind: 'toggle', key: 'on', label: 'Soft edit', hint: 'The surface around the selection follows, less with distance.', value: this.soft.on },
        ...(this.soft.on ? [{ kind: 'range' as const, key: 'radius', label: 'Reach', hint: 'How far the soft edge goes, along the surface.', min: step, max: Math.round(size / step) * step, value: this.soft.radius, step }] : []),
      ],
      (values) => {
        const toggled = values.on !== this.soft.on;
        this.soft.on = values.on as boolean;
        if (values.radius) this.soft.radius = values.radius as number;
        if (toggled) this.drawPanel();
      },
    );
    const settings = element('div', 'tool-settings edit-soft');
    settings.append(options.el);
    return [box, settings];
  }

  /** One edit of the mesh as one step. */
  private change(label: string, run: (edit: MeshEdit) => Edited | undefined, needsFaces = false) {
    const edit = this.edit;
    if (!edit?.chosen.size) return;
    if (needsFaces && !edit.faces().size) return this.say(`${label} needs at least one whole face.`);
    const result = run(edit);
    if (!result) return;
    this.scene.update(label, new Map([[edit.object.id, { mesh: result.mesh }]]));
    if (result.faces || result.vertices) edit.adopt(this.scene.get(edit.object.id)!, result.faces, result.vertices);
    this.refresh(false);
  }

  /** New faces first, then the pointer decides how far: both are one step in the history. */
  private pull(label: string, kind: Kind, build: (edit: MeshEdit) => Edited) {
    const edit = this.edit;
    if (!edit) return;
    const faces = edit.faces();
    if (!faces.size) return this.say(`${label} needs at least one whole face.`);
    const before = edit.object;
    const chosen = edit.chosen;
    const built = build(edit);
    const item = this.items.get(before.id)!;
    const object = { ...before, mesh: built.mesh };
    item.setMesh(built.mesh);
    edit.adopt(object, built.faces);
    this.pending = { label, before, chosen };
    const normal = edit.topology.normalOf(built.faces!).transformDirection(new Matrix4().fromArray(before.matrix));
    this.transformer.begin(kind, this.pointer, label);
    if (kind === 'move') this.transformer.along(normal);
  }
  private pending?: { label: string; before: SceneObject; chosen: Set<number> };

  private extrude() {
    this.pull('Extrude', 'move', (e) => extrudeFaces(e.topology, e.faces()));
  }
  private inset() {
    this.pull('Inset', 'scale', (e) => extrudeFaces(e.topology, e.faces()));
  }

  private fill() {
    this.change('Fill', (e) => {
      const result = fillLoops(e.topology, e.vertices());
      if (!result) this.say('Fill needs a closed ring of open edges. “Open edges” selects them all.');
      return result;
    });
  }

  private separate() {
    const edit = this.edit;
    if (!edit) return;
    const faces = edit.faces();
    if (!faces.size || faces.size === edit.topology.faceCount) return this.say('Select some of the faces, not all.');
    const { rest, part } = splitFaces(edit.topology, faces);
    const o = edit.object;
    this.scene.commit('Separate', { objects: [...this.scene.objects.map((x) => (x.id === o.id ? { ...x, mesh: rest } : x))] });
    this.leaveEdit();
    this.scene.add('Separate', [{ name: `${o.name} part`, mesh: part, matrix: o.matrix }]);
  }

  // =============================================================== transform

  private target(): Target | undefined {
    if (this.op) return;
    const edit = this.edit;
    if (edit) {
      if (!edit.chosen.size) return;
      const weights = edit.weights(this.soft.on ? this.soft.radius : 0);
      let mesh = edit.topology.mesh;
      return {
        pivot: edit.middle(),
        turn: new Quaternion(),
        preview: (delta) => {
          mesh = edit.moved(delta, weights);
          edit.item.move(mesh.positions);
          edit.show(mesh);
        },
        finish: (kind, keep) => {
          const pending = this.pending;
          this.pending = undefined;
          if (keep) {
            const label = pending?.label ?? { move: 'Move', rotate: 'Rotate', scale: 'Scale' }[kind];
            const faces = pending && new Set(edit.chosen);
            this.scene.update(label, new Map([[edit.object.id, { mesh }]]));
            if (faces && edit.mode === 'face') edit.adopt(this.scene.get(edit.object.id)!, faces);
            this.refresh(false);
          } else if (pending) {
            this.items.get(pending.before.id)!.setMesh(pending.before.mesh);
            edit.adopt(pending.before);
            edit.chosen = pending.chosen;
            edit.show();
            this.refresh(false);
          } else {
            edit.item.move(edit.topology.mesh.positions);
            edit.show();
          }
        },
      };
    }
    const list = this.scene.selection.filter((o) => o.visible);
    if (!list.length) return;
    const box = this.boxAround(list);
    const matrices = new Map<number, number[]>();
    const turn = new Quaternion();
    if (list.length === 1) new Matrix4().fromArray(list[0].matrix).decompose(new Vector3(), turn, new Vector3());
    return {
      pivot: new Vector3().fromArray(box.min).add(new Vector3().fromArray(box.max)).multiplyScalar(0.5),
      turn,
      preview: (delta) => {
        for (const o of list) {
          const matrix = delta.clone().multiply(new Matrix4().fromArray(o.matrix)).toArray();
          matrices.set(o.id, matrix);
          this.items.get(o.id)!.matrix = matrix;
        }
        this.stack.drag(matrices);
        const last = list.at(-1)!;
        this.showNumbers(last, matrices.get(last.id));
      },
      finish: (kind, keep) => {
        // The new places first: the results must not go back to the old ones in between.
        if (keep && matrices.size) {
          this.scene.update({ move: 'Move', rotate: 'Rotate', scale: 'Scale' }[kind], new Map([...matrices].map(([id, matrix]) => [id, { matrix }])));
          this.stack.drag();
        } else {
          this.stack.drag();
          for (const o of list) this.items.get(o.id)!.matrix = o.matrix;
          this.showNumbers(list.at(-1)!);
        }
      },
    };
  }

  private boxAround(list: SceneObject[]) {
    const boxes = list.map((o) => boxOf(this.worldMesh(o)));
    return { min: [0, 1, 2].map((k) => Math.min(...boxes.map((b) => b.min[k]))), max: [0, 1, 2].map((k) => Math.max(...boxes.map((b) => b.max[k]))) };
  }

  /** Moves each selected object by a matrix made from its own box. */
  private place(label: string, make: (o: SceneObject, box: { min: number[]; max: number[] }) => Matrix4, around = false) {
    const list = this.scene.selection;
    if (!list.length) return;
    const box = this.boxAround(list);
    const middle = new Vector3(...[0, 1, 2].map((k) => (box.min[k] + box.max[k]) / 2));
    const changes = new Map(
      list.map((o) => {
        let m = make(o, box);
        if (around) m = new Matrix4().makeTranslation(middle).multiply(m).multiply(new Matrix4().makeTranslation(middle.clone().negate()));
        return [o.id, { matrix: m.multiply(new Matrix4().fromArray(o.matrix)).toArray() }];
      }),
    );
    this.scene.update(label, changes);
  }

  // ================================================================= actions

  private undo() {
    if (this.transformer.active) return this.transformer.end(false);
    this.scene.undo();
  }
  private redo() {
    this.scene.redo();
  }

  private selectAll() {
    if (this.edit) return this.edit.all(), this.refresh(false);
    this.scene.select(this.scene.objects.filter((o) => o.visible).map((o) => o.id));
  }
  private selectNone() {
    if (this.edit) return this.edit.none(), this.refresh(false);
    this.scene.select([]);
  }
  private invert() {
    if (this.edit) return this.edit.invert(), this.refresh(false);
    this.scene.select(this.scene.objects.filter((o) => o.visible && !this.scene.state.selected.includes(o.id)).map((o) => o.id));
  }

  private remove() {
    if (this.edit) {
      const faces = this.edit.touched();
      if (faces.size === this.edit.topology.faceCount) {
        const { id } = this.edit.object;
        this.leaveEdit();
        return this.scene.remove([id]);
      }
      return this.change('Delete', (e) => ({ ...deleteFaces(e.topology, faces), faces: new Set() }));
    }
    if (this.scene.selection.length) this.scene.remove(this.scene.state.selected);
  }

  private copy() {
    if (!this.edit) this.clipboard = this.scene.selection;
  }
  private paste() {
    if (!this.clipboard.length) return;
    if (this.edit) this.leaveEdit();
    this.scene.add('Paste', this.clipboard);
  }
  private duplicate() {
    const list = this.scene.selection;
    if (!list.length || this.edit) return;
    this.scene.add('Duplicate', list);
    this.transformer.begin('move', this.pointer, 'Duplicate');
  }

  private async join() {
    await this.stack.settled();
    const list = this.scene.selection;
    if (list.length < 2) return;
    const active = list.at(-1)!;
    this.scene.replace('Join', active.id, [{ name: active.name, mesh: merged(list.map((o) => this.worldMesh(o))), matrix: IDENTITY, visible: true }], list.filter((o) => o !== active).map((o) => o.id));
  }
  private bake() {
    this.scene.update('Make the scale permanent', new Map(this.scene.selection.map((o) => [o.id, { mesh: transformed(o.mesh, o.matrix), matrix: IDENTITY }])));
  }

  /** The origin moves, the model stays. */
  private origin(bottom: boolean) {
    this.scene.update(
      'Move the origin',
      new Map(
        this.scene.selection.map((o) => {
          const { min, max } = boxOf(this.stack.mesh(o));
          const to = new Vector3(...([0, 1, 2].map((k) => (bottom && k === 2 ? min[k] : (min[k] + max[k]) / 2)) as [number, number, number]));
          return [o.id, { mesh: transformed(o.mesh, new Matrix4().makeTranslation(to.clone().negate()).elements), matrix: new Matrix4().fromArray(o.matrix).multiply(new Matrix4().makeTranslation(to)).toArray() }];
        }),
      ),
    );
  }

  private originMenu(): (MenuEntry | 'line')[] {
    const set = (label: string, change: (position: Vector3, turn: Quaternion, scale: Vector3) => void) => () =>
      this.scene.update(
        label,
        new Map(
          this.scene.selection.map((o) => {
            const [position, turn, scale] = [new Vector3(), new Quaternion(), new Vector3()];
            new Matrix4().fromArray(o.matrix).decompose(position, turn, scale);
            change(position, turn, scale);
            return [o.id, { matrix: new Matrix4().compose(position, turn, scale).toArray() }];
          }),
        ),
      );
    return [
      { label: 'Origin to the middle', tip: 'The model stays where it is. Position and rotation count from its middle.', run: () => this.origin(false) },
      { label: 'Origin to the bottom', tip: 'The model stays where it is. Position counts from the middle of its underside.', run: () => this.origin(true) },
      { label: 'Units and origin…', icon: 'units', tip: 'Inches to millimetres, and the model to zero', run: () => void this.openOp('units') },
      'line',
      { label: 'Position to zero', run: set('Move', (p) => p.set(0, 0, 0)) },
      { label: 'No rotation', run: set('Rotate', (_p, q) => q.identity()) },
      { label: 'Scale to 1', run: set('Scale', (_p, _q, s) => s.set(1, 1, 1)) },
      { label: 'Make the scale permanent', tip: 'Writes position, rotation and scale into the mesh. The shape stays where it is.', run: () => this.bake() },
    ];
  }
  private hide() {
    if (this.edit || !this.scene.selection.length) return;
    const ids = this.scene.state.selected;
    this.scene.commit('Hide', { objects: this.scene.objects.map((o) => (ids.includes(o.id) ? { ...o, visible: false } : o)), selected: [] });
  }
  private showAll() {
    this.scene.commit('Show all', { objects: this.scene.objects.map((o) => (o.visible ? o : { ...o, visible: true })) });
  }

  private async addShape(shape: Shape, name: string) {
    if (this.edit) this.leaveEdit();
    // As large as fits the scene: a third of it, or two grid squares when it is empty.
    const size = Number((this.scene.objects.length ? this.view.sphere().radius * 0.7 : 20).toPrecision(1));
    const { value: mesh } = await engine.call('primitive', { shape, size, detail: 24 });
    // On the grid, beside what is there: inside another model nobody would find it.
    const there = this.scene.objects.filter((o) => o.visible);
    const beside = there.length ? this.boxAround(there).max[0] + size * 0.7 : 0;
    const matrix = new Matrix4().makeTranslation(beside, 0, shape === 'plane' ? 0 : -boxOf(mesh).min[2]).toArray();
    this.scene.add(`Add ${name.toLowerCase()}`, [{ name, mesh, matrix }]);
    if (this.tool === 'select') this.setTool('move');
    this.view.look(there.length ? 'keep' : 'home', this.view.sphere());
  }

  private samples() {
    const body = element('div', 'tool-grid sample-grid');
    const { el } = dialog('Add a sample', body);
    for (const [feature, label] of SAMPLES) {
      const b = element('button', '', `${icon('object')}<span>${label}</span>`);
      b.type = 'button';
      b.addEventListener('click', async () => {
        el.close();
        const { mesh } = await readSample(feature);
        const { min, max } = boxOf(mesh);
        this.addMeshes([{ name: label, mesh: transformed(mesh, new Matrix4().makeTranslation(-(min[0] + max[0]) / 2, -(min[1] + max[1]) / 2, -min[2]).elements) }]);
      });
      body.append(b);
    }
  }

  private addMeshes(list: NamedMesh[]) {
    if (this.edit) this.leaveEdit();
    if (this.sample) {
      this.project.fresh(list[0].name);
      this.name.textContent = this.project.name;
      this.scene.reset(list.map((x) => ({ ...x, matrix: IDENTITY, visible: true })), list.length === 1 ? 1 : 0);
    } else this.scene.add('Open', list);
    this.view.look('home');
  }

  // =================================================================== files

  private async openFiles() {
    const files = await pickFiles(`${ACCEPT},.crater`, true);
    if (files.length) await this.import(files);
  }

  private async import(files: File[]) {
    const project = files.find((f) => f.name.endsWith('.crater'));
    try {
      if (project) {
        const { name, objects, unit } = await unpack(project);
        if (this.edit) this.leaveEdit();
        await this.project.store();
        this.project.fresh(name);
        this.scene.reset(objects, 0, unit);
        this.name.textContent = name;
        return this.view.look('home');
      }
      const list: NamedMesh[] = [];
      let hint = '';
      for (const file of modelsIn(files)) {
        this.say(`Reading ${file.name}…`);
        const { objects, note } = await readFile(file, files);
        list.push(...objects);
        hint ||= note ?? '';
      }
      this.addMeshes(list);
      used('Editor: opened a file');
      this.say(`${files.length === 1 ? `Opened ${files[0].name}.` : `Opened ${files.length} files.`} ${hint}`.trim());
    } catch (error) {
      this.say(friendly(error, Math.max(...files.map((f) => f.size))));
    }
  }

  private newProject() {
    void this.project.store();
    if (this.edit) this.leaveEdit();
    this.project.fresh();
    this.name.textContent = this.project.name;
    this.scene.reset([]);
    this.view.look('home');
  }

  private async saveFile() {
    try {
      const name = await this.project.saveFile();
      if (name) this.say(`Saved ${name}.`);
    } catch {
      this.say('The file could not be written.');
    }
  }

  private async projects() {
    await this.project.store();
    const body = element('div', 'project-list');
    const { el } = dialog('Projects in this browser', body);
    const draw = async () => {
      const list = await listProjects().catch(() => []);
      body.replaceChildren(
        ...list.map((p) => {
          const card = element('div', 'project-card');
          const open = element('button', 'project-open', `<img alt="" width="160" height="100" /><strong></strong><span>${plural(p.objects, 'object')}, ${new Date(p.updated).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })}</span>`);
          open.type = 'button';
          $<HTMLImageElement>('img', open).src = p.thumbnail;
          $('strong', open).textContent = p.name;
          open.addEventListener('click', async () => {
            const content = await this.project.open(p.id);
            if (content === 'busy') return void (($('span', open).textContent = 'Open in another tab'), 0);
            if (!content) return draw();
            el.close();
            if (this.edit) this.leaveEdit();
            this.scene.reset(content, 0, this.project.unit);
            this.name.textContent = this.project.name;
            this.view.look('home', undefined, false);
          });
          const remove = iconButton('trash', 'Delete');
          remove.addEventListener('click', async () => {
            if (!remove.classList.contains('is-sure')) {
              remove.classList.add('is-sure');
              remove.innerHTML = 'Delete?';
              return;
            }
            await deleteProject(p.id);
            // The open one goes on as a new project, if it changes again.
            if (p.id === this.project.id) this.newProjectId();
            await draw();
          });
          card.append(open, remove);
          return card;
        }),
      );
      if (!list.length) body.append(element('p', '', 'Nothing here yet. Projects are saved on their own while you work.'));
    };
    await draw();
  }

  private newProjectId() {
    this.project.fresh(this.project.name);
  }

  private async export() {
    await this.stack.settled();
    const helpers = this.stack.helpers();
    const whole = this.scene.objects.filter((o) => o.visible && !helpers.has(o.id));
    if (!this.scene.objects.length) return this.say('There is nothing to export yet.');
    const body = element('div', 'export-box');
    let format: Format = (localStorage.getItem('crater-format') as Format) || 'stl';
    const formats = element('div', 'segmented');
    const note = element('p', 'export-note');
    const chosen = this.scene.selection.length;
    const options = new Options(
      [
        { kind: 'toggle', key: 'selected', label: 'Only the selection', hint: 'Off saves every visible object, but not the ones that only cut another.', value: chosen > 0 && whole.some((o) => !this.scene.state.selected.includes(o.id)) },
        { kind: 'toggle', key: 'apart', label: 'One file for each object', hint: 'Only STL and PLY cannot keep several objects in one file.', value: false },
      ],
      () => draw(),
    );
    const list = () => (options.values.selected && chosen ? this.scene.selection : whole);
    const draw = () => {
      formats.querySelectorAll('button').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.value === format)));
      const n = list().length;
      note.textContent = `${plural(n, 'object')}, ${plural(list().reduce((t, o) => t + triangles(this.stack.mesh(o)), 0), 'triangle')}${n > 1 && options.values.apart ? ', as a ZIP' : ''}. ${FORMATS.find((f) => f.id === format)!.tip}`;
    };
    for (const f of FORMATS) {
      const b = element('button', '', f.label);
      b.type = 'button';
      b.dataset.value = f.id;
      b.dataset.tip = f.tip;
      b.addEventListener('click', () => ((format = f.id), draw()));
      formats.append(b);
    }
    const settings = element('div', 'tool-settings');
    settings.append(options.el);
    body.append(formats, settings, note);
    draw();
    void dialog('Export', body, [{ label: 'Cancel', value: '' }, { label: 'Save', value: 'save', dark: true }]).closed.then(async (value) => {
      if (value !== 'save') return;
      try {
        localStorage.setItem('crater-format', format);
        const parts = list().map((o) => ({ name: o.name, mesh: this.worldMesh(o) }));
        if (!parts.length) return this.say('Every object is hidden.');
        const name = parts.length === 1 && this.project.name === 'Untitled' ? parts[0].name : stem(`${this.project.name}.x`);
        if (options.values.apart && parts.length > 1) await saveAs(parts, format, name, true);
        else await saveAs(parts.length > 1 && (format === 'stl' || format === 'ply') ? [{ name, mesh: merged(parts.map((p) => p.mesh)) }] : parts, format, name);
        used('Editor: exported');
        this.say(`Exported ${name}.`, starLink('Star Crater on GitHub'));
      } catch (error) {
        this.say(friendly(error));
      }
    });
  }

  private shortcuts() {
    const rows: [string, [string, string][]][] = [
      ['View', [['Drag', 'Turn'], ['Right drag', 'Move the view'], ['Wheel or pinch', 'Zoom'], ['F', 'Focus'], ['Shift F', 'Show everything'], ['Alt 1, 3, 7', 'Front, right, top'], ['5', 'Without perspective'], ['Alt Z', 'See through']]],
      ['Select', [['Click', 'Select'], ['Shift click', 'Add or remove'], ['B, or Shift drag', 'Frame'], ['A', 'All'], ['Alt A', 'Nothing'], ['Tab', 'Edit the mesh'], ['1, 2, 3', 'Vertices, edges, faces'], ['L', 'Everything linked']]],
      ['Change', [['G', 'Move'], ['R', 'Rotate'], ['S', 'Scale'], ['then X, Y, Z', 'Along one axis'], ['then Shift X, Y, Z', 'On the other two axes'], ['then a number', 'By an exact amount'], ['Drag a number field', 'Change it; Shift faster, Alt finer'], ['Ctrl', 'Snap'], ['E', 'Extrude'], ['I', 'Inset'], ['Shift D', 'Duplicate'], ['X', 'Delete']]],
      ['Project', [[key('Ctrl Z'), 'Undo'], [key('Ctrl Shift Z'), 'Redo'], [key('Ctrl O'), 'Open'], [key('Ctrl S'), 'Save project file'], [key('Ctrl E'), 'Export']]],
    ];
    dialog('Keyboard and mouse', `<div class="keys">${rows.map(([title, list]) => `<section><h3>${title}</h3><dl>${list.map(([k, v]) => `<dt>${caps(k)}</dt><dd>${v}</dd>`).join('')}</dl></section>`).join('')}</div>`).el.classList.add('box--wide');
  }

  // ==================================================================== view

  private setTool(tool: Tool) {
    this.tool = tool;
    for (const [t, b] of this.toolButtons) b.setAttribute('aria-pressed', String(t === tool));
    this.stage.dataset.tool = tool;
    if (!this.op) this.transformer.tool = tool === 'select' || tool === 'box' ? undefined : tool;
  }

  private setShading(shading: Shading) {
    this.shading = shading;
    this.view.setShading(shading);
    this.sync();
  }

  private toggleOrtho() {
    this.view.orthographic = !this.view.orthographic;
    $('#ortho', this.stage).setAttribute('aria-pressed', String(this.view.orthographic));
  }

  /** Brings these objects close: the selection, or everything when there is none. */
  private frame(objects?: SceneObject[]) {
    if (!objects && this.edit?.chosen.size) {
      const m = new Matrix4().fromArray(this.edit.object.matrix);
      const p = this.edit.topology.mesh.positions;
      const middle = this.edit.middle();
      let r = 0;
      for (const v of this.edit.vertices()) r = Math.max(r, new Vector3().fromArray(p, v * 3).applyMatrix4(m).distanceTo(middle));
      const all = this.view.sphere([this.edit.item]);
      return this.view.look('keep', all.set(middle, Math.max(r * 1.5, all.radius * 0.12)));
    }
    const list = (objects ?? this.scene.selection).filter((o) => o.visible).map((o) => this.items.get(o.id)!);
    this.view.look('keep', this.view.sphere(list.length ? list : undefined));
  }

  // =========================================================== mouse, touch

  private pointers() {
    const { canvas } = this.view;
    const frame = element('div', 'select-frame');
    frame.hidden = true;
    this.stage.append(frame);
    let down: { x: number; y: number; button: number; box: boolean; id: number; moved?: boolean } | undefined;
    let last = { t: 0, x: 0, y: 0 };
    const at = (e: PointerEvent | MouseEvent) => {
      const r = canvas.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    // Before the camera and the gizmo see it.
    this.stage.addEventListener(
      'pointerdown',
      (e) => {
        if (e.target !== canvas) return;
        const p = (this.pointer = at(e));
        canvas.focus({ preventScroll: true });
        if (this.transformer.active) {
          this.transformer.end(e.button !== 2);
          e.stopPropagation();
          e.preventDefault();
          down = undefined;
          return;
        }
        const onGizmo = !!this.transformer.gizmo.object && !!this.transformer.gizmo.axis && e.pointerType === 'mouse';
        const box = e.button === 0 && !this.op && !onGizmo && (this.tool === 'box' || e.shiftKey);
        down = { ...p, button: e.button, box, id: e.pointerId };
        if (box) this.view.controls.enabled = false;
      },
      true,
    );
    window.addEventListener('pointermove', (e) => {
      this.pointer = at(e);
      this.transformer.pointer(this.pointer);
      if (!down || e.pointerId !== down.id) return;
      const [x, y] = [this.pointer.x, this.pointer.y];
      // A drag that comes back to its start is still no click.
      down.moved ||= Math.hypot(x - down.x, y - down.y) > 4;
      if (!down.box) return;
      const far = Math.hypot(x - down.x, y - down.y) > 4;
      frame.hidden = !far;
      const top = canvas.offsetTop;
      Object.assign(frame.style, { left: `${Math.min(x, down.x)}px`, top: `${Math.min(y, down.y) + top}px`, width: `${Math.abs(x - down.x)}px`, height: `${Math.abs(y - down.y)}px` });
    });
    window.addEventListener('pointerup', (e) => {
      const d = down;
      if (!d || e.pointerId !== d.id) return;
      down = undefined;
      const p = at(e);
      if (d.box) this.view.controls.enabled = true;
      const moved = d.moved || Math.hypot(p.x - d.x, p.y - d.y) > 4;
      if (d.box && !frame.hidden) {
        frame.hidden = true;
        this.boxSelect(Math.min(p.x, d.x), Math.min(p.y, d.y), Math.max(p.x, d.x), Math.max(p.y, d.y), e.shiftKey);
        return;
      }
      if (moved || this.transformer.dragging || this.op) return;
      if (d.button === 2) return this.rightClick(p, e);
      if (d.button !== 0 || (this.transformer.gizmo.object && this.transformer.gizmo.axis && e.pointerType === 'mouse')) return;
      const double = performance.now() - last.t < 350 && Math.hypot(p.x - last.x, p.y - last.y) < 8;
      last = { t: double ? 0 : performance.now(), ...p };
      this.click(p, e.shiftKey || e.metaKey || e.ctrlKey, double);
    });
    window.addEventListener('pointercancel', () => {
      if (down?.box) this.view.controls.enabled = true;
      frame.hidden = true;
      down = undefined;
    });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  private click(p: { x: number; y: number }, add: boolean, double: boolean) {
    if (this.edit) {
      this.edit.click(p.x, p.y, add, double);
      return this.refresh(false);
    }
    const hit = this.view.pick(p.x, p.y, this.items.values());
    const id = hit?.item.surface.userData.id as number | undefined;
    if (double && id !== undefined) {
      this.scene.select([id]);
      return this.toggleEdit();
    }
    const { selected } = this.scene.state;
    if (id === undefined) return add ? undefined : this.scene.select([]);
    this.scene.select(add ? (selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]) : [id]);
  }

  private rightClick(p: { x: number; y: number }, e: MouseEvent) {
    if (!this.edit) {
      const id = this.view.pick(p.x, p.y, this.items.values())?.item.surface.userData.id as number | undefined;
      if (id !== undefined && !this.scene.state.selected.includes(id)) this.scene.select([id]);
    }
    this.context({ x: e.clientX, y: e.clientY });
  }

  private boxSelect(x0: number, y0: number, x1: number, y1: number, add: boolean) {
    if (this.edit) {
      this.edit.box(x0, y0, x1, y1, add, this.shading === 'xray' || this.shading === 'wire');
      return this.refresh(false);
    }
    const inside = this.scene.objects.filter((o) => {
      if (!o.visible) return false;
      // A few hundred corners are enough to say that the frame touches it.
      const p = this.stack.mesh(o).positions;
      const m = new Matrix4().fromArray(o.matrix);
      const step = Math.max(1, Math.floor(p.length / 3 / 400)) * 3;
      for (let i = 0; i < p.length; i += step) {
        const q = this.view.project(new Vector3().fromArray(p, i).applyMatrix4(m));
        if (!q.behind && q.x >= x0 && q.x <= x1 && q.y >= y0 && q.y <= y1) return true;
      }
      return false;
    });
    const ids = inside.map((o) => o.id);
    this.scene.select(add ? [...this.scene.state.selected.filter((id) => !ids.includes(id)), ...ids] : ids);
  }

  // ================================================================ keyboard

  private keydown(e: KeyboardEvent) {
    const on = e.target as HTMLElement;
    if (on.closest('input:not([type=range]), textarea, select, dialog, .menu') || document.querySelector('dialog[open]')) return;
    this.transformer.snap = e.ctrlKey || e.metaKey;
    if (this.transformer.active) {
      if (this.transformer.key(e)) e.preventDefault();
      return;
    }
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const digit = /^Digit(\d)$/.exec(e.code)?.[1];
    const run = (action: () => void) => {
      e.preventDefault();
      action();
    };
    if (e.ctrlKey || e.metaKey) {
      const actions: Record<string, () => void> = {
        z: () => (e.shiftKey ? this.redo() : this.undo()),
        y: () => this.redo(),
        o: () => void this.openFiles(),
        s: () => void this.saveFile(),
        e: () => void this.export(),
        a: () => this.selectAll(),
        i: () => this.invert(),
        j: () => void this.join(),
        c: () => this.copy(),
        v: () => this.paste(),
      };
      // Text that is marked can still be copied.
      if (k === 'c' && String(getSelection())) return;
      if (actions[k] && !e.altKey) run(actions[k]);
      return;
    }
    // F or the point of the number pad, as in Blender; Shift F shows everything.
    if (!e.altKey && (e.code === 'NumpadDecimal' || (k === 'f' && !(e.shiftKey && this.edit)))) return run(() => (e.shiftKey ? this.view.look('keep') : this.frame()));
    if (this.op) {
      if (k === 'Escape') run(() => this.closeOp(true));
      else if (k === 'Enter' && !on.closest('button, a')) run(() => void this.applyOp());
      return;
    }
    if (k === 'Enter' || k === ' ') return; // the focused button's
    if (e.altKey) {
      if (digit === '1') run(() => this.view.look('front'));
      else if (digit === '3') run(() => this.view.look('right'));
      else if (digit === '7') run(() => this.view.look('top'));
      else if (e.code === 'KeyA') run(() => this.selectNone());
      else if (e.code === 'KeyH') run(() => this.showAll());
      else if (e.code === 'KeyZ') run(() => this.setShading(this.shading === 'xray' ? 'solid' : 'xray'));
      return;
    }
    if (e.shiftKey) {
      if (k === 'd') run(() => this.duplicate());
      else if (k === 'a') run(() => showMenu({ x: this.pointer.x + this.view.canvas.getBoundingClientRect().left, y: this.pointer.y + this.view.canvas.getBoundingClientRect().top }, this.addMenu()));
      else if (k === 'f' && this.edit) run(() => this.fill());
      else if (k === '?') run(() => this.shortcuts());
      else if (k === '+') run(() => (this.edit?.grow(), this.refresh(false)));
      return;
    }
    const grab = (kind: Kind) => () => this.transformer.begin(kind, this.pointer);
    const actions: Record<string, () => void> = {
      g: grab('move'),
      r: grab('rotate'),
      s: grab('scale'),
      q: () => this.setTool('select'),
      b: () => this.setTool('box'),
      a: () => this.selectAll(),
      h: () => this.hide(),
      x: () => this.remove(),
      Delete: () => this.remove(),
      Backspace: () => this.remove(),
      Home: () => this.view.look('home'),
      '5': () => this.toggleOrtho(),
      '?': () => this.shortcuts(),
      F1: () => this.shortcuts(),
    };
    if (this.edit) {
      Object.assign(actions, {
        '1': () => this.setElement('vertex'),
        '2': () => this.setElement('edge'),
        '3': () => this.setElement('face'),
        e: () => this.extrude(),
        i: () => this.inset(),
        m: () => this.change('Merge', (x) => mergeVertices(x.topology, x.vertices())),
        p: () => this.separate(),
        l: () => (this.edit!.linked(), this.refresh(false)),
        '+': () => (this.edit!.grow(), this.refresh(false)),
        Escape: () => this.leaveEdit(true),
      });
    } else actions.Escape = () => (this.tool === 'box' ? this.setTool('select') : this.selectNone());
    // Tab only where the view has the focus, so the keyboard still reaches every button.
    if (k === 'Tab' && (on === this.view.canvas || on === document.body)) return run(() => this.toggleEdit());
    if (actions[k]) run(actions[k]);
  }
}

try {
  const editor = new Editor();
  if (import.meta.env.DEV) (window as unknown as { editor: Editor }).editor = editor;
  editor.start().catch((error) => ($('.editor-status > span').textContent = friendly(error)));
} catch (error) {
  console.error(error);
  $('.editor-stage').innerHTML = '<p class="tool-status">The editor needs WebGL 2, which is switched off in this browser.</p>';
}
