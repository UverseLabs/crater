// Move, rotate and scale, by the gizmo or by keyboard and mouse: G, R or S,
// then X, Y or Z for one axis, digits for an exact amount, Enter or a click
// to keep it, Escape to leave everything as it was.
import { Color, Matrix4, Object3D, Quaternion, Vector3 } from 'three';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { styleGizmo } from '../tools/gizmo';
import { InkLines } from '../lib/render/ink';
import { axisColor, type Viewport } from '../tools/viewport';

export type Kind = 'move' | 'rotate' | 'scale';
export interface Target {
  /** The point everything turns and grows around. */
  pivot: Vector3;
  /** The object's own turn: one object scales along its own sides, so it never skews. */
  turn: Quaternion;
  preview: (delta: Matrix4) => void;
  /** Keeps the last preview; false puts everything back. */
  finish: (kind: Kind, keep: boolean) => void;
}

const MODES = { move: 'translate', rotate: 'rotate', scale: 'scale' } as const;
const AXES = [new Vector3(1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, 0, 1)];
export const NAMES = { move: 'Move', rotate: 'Rotate', scale: 'Scale' };

export class Transformer {
  readonly gizmo: TransformControls;
  private handle = new Object3D();
  private start = new Matrix4();
  private live?: Target;
  private kind?: Kind;
  private modal?: { kind: Kind; from: { x: number; y: number }; at: { x: number; y: number }; axis: number; plane: boolean; typed: string; snap: boolean; label?: string; along?: Vector3 };
  dragging = false;
  private away = false;
  /** The axes a transform runs along, right through the view. */
  private guides: InkLines[];

  constructor(
    private view: Viewport,
    /** What would move now, or nothing. */
    private target: () => Target | undefined,
    /** A line about what is going on, for the status bar. */
    private say: (text?: string) => void,
  ) {
    this.guides = [0, 1, 2].map(() => view.lines('helper', true));
    const gizmo = (this.gizmo = new TransformControls(view.camera, view.canvas));
    styleGizmo(gizmo, view);
    view.scene.add(this.handle, gizmo.getHelper());
    gizmo.addEventListener('dragging-changed', (e) => {
      this.dragging = !!e.value;
      view.controls.enabled = !e.value;
      if (e.value) {
        this.live = this.target();
        this.handle.updateMatrix();
        this.start.copy(this.handle.matrix).invert();
      } else {
        this.live?.finish(this.kind!, true);
        this.live = undefined;
        this.say();
        this.refresh();
      }
    });
    gizmo.addEventListener('objectChange', () => {
      this.handle.updateMatrix();
      this.live?.preview(this.handle.matrix.clone().multiply(this.start));
    });
  }

  /** The gizmo of the chosen tool, at the selection. */
  set tool(kind: Kind | undefined) {
    this.kind = kind;
    if (kind) this.gizmo.setMode(MODES[kind]);
    this.refresh();
  }

  /** Out of the way while something else moves the selection. */
  set hidden(on: boolean) {
    if (this.away === on) return;
    this.away = on;
    this.refresh();
  }

  refresh() {
    if (this.dragging) return;
    const target = this.kind && !this.modal && !this.away ? this.target() : undefined;
    if (!target) {
      this.gizmo.detach();
      this.view.invalidate();
      return;
    }
    this.handle.position.copy(target.pivot);
    this.handle.quaternion.copy(this.kind === 'scale' ? target.turn : new Quaternion());
    this.handle.scale.set(1, 1, 1);
    this.handle.updateMatrixWorld(true);
    this.gizmo.attach(this.handle);
    this.view.invalidate();
  }

  /** Whole grid steps, 15° and tenths while Ctrl is down. */
  set snap(on: boolean) {
    this.gizmo.setTranslationSnap(on ? this.view.gridSize : null);
    this.gizmo.setRotationSnap(on ? Math.PI / 12 : null);
    this.gizmo.setScaleSnap(on ? 0.1 : null);
    if (this.modal && this.modal.snap !== on) {
      this.modal.snap = on;
      this.update();
    }
  }

  // ------------------------------------------------ by keyboard and mouse

  get active() {
    return !!this.modal;
  }

  begin(kind: Kind, at: { x: number; y: number }, label?: string) {
    if (this.modal) this.end(false);
    const target = this.target();
    if (!target) return;
    this.live = target;
    this.modal = { kind, from: at, at, axis: -1, plane: false, typed: '', snap: false, label };
    this.gizmo.detach();
    this.view.controls.enabled = false;
    this.update();
  }

  /** Moves along a free direction (the normal of what is being extruded) until an axis is chosen. */
  along(direction: Vector3) {
    if (!this.modal) return;
    this.modal.along = direction;
    this.update();
  }

  pointer(at: { x: number; y: number }) {
    if (!this.modal) return;
    this.modal.at = at;
    this.update();
  }

  /** True when the key belonged to the running transform. */
  key(e: KeyboardEvent): boolean {
    const m = this.modal;
    if (!m) return false;
    const axis = 'xyz'.indexOf(e.key.toLowerCase());
    if (e.key === 'Escape') this.end(false);
    else if (e.key === 'Enter' || e.key === ' ') this.end(true);
    else if (axis >= 0 && !e.metaKey && !e.ctrlKey) {
      const plane = e.shiftKey && m.kind !== 'rotate';
      [m.axis, m.plane] = m.axis === axis && m.plane === plane ? [-1, false] : [axis, plane];
      this.update();
    } else if (/^[\d.]$/.test(e.key)) (m.typed += e.key), this.update();
    else if (e.key === '-') (m.typed = m.typed.startsWith('-') ? m.typed.slice(1) : `-${m.typed}`), this.update();
    else if (e.key === 'Backspace') (m.typed = m.typed.slice(0, -1)), this.update();
    else if ({ g: 1, r: 1, s: 1 }[e.key.toLowerCase()] && !e.metaKey && !e.ctrlKey) {
      const kind = ({ g: 'move', r: 'rotate', s: 'scale' } as const)[e.key.toLowerCase() as 'g'];
      Object.assign(m, { kind, from: m.at, axis: -1, plane: false, typed: '' });
      this.update();
    }
    return true;
  }

  end(keep: boolean) {
    if (!this.modal) return;
    const { kind } = this.modal;
    this.modal = undefined;
    this.view.controls.enabled = true;
    for (const guide of this.guides) guide.setSegments(new Float32Array());
    this.live?.finish(kind, keep);
    this.live = undefined;
    this.say();
    this.refresh();
  }

  private update() {
    const { view } = this;
    const m = this.modal!;
    const { pivot, turn, preview } = this.live!;
    const typed = m.typed && m.typed !== '-' ? Number(m.typed) : undefined;
    const axis = m.axis < 0 ? m.along : m.kind === 'scale' ? AXES[m.axis].clone().applyQuaternion(turn) : AXES[m.axis];
    const middle = view.project(pivot);
    const delta = new Matrix4();
    const only = m.axis < 0 ? (m.along ? ' outward' : '') : m.plane ? ` in ${'XYZ'.replace('XYZ'[m.axis], '').split('').join(' and ')}` : ` along ${'XYZ'[m.axis]}`;
    let amount = '';

    if (m.kind === 'move') {
      const shift = view.onScreenPlane(m.at.x, m.at.y, pivot).sub(view.onScreenPlane(m.from.x, m.from.y, pivot));
      if (axis && m.plane) shift.setComponent(m.axis, 0);
      else if (axis) {
        // How far the pointer went along the axis as it looks on the screen.
        const unit = view.unitsPerPixel(pivot) * 50;
        const tip = view.project(pivot.clone().addScaledVector(axis, unit));
        const [dx, dy] = [tip.x - middle.x, tip.y - middle.y];
        const length = Math.max(dx * dx + dy * dy, 100);
        shift.copy(axis).multiplyScalar((((m.at.x - m.from.x) * dx + (m.at.y - m.from.y) * dy) / length) * unit);
      }
      if (typed !== undefined) shift.copy(axis && !m.plane ? axis : new Vector3(1, 0, 0)).multiplyScalar(typed);
      else if (m.snap) shift.divideScalar(view.gridSize).round().multiplyScalar(view.gridSize);
      delta.makeTranslation(shift);
      const digits = Math.max(0, 2 - Math.floor(Math.log10(view.gridSize || 1)));
      amount = axis && !m.plane ? shift.dot(axis).toFixed(digits) : shift.toArray().map((v) => v.toFixed(digits)).join('  ');
    } else if (m.kind === 'rotate') {
      const angle = (p: { x: number; y: number }) => Math.atan2(middle.y - p.y, p.x - middle.x);
      const toEye = view.camera.getWorldDirection(new Vector3()).negate();
      const about = axis ?? toEye;
      let turned = (angle(m.at) - angle(m.from)) * (about.dot(toEye) < 0 ? -1 : 1);
      turned = Math.atan2(Math.sin(turned), Math.cos(turned));
      if (typed !== undefined) turned = (typed * Math.PI) / 180;
      else if (m.snap) turned = Math.round(turned / (Math.PI / 12)) * (Math.PI / 12);
      delta.makeRotationAxis(about, turned);
      amount = `${((turned * 180) / Math.PI).toFixed(1)}°`;
    } else {
      const reach = (p: { x: number; y: number }) => Math.max(8, Math.hypot(p.x - middle.x, p.y - middle.y));
      let factor = reach(m.at) / reach(m.from);
      if (typed !== undefined) factor = typed;
      else if (m.snap) factor = Math.round(factor * 10) / 10;
      const s = m.axis < 0 ? [factor, factor, factor] : [0, 1, 2].map((k) => ((k === m.axis) !== m.plane ? factor : 1));
      const basis = new Matrix4().makeRotationFromQuaternion(turn);
      delta.copy(basis).multiply(new Matrix4().makeScale(s[0], s[1], s[2])).multiply(basis.clone().invert());
      amount = `× ${factor.toFixed(3)}`;
    }
    if (m.kind !== 'move') delta.premultiply(new Matrix4().makeTranslation(pivot)).multiply(new Matrix4().makeTranslation(pivot.clone().negate()));
    // The chosen axis as a line through the view.
    const far = view.unitsPerPixel(pivot) * 4000;
    this.guides.forEach((guide, k) => {
      const on = m.axis >= 0 && (k === m.axis) !== m.plane;
      const d = m.kind === 'scale' ? AXES[k].clone().applyQuaternion(turn) : AXES[k];
      const { r, g, b } = new Color(axisColor(k));
      guide.tint = [r, g, b];
      guide.setSegments(new Float32Array(on ? [...pivot.clone().addScaledVector(d, -far).toArray(), ...pivot.clone().addScaledVector(d, far).toArray()] : []));
    });
    preview(delta);
    this.say(`${m.label ?? NAMES[m.kind]} ${amount}${only}`);
  }
}
