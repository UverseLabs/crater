// The view compass of the Uverse engine: six balls on three lines around a
// white middle, larger while the pointer is over it. A click on a ball looks
// along that axis, a drag turns the view. Sizes and colours are the engine's.
import { Quaternion, Vector3 } from 'three';
import { endless } from '../live/endless';
import { element } from '../tools/ui';
import type { Side, Viewport } from '../tools/viewport';

/** The engine draws on 188 units and shows them at 148 pixels. */
const UNIT = 148 / 188;
const RADIUS = 52;
const BALL = 15;
const CENTER = 6.5;
const LINE = 4.5;
const ENDS: { label: string; at: [number, number, number]; side: Side; color: string; rim: string }[] = [
  { label: 'X', at: [1, 0, 0], side: 'right', color: '#ff4a4a', rim: '#4d0505' },
  { label: 'Y', at: [0, 1, 0], side: 'back', color: '#63ff63', rim: '#063d12' },
  { label: 'Z', at: [0, 0, 1], side: 'top', color: '#5fe5ff', rim: '#05334d' },
  { label: '−', at: [-1, 0, 0], side: 'left', color: '#8b1717', rim: '#330202' },
  { label: '−', at: [0, -1, 0], side: 'front', color: '#16751f', rim: '#03280a' },
  { label: '−', at: [0, 0, -1], side: 'bottom', color: '#14507d', rim: '#031f33' },
];

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};

export function compass(view: Viewport): HTMLElement {
  const box = element('div', 'compass');
  const body = element('div', 'compass-body');
  box.append(body);
  const ends = ENDS.map((end) => {
    const b = element('button', 'compass-ball', `<span>${end.label}</span>`);
    b.type = 'button';
    b.setAttribute('aria-label', `View from the ${end.side}`);
    b.dataset.tip = `View from the ${end.side}`;
    b.style.setProperty('--ball', end.color);
    b.style.setProperty('--rim', end.rim);
    b.addEventListener('click', () => view.look(end.side));
    const line = element('i', 'compass-line');
    line.style.background = end.color;
    body.append(line, b);
    return { ...end, b, line, v: new Vector3(...end.at) };
  });
  body.append(element('i', 'compass-middle'));

  const turn = new Quaternion();
  const p = new Vector3();
  view.onFrame.add(() => {
    turn.copy(view.camera.quaternion).invert();
    // Seen straight along an axis, the lines to the far ends show too.
    const straight = ends.some(({ v }) => p.copy(v).applyQuaternion(turn).z > 0.9998);
    ends.forEach(({ b, line, v }, k) => {
      p.copy(v).applyQuaternion(turn);
      const x = p.x * RADIUS;
      const y = -p.y * RADIUS;
      const far = Math.hypot(x, y);
      const seen = smooth(1.2, 11.2, far);
      const depth = view.orthographic ? 1 : 0.6 + ((p.z + 1) / 2) * 0.4;
      b.style.transform = `translate(${x * UNIT}px, ${y * UNIT}px) scale(${depth * (0.2 + 0.8 * seen)})`;
      b.style.zIndex = String(Math.round(p.z * 20) + 30);
      b.style.opacity = String(seen);
      b.style.pointerEvents = seen > 0.2 ? '' : 'none';
      b.tabIndex = seen > 0.2 ? 0 : -1;

      const from = CENTER + LINE / 2 + 3.5;
      const to = far - BALL - 1.8 - LINE / 2 - 3.5;
      const strength = 0.2 + 0.8 * smooth(0, 7, to - from);
      const width = Math.max(0.85, LINE * strength);
      const middle = (from + to) / 2;
      const length = Math.max(0.9, to - from) + width;
      line.hidden = k > 2 && !(straight && Math.abs(p.z) <= 0.04);
      line.style.opacity = String(strength);
      line.style.zIndex = String(Math.round(p.z * 10) + 30);
      line.style.width = `${length * UNIT}px`;
      line.style.height = `${width * UNIT}px`;
      line.style.transform = `translate(-50%, -50%) rotate(${Math.atan2(y, x)}rad) translate(${middle * UNIT}px)`;
    });
  });

  // A drag turns the view, wherever it starts; a ball still counts as clicked without one.
  endless(box);
  let last: { x: number; y: number; id: number; far: number } | undefined;
  box.addEventListener('pointerdown', (e) => {
    if (e.button === 0) last = { x: e.clientX, y: e.clientY, id: e.pointerId, far: 0 };
  });
  // Heard on the window: a quick drag is off the compass with its first step.
  window.addEventListener('pointermove', (e) => {
    if (!last || e.pointerId !== last.id) return;
    const dx = e.clientX - last.x;
    const dy = e.clientY - last.y;
    last.far += Math.hypot(dx, dy);
    last.x = e.clientX;
    last.y = e.clientY;
    if (last.far < 6) return;
    if (!box.classList.contains('dragged')) {
      box.classList.add('dragged');
      try {
        box.setPointerCapture(e.pointerId);
      } catch {
        // Not while the mouse is locked, and not needed then.
      }
    }
    view.turn(dx, dy);
  });
  const over = (e: PointerEvent) => {
    if (e.pointerId !== last?.id) return;
    last = undefined;
    // After the click that ends a drag.
    setTimeout(() => box.classList.remove('dragged'));
  };
  window.addEventListener('pointerup', over);
  window.addEventListener('pointercancel', over);
  box.addEventListener('click', (e) => box.classList.contains('dragged') && (e.stopPropagation(), e.preventDefault()), true);
  return box;
}
