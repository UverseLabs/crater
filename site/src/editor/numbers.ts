// Position, rotation, scale and size of the active object as fields. They
// stay the same elements while the object changes, so Tab walks through them.
import { Matrix4, Quaternion, Vector3 } from 'three';
import type { Box } from '../tools/mesh';
import { $, element, folding, iconButton, showMenu, type MenuEntry } from '../tools/ui';

type Row = 'Position' | 'Rotation' | 'Scale' | 'Size';
const ROWS: [Row, string][] = [
  ['Position', 'Where the object’s origin sits, in the units of the file'],
  ['Rotation', 'In degrees, around X, then Y, then Z'],
  ['Scale', '1 is the size in the file'],
  ['Size', 'Width, depth and height, in the units of the file'],
];
const LABELS: Record<Row, string> = { Position: 'Move', Rotation: 'Rotate', Scale: 'Scale', Size: 'Scale' };

const text = (v: number) => String(Number(Number(v.toPrecision(6)).toFixed(4)) + 0);

export class Numbers {
  readonly el = element('div', 'numbers');
  private inputs = {} as Record<Row, HTMLInputElement[]>;
  private values: Record<Row, number[]> = { Position: [0, 0, 0], Rotation: [0, 0, 0], Scale: [1, 1, 1], Size: [0, 0, 0] };
  /** Scale and size keep the proportions. */
  private linked = localStorage.getItem('crater-linked') !== 'no';

  constructor(
    private change: (label: string, matrix: number[], merge?: string) => void,
    menu: () => (MenuEntry | 'line')[],
  ) {
    const head = element('header', 'numbers-head', '<h2></h2>');
    const rows = element('div', 'numbers-rows');
    $('h2', head).append(folding('Transform', 'transform', (open) => (rows.hidden = !open)));
    const link = iconButton('link', 'Keep the proportions', { tip: 'One number of scale or size changes all three.' });
    const mark = () => link.setAttribute('aria-pressed', String(this.linked));
    link.addEventListener('click', () => {
      this.linked = !this.linked;
      localStorage.setItem('crater-linked', this.linked ? 'yes' : 'no');
      mark();
    });
    mark();
    const more = iconButton('dots', 'Origin and reset');
    more.addEventListener('click', () => showMenu(more, menu()));
    head.append(link, more);
    this.el.append(head, rows);
    for (const [row, tip] of ROWS) {
      const line = element('div', 'numbers-row', `<span>${row}</span>`);
      $('span', line).dataset.tip = tip;
      this.inputs[row] = [0, 1, 2].map((k) => {
        const field = element('label', '', `<span class="axis-${'xyz'[k]}">${'XYZ'[k]}</span>`);
        const input = element('input');
        input.inputMode = 'decimal';
        input.autocomplete = 'off';
        input.setAttribute('aria-label', `${row} ${'XYZ'[k]}`);
        input.addEventListener('focus', () => input.select());
        input.addEventListener('blur', () => this.write());
        input.addEventListener('keydown', (e) => {
          e.stopPropagation();
          if (e.key === 'Enter') input.blur();
          else if (e.key === 'Escape') (input.value = text(this.values[row][k])), input.blur();
          else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
            e.preventDefault();
            const step = { Position: this.step(), Rotation: 1, Scale: 0.1, Size: this.step() }[row] * (e.shiftKey ? 10 : 1);
            this.set(row, k, Number((this.values[row][k] + (e.key === 'ArrowUp' ? step : -step)).toPrecision(9)), `${row}${k}`);
            input.value = text(this.values[row][k]);
          }
        });
        input.addEventListener('change', () => {
          const next = Number(input.value.replace(',', '.'));
          if (Number.isFinite(next) && input.value.trim()) this.set(row, k, next);
          else this.write();
        });
        field.append(input);
        line.append(field);
        return input;
      });
      rows.append(line);
    }
  }

  /** A tenth or so of the object, as a round number. */
  private step() {
    return 10 ** Math.floor(Math.log10(Math.max(...this.values.Size) || 1) - 0.7);
  }

  private set(row: Row, k: number, v: number, merge?: string) {
    const { Position, Rotation, Scale, Size } = this.values;
    if (row === 'Position') Position[k] = v;
    else if (row === 'Rotation') Rotation[k] = v;
    else {
      const old = (row === 'Scale' ? Scale : Size)[k];
      // A size has no sign, a scale of zero no way back, and a flat side no size to change.
      if (!v || (row === 'Size' && (v < 0 || !old))) return this.write();
      const factor = v / old;
      if (this.linked && factor > 0) for (let i = 0; i < 3; i++) Scale[i] *= factor;
      else Scale[k] *= factor;
    }
    this.change(LABELS[row], new Matrix4().compose(new Vector3(...Position), turnOf(Rotation), new Vector3(...Scale)).toArray(), merge);
  }

  /** The object's numbers; also during a drag, with the matrix of the moment. */
  show(matrix: number[], box: Box) {
    const [position, turn, scale] = [new Vector3(), new Quaternion(), new Vector3()];
    new Matrix4().fromArray(matrix).decompose(position, turn, scale);
    this.values = {
      Position: position.toArray(),
      Rotation: eulerOf(turn),
      Scale: scale.toArray(),
      Size: [0, 1, 2].map((k) => (box.max[k] - box.min[k]) * Math.abs(scale.getComponent(k))),
    };
    this.write();
  }

  private write() {
    for (const [row] of ROWS) this.inputs[row].forEach((input, k) => input !== document.activeElement && (input.value = text(this.values[row][k])));
  }
}

/** Degrees around X, then Y, then Z. */
function eulerOf(q: Quaternion): number[] {
  const m = new Matrix4().makeRotationFromQuaternion(q).elements;
  const y = Math.asin(Math.max(-1, Math.min(1, -m[2])));
  const flat = Math.abs(m[2]) > 0.99999;
  const x = flat ? Math.atan2(-m[9], m[5]) : Math.atan2(m[6], m[10]);
  const z = flat ? 0 : Math.atan2(m[1], m[0]);
  return [x, y, z].map((a) => Number(((a * 180) / Math.PI).toFixed(4)) + 0);
}
function turnOf([x, y, z]: number[]): Quaternion {
  const about = (axis: Vector3, degrees: number) => new Quaternion().setFromAxisAngle(axis, (degrees * Math.PI) / 180);
  return about(new Vector3(0, 0, 1), z).multiply(about(new Vector3(0, 1, 0), y)).multiply(about(new Vector3(1, 0, 0), x));
}
