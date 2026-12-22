// The options of a live preview: real API options of the operation, each
// shown as a control under the docs preview. By default they animate on their
// own (a range sweeps, a stepper or a choice steps through its values, a
// toggle flips on a slow cadence); under the pointer the animation eases to a
// stop and the controls are the visitor's, and it resumes from the values
// they left. Home cards run the same animation without the panel.

import { scrub } from './scrub';

interface Base {
  key: string;
  label: string;
  /** One short line: what the option does. */
  hint: string;
  /** Seconds for one full sweep (range), one step (stepper, choice) or one flip (toggle). Zero keeps it manual. */
  period?: number;
}

export interface RangeSpec extends Base {
  kind: 'range';
  min: number;
  max: number;
  value: number;
  step?: number;
  unit?: string;
  /** Digits shown (default: from `step`). */
  digits?: number;
  /** The sweep's share of the range it covers, from the low end (default 1). */
  sweep?: [number, number];
  enabled?: (values: ParamValues) => boolean;
}

export interface StepperSpec extends Base {
  kind: 'stepper';
  min: number;
  max: number;
  value: number;
  unit?: string;
}

export interface ToggleSpec extends Base {
  kind: 'toggle';
  value: boolean;
}

export interface ChoiceSpec extends Base {
  kind: 'choice';
  fullWidth?: boolean;
  options: { value: string; label: string }[];
  value: string;
}

/** Numbers to type, one or X, Y and Z. Never moves on its own. */
export interface NumbersSpec extends Base {
  kind: 'numbers';
  /** In front of each field; axis letters wear the axis colours. */
  marks: string[];
  value: number[];
  /** Cannot be zero or change its sign. */
  signed?: boolean;
  /** The option whose numbers say how fast a drag goes (default: its own). */
  like?: string;
}

export type ParamSpec = RangeSpec | StepperSpec | ToggleSpec | ChoiceSpec | NumbersSpec;
export type ParamValue = number | boolean | string | number[];
export type ParamValues = Record<string, ParamValue>;

const TAU = Math.PI * 2;

function digitsOf(spec: RangeSpec): number {
  if (spec.digits != null) return spec.digits;
  const step = spec.step ?? (spec.max - spec.min) / 100;
  if (step >= 1) return 0;
  return Math.min(4, Math.ceil(-Math.log10(step) - 1e-9));
}

export function formatValue(spec: ParamSpec, v: ParamValue): string {
  switch (spec.kind) {
    case 'range': {
      const n = (v as number).toFixed(digitsOf(spec));
      return spec.unit ? (spec.unit === '°' || spec.unit === '×' || spec.unit === '%' ? `${n}${spec.unit}` : `${n} ${spec.unit}`) : n;
    }
    case 'stepper':
      return spec.unit ? `${v} ${spec.unit}` : String(v);
    case 'toggle':
      return v ? 'on' : 'off';
    case 'choice':
      return spec.options.find((o) => o.value === v)?.label ?? String(v);
    case 'numbers':
      return '';
  }
}

/** The values and their animation clocks, independent of any DOM. */
export class ParamModel {
  readonly values: ParamValues = {};
  /** Each option's phase, in cycles (range: one sweep; discrete: one step per unit). */
  private phase: Record<string, number> = {};
  /** Bumped on every change, so a still preview knows to recompute. */
  version = 0;

  constructor(readonly specs: ParamSpec[]) {
    specs.forEach((s, i) => {
      this.values[s.key] = s.value;
      this.adopt(s, s.value, i * 0.17);
    });
  }

  private period(s: ParamSpec): number {
    return s.period ?? (s.kind === 'range' ? 9 : s.kind === 'toggle' ? 5 : 3.2);
  }

  /** Sets the phase so the animation continues from `v`, keeping the sweep's direction. */
  private adopt(s: ParamSpec, v: ParamValue, offset = 0) {
    const old = this.phase[s.key] ?? offset;
    if (s.kind === 'range') {
      const [lo, hi] = this.bounds(s);
      const u = Math.min(1, Math.max(0, ((v as number) - lo) / (hi - lo || 1)));
      const rising = Math.acos(1 - 2 * u) / TAU; // 0..0.5
      const falling = ((old % 1) + 1) % 1 >= 0.5;
      this.phase[s.key] = Math.floor(old) + (falling ? 1 - rising : rising);
    } else if (s.kind === 'stepper') {
      this.phase[s.key] = this.stepIndex(s, (v as number) - s.min) + 0.5;
    } else if (s.kind === 'choice') {
      const i = Math.max(0, s.options.findIndex((o) => o.value === v));
      this.phase[s.key] = Math.floor(old / s.options.length) * s.options.length + i + 0.5;
    } else {
      this.phase[s.key] = Math.floor(old / 2) * 2 + (v ? 1 : 0) + 0.5;
    }
  }

  /** The stepper walks up and back down: phase index of `k` on the way up. */
  private stepIndex(s: StepperSpec, k: number): number {
    return Math.max(0, Math.min(s.max - s.min, Math.round(k)));
  }

  private bounds(s: RangeSpec): [number, number] {
    const [a, b] = s.sweep ?? [0, 1];
    return [s.min + (s.max - s.min) * a, s.min + (s.max - s.min) * b];
  }

  /** Advances every clock by `dt` seconds of animation (0 holds). */
  advance(dt: number) {
    if (dt <= 0) return;
    let changed = false;
    for (const s of this.specs) {
      if (s.period === 0 || s.kind === 'numbers') continue;
      const p = (this.phase[s.key] += dt / this.period(s));
      let v: ParamValue;
      if (s.kind === 'range') {
        const [lo, hi] = this.bounds(s);
        v = lo + (hi - lo) * (0.5 - 0.5 * Math.cos(TAU * p));
        if (s.step) v = Math.round((v - s.min) / s.step) * s.step + s.min;
      } else if (s.kind === 'stepper') {
        const n = s.max - s.min;
        const k = Math.floor(p) % (2 * n || 1);
        v = s.min + (n ? (k <= n ? k : 2 * n - k) : 0);
      } else if (s.kind === 'choice') {
        v = s.options[Math.floor(p) % s.options.length].value;
      } else {
        v = Math.floor(p) % 2 === 1;
      }
      if (v !== this.values[s.key]) {
        this.values[s.key] = v;
        changed = true;
      }
    }
    if (changed) this.version++;
  }

  /** A value set by hand; the animation later resumes from it. */
  set(key: string, v: ParamValue) {
    const s = this.specs.find((x) => x.key === key);
    if (!s) return;
    if (s.kind === 'range') v = Math.min(s.max, Math.max(s.min, v as number));
    if (s.kind === 'stepper') v = Math.min(s.max, Math.max(s.min, Math.round(v as number)));
    this.values[key] = v;
    this.adopt(s, v);
    this.version++;
  }
}

/** The controls under the docs preview: one row per option. */
export class ParamPanel {
  readonly el: HTMLElement;
  private rows = new Map<string, { value: HTMLElement; sync: () => void }>();
  private shownVersion = -1;

  constructor(
    private model: ParamModel,
    private onInput: (key: string) => void,
    /** Shown above the option rows (the model picker); moved, not copied. */
    header?: HTMLElement,
  ) {
    this.el = document.createElement('div');
    this.el.className = 'live-controls';
    this.el.setAttribute('role', 'group');
    this.el.setAttribute('aria-label', 'Options');
    if (header) this.el.appendChild(header);
    const rows = document.createElement('div');
    rows.className = 'controls-rows';
    for (const s of model.specs) rows.appendChild(this.row(s));
    this.el.appendChild(rows);
    this.sync();
  }

  private row(s: ParamSpec): HTMLElement {
    const row = document.createElement('div');
    row.className = `control control--${s.kind}`;
    if (s.kind === 'choice' && (s.fullWidth || s.options.length > 3 ||
        s.options.some((o) => (o.label.length + 2) * s.options.length > 22))) {
      row.classList.add('control--wide');
    }
    const id = `opt-${s.key}-${Math.random().toString(36).slice(2, 7)}`;
    row.innerHTML = `<div class="control-head"><label class="control-label" for="${id}">${s.label}</label><output class="control-value" for="${id}"></output></div>
      <div class="control-input"></div>
      <p class="control-hint">${s.hint}</p>`;
    const value = row.querySelector<HTMLElement>('.control-value')!;
    const slot = row.querySelector<HTMLElement>('.control-input')!;
    const commit = (v: ParamValue) => {
      this.model.set(s.key, v);
      this.onInput(s.key);
      this.sync();
    };
    let sync: () => void;
    if (s.kind === 'range') {
      slot.innerHTML = `<div class="range"><div class="range-track"><div class="range-fill"></div></div><div class="range-thumb"></div>
        <input id="${id}" type="range" min="${s.min}" max="${s.max}" step="${s.step ?? (s.max - s.min) / 1000}"></div>`;
      const input = slot.querySelector<HTMLInputElement>('input')!;
      const range = slot.querySelector<HTMLElement>('.range')!;
      input.addEventListener('input', () => commit(Number(input.value)));
      sync = () => {
        const v = this.model.values[s.key] as number;
        if (s.enabled) input.disabled = !s.enabled(this.model.values);
        input.value = String(v);
        range.style.setProperty('--u', String((v - s.min) / (s.max - s.min || 1)));
        input.setAttribute('aria-valuetext', formatValue(s, v));
      };
    } else if (s.kind === 'stepper') {
      slot.innerHTML = `<div class="stepper"><button type="button" class="stepper-btn" data-d="-1" aria-label="Fewer">−</button>
        <div class="stepper-pips" id="${id}" role="slider" aria-valuemin="${s.min}" aria-valuemax="${s.max}" tabindex="0">${Array.from(
          { length: s.max - s.min + 1 },
          (_, i) => `<span class="pip" data-v="${s.min + i}"></span>`,
        ).join('')}</div><button type="button" class="stepper-btn" data-d="1" aria-label="More">+</button></div>`;
      for (const b of slot.querySelectorAll<HTMLButtonElement>('.stepper-btn')) {
        b.addEventListener('click', () => commit((this.model.values[s.key] as number) + Number(b.dataset.d)));
      }
      for (const p of slot.querySelectorAll<HTMLElement>('.pip')) p.addEventListener('click', () => commit(Number(p.dataset.v)));
      const pips = slot.querySelector<HTMLElement>('.stepper-pips')!;
      pips.addEventListener('keydown', (e) => {
        const d = e.key === 'ArrowRight' || e.key === 'ArrowUp' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? -1 : 0;
        if (!d) return;
        e.preventDefault();
        commit((this.model.values[s.key] as number) + d);
      });
      sync = () => {
        const v = this.model.values[s.key] as number;
        pips.setAttribute('aria-valuenow', String(v));
        for (const p of slot.querySelectorAll<HTMLElement>('.pip')) p.classList.toggle('is-on', Number(p.dataset.v) <= v);
      };
    } else if (s.kind === 'toggle') {
      slot.innerHTML = `<button type="button" class="toggle" id="${id}" role="switch"><span class="toggle-knob"></span></button>`;
      const b = slot.querySelector<HTMLButtonElement>('button')!;
      b.addEventListener('click', () => commit(!this.model.values[s.key]));
      sync = () => b.setAttribute('aria-checked', String(!!this.model.values[s.key]));
    } else if (s.kind === 'numbers') {
      slot.innerHTML = `<div class="fields">${s.marks.map((m, k) => `<label><span${/^[XYZ]$/.test(m) ? ` class="axis-${m.toLowerCase()}"` : ''}>${m}</span><input${k ? '' : ` id="${id}"`} type="text" inputmode="decimal" autocomplete="off" aria-label="${s.marks.length > 1 ? `${s.label} ${m}` : s.label}"></label>`).join('')}</div>`;
      const inputs = [...slot.querySelectorAll('input')];
      const shown = (k: number) => String(Number(Number((this.model.values[s.key] as number[])[k].toPrecision(6)).toFixed(6)) + 0);
      const put = (k: number, v: number) => commit((this.model.values[s.key] as number[]).map((old, i) => (i === k ? v : old)));
      const write = (all = false) => inputs.forEach((input, k) => (all || input !== document.activeElement) && (input.value = shown(k)));
      inputs.forEach((input, k) => {
        input.addEventListener('focus', () => input.select());
        input.addEventListener('blur', () => write(true));
        input.addEventListener('change', () => {
          const v = Number(input.value.replace(',', '.'));
          if (input.value.trim() && Number.isFinite(v) && input.value !== shown(k)) put(k, v);
          write(true);
        });
        scrub(input, {
          value: () => (this.model.values[s.key] as number[])[k],
          // As far as the largest number in 200 pixels.
          speed: () => (Math.max(...(this.model.values[s.like ?? s.key] as number[]).map(Math.abs)) || 1) / 200,
          signed: s.signed,
          put: (v) => put(k, v),
          done: (keep, start) => keep || put(k, start),
        });
        input.addEventListener('keydown', (e) => {
          e.stopPropagation();
          if (e.key === 'Enter') input.blur();
          else if (e.key === 'Escape') (input.value = shown(k)), input.blur();
          else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
            e.preventDefault();
            const all = this.model.values[s.key] as number[];
            const step = 10 ** Math.floor(Math.log10(Math.max(...all.map(Math.abs)) || 1) - 1) * (e.shiftKey ? 10 : 1);
            put(k, Number((all[k] + (e.key === 'ArrowUp' ? step : -step)).toPrecision(9)));
            write(true);
          }
        });
      });
      sync = () => write();
    } else {
      // More than five options wrap onto two rows, so their labels stay whole.
      const rows = s.options.length > 5 ? ` segmented--rows" style="--per-row: ${Math.ceil(s.options.length / 2)}` : '';
      slot.innerHTML = `<div class="segmented${rows}" id="${id}" role="radiogroup">${s.options
        .map((o) => `<button type="button" role="radio" data-v="${o.value}">${o.label}</button>`)
        .join('')}</div>`;
      for (const b of slot.querySelectorAll<HTMLButtonElement>('button')) b.addEventListener('click', () => commit(b.dataset.v!));
      sync = () => {
        for (const b of slot.querySelectorAll<HTMLButtonElement>('button')) b.setAttribute('aria-checked', String(b.dataset.v === this.model.values[s.key]));
      };
    }
    this.rows.set(s.key, { value, sync });
    return row;
  }

  /** Shows the model's values (cheap when nothing changed). */
  sync() {
    if (this.shownVersion === this.model.version) return;
    this.shownVersion = this.model.version;
    for (const s of this.model.specs) {
      const r = this.rows.get(s.key)!;
      r.value.textContent = formatValue(s, this.model.values[s.key]);
      r.sync();
    }
  }

  dispose() {
    this.el.remove();
  }
}
