// Number fields that change while the mouse drags them sideways. The browser
// locks the mouse meanwhile: it is hidden, never reaches the edge of the
// screen, and is back where it was afterwards. A click without a drag still
// types. Shift is ten times faster, Alt ten times finer, Escape takes it back.
// Only for the mouse: a finger scrolls.

export interface Scrub {
  value: () => number;
  /** The change for one pixel. */
  speed: () => number;
  /** Whole steps to stop at; by default a round number close to two pixels. */
  step?: number;
  /** Never reaches or crosses zero (a scale, a size). */
  signed?: boolean;
  /** At most once a frame. */
  put: (v: number) => void;
  /** The mouse is up; `keep` is false after Escape. */
  done: (keep: boolean, start: number) => void;
}

/** No hand moves this far between two events: some browsers report such a jump around the lock. */
const JUMP = 150;
/** Pixels before a press counts as a drag. */
const SLACK = 3;

export function scrub(input: HTMLInputElement, o: Scrub) {
  const field: HTMLElement = input.closest('label') ?? input;
  const root = document.documentElement;
  let grip: { id: number; last: number; way: number; start: number; off: number; speed: number; value: number; moved: boolean; locked: boolean; over: boolean; frame: number } | undefined;
  let dragged = false;

  const flush = () => {
    if (!grip?.frame) return;
    cancelAnimationFrame(grip.frame);
    grip.frame = 0;
    o.put(grip.value);
  };
  /** The drag is decided; the button may still be down. */
  const finish = (keep: boolean) => {
    if (!grip || grip.over) return;
    grip.over = true;
    if (!grip.moved) return;
    if (keep) flush();
    else cancelAnimationFrame(grip.frame);
    root.classList.remove('is-scrubbing');
    field.classList.remove('is-scrubbed');
    if (document.pointerLockElement === field) document.exitPointerLock();
    o.done(keep, grip.start);
  };
  const release = () => {
    finish(true);
    // A lock may still be granted after a quick drag; then `lock` gives it back.
    const waiting = grip?.moved && !grip.locked;
    grip = undefined;
    for (const [type, listener] of listeners) window.removeEventListener(type, listener as EventListener, true);
    if (!waiting) document.removeEventListener('pointerlockchange', lock);
  };
  const move = (e: PointerEvent) => {
    if (!grip || e.pointerId !== grip.id) return;
    const locked = document.pointerLockElement === field;
    // The button went up where nobody could tell.
    if (!locked && !(e.buttons & 1)) return release();
    const dx = locked ? e.movementX : e.clientX - grip.last;
    grip.last = e.clientX;
    if (grip.over || !dx || (locked && Math.abs(dx) > JUMP)) return;
    if (!field.isConnected) return finish(true);
    if (!grip.moved) {
      grip.way += dx;
      if (Math.abs(grip.way) < SLACK) return;
      grip.moved = dragged = true;
      root.classList.add('is-scrubbing');
      field.classList.add('is-scrubbed');
      // Without a lock (the browser may refuse) the drag goes on as far as the screen does.
      try {
        void Promise.resolve(field.requestPointerLock?.() as unknown).catch(() => {});
      } catch {
        // Nothing to do: see above.
      }
      return;
    }
    const pace = grip.speed * (e.shiftKey ? 10 : e.altKey ? 0.1 : 1);
    const step = o.step ? o.step * (e.shiftKey ? 10 : e.altKey ? 0.1 : 1) : 10 ** Math.floor(Math.log10(pace) + 0.5);
    grip.off += dx * pace;
    let next = Number((grip.start + Math.round(grip.off / step) * step).toPrecision(9));
    if (o.signed && grip.start && next * Math.sign(grip.start) < step) {
      next = Math.sign(grip.start) * Math.min(step, Math.abs(grip.start));
      grip.off = next - grip.start;
    }
    if (next === grip.value) return;
    grip.value = next;
    grip.frame ||= requestAnimationFrame(() => {
      if (!grip) return;
      grip.frame = 0;
      o.put(grip.value);
    });
  };
  const lock = () => {
    const mine = document.pointerLockElement === field;
    if (mine && (!grip || grip.over)) document.exitPointerLock();
    else if (mine) grip!.locked = true;
    // Escape belongs to the browser here: it only gives the mouse back.
    else if (grip?.locked) finish(false);
  };
  const up = (e: PointerEvent) => e.pointerId === grip?.id && release();
  const keys = (e: KeyboardEvent) => {
    if (!grip?.moved) return;
    if (e.key === 'Escape') finish(false);
    // Shortcuts wait until the mouse is up.
    if (e.key !== 'Shift') e.preventDefault();
    e.stopPropagation();
  };
  const listeners = [['pointermove', move], ['pointerup', up], ['pointercancel', up], ['keydown', keys]] as const;

  field.classList.add('can-scrub');
  field.addEventListener('pointerdown', (e) => {
    dragged = false;
    if (e.button || e.ctrlKey || e.pointerType !== 'mouse' || input.disabled || document.activeElement === input) return;
    // Another field keeps what was typed into it.
    if (document.activeElement instanceof HTMLInputElement) document.activeElement.blur();
    const start = o.value();
    grip = { id: e.pointerId, last: e.clientX, way: 0, start, off: 0, speed: o.speed(), value: start, moved: false, locked: false, over: false, frame: 0 };
    try {
      field.setPointerCapture(e.pointerId);
    } catch {
      // While the last lock is still ending.
    }
    for (const [type, listener] of listeners) window.addEventListener(type, listener as EventListener, true);
    document.addEventListener('pointerlockchange', lock);
  });
  // The field is typed into after a click, not from the press on.
  field.addEventListener('mousedown', (e) => grip && e.preventDefault());
  field.addEventListener('click', (e) => {
    if (dragged) e.preventDefault();
    else if (document.activeElement !== input) input.focus();
  });
}
