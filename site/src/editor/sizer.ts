// The edge between the view and the panel beside it: drag it, move it with the
// arrow keys, double-click for the usual width. The width is kept in this browser.
import { element } from '../tools/ui';

const KEY = 'crater-side';
const USUAL = 300;
const MIN = 280;
/** Room for three tools in a row. */
const WIDE = 440;

export function sizer(root: HTMLElement, side: HTMLElement) {
  const edge = element('div', 'editor-sizer');
  edge.tabIndex = 0;
  side.id ||= 'editor-side';
  for (const [k, v] of Object.entries({ role: 'separator', 'aria-orientation': 'vertical', 'aria-label': 'Width of the panel', 'aria-controls': side.id })) edge.setAttribute(k, v);

  let wanted = Number(localStorage.getItem(KEY)) || USUAL;
  // The view keeps at least half of the window.
  const max = () => Math.max(MIN, Math.min(640, Math.floor(innerWidth / 2)));
  const fit = (v: number) => Math.round(Math.min(max(), Math.max(MIN, v)));
  const show = () => {
    const width = fit(wanted);
    root.style.setProperty('--side', `${width}px`);
    root.classList.toggle('has-wide-side', width >= WIDE);
    for (const [k, v] of Object.entries({ now: width, min: MIN, max: max() })) edge.setAttribute(`aria-value${k}`, String(v));
  };
  const set = (v: number) => ((wanted = fit(v)), show());
  const keep = () => localStorage.setItem(KEY, String(wanted));

  let grip: { id: number; from: number; width: number } | undefined;
  edge.addEventListener('pointerdown', (e) => {
    if (e.button) return;
    grip = { id: e.pointerId, from: e.clientX, width: fit(wanted) };
    edge.setPointerCapture(e.pointerId);
    edge.classList.add('is-dragged');
  });
  edge.addEventListener('pointermove', (e) => {
    if (e.pointerId === grip?.id) set(grip.width + grip.from - e.clientX);
  });
  const over = (e: PointerEvent) => {
    if (e.pointerId !== grip?.id) return;
    // A click alone changes nothing, also not the width a larger window had.
    if (e.clientX !== grip.from) keep();
    grip = undefined;
    edge.classList.remove('is-dragged');
  };
  edge.addEventListener('pointerup', over);
  edge.addEventListener('lostpointercapture', over);
  edge.addEventListener('dblclick', () => (set(USUAL), keep()));
  edge.addEventListener('keydown', (e) => {
    const to = { ArrowLeft: fit(wanted) + 20, ArrowRight: fit(wanted) - 20, Home: MIN, End: max(), Enter: USUAL }[e.key];
    if (to === undefined || e.metaKey || e.ctrlKey || e.altKey) return;
    // The same keys move objects elsewhere in the editor.
    e.preventDefault();
    e.stopPropagation();
    set(to);
    keep();
  });
  window.addEventListener('resize', show);
  show();
  side.after(edge);
}
