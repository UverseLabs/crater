import './styles/tokens.css';
import './styles/base.css';
import './styles/home.css';
import './styles/live.css';
import { mountCopyButtons, mountLogos } from './lib/common';
import { mountTheme } from './lib/theme';
import './lib/visits';
import { renderCompare, renderSmall } from './lib/tables';
import { Plate, type PlateKind } from './lib/plate';
import { LivePlate } from './live/controller';
import { liveOps, makeDriver } from './live/registry';
import { HeroScene } from './hero/scene';

mountTheme();
mountLogos();
mountCopyButtons();

const compare = document.querySelector<HTMLElement>('[data-compare]');
const notes = document.querySelector<HTMLElement>('[data-compare-notes]');
if (compare && notes) renderCompare(compare, notes);
const small = document.querySelector<HTMLElement>('[data-small]');
if (small) renderSmall(small);

// Hero: the live body sits right of the copy on wide screens, below it on
// phones; Crater carves it in a worker while it is on screen.
const heroCanvas = document.querySelector<HTMLCanvasElement>('#hero-canvas');
const heroReadout = document.querySelector<HTMLElement>('[data-hero-readout]');
if (heroCanvas && heroReadout) {
  const hero = new HeroScene({ hero: heroCanvas.closest<HTMLElement>('.hero')!, canvas: heroCanvas, readout: heroReadout });
  const wide = matchMedia('(min-width: 900px)');
  const frame = () => hero.setViewShift(wide.matches ? 0.27 : 0);
  wide.addEventListener('change', frame);
  frame();
}

// Plates: one shared renderer for the mosaic. Tiles with `data-live` run
// their operation live (Crater recomputes it every frame) once in view.
const meshBase = new URL('meshes/', document.baseURI).href;
for (const canvas of document.querySelectorAll<HTMLCanvasElement>('canvas[data-plate]')) {
  const kind = canvas.dataset.plate as PlateKind;
  const plate = new Plate(canvas, { kind, shared: true });
  const op = canvas.closest<HTMLElement>('[data-live]')?.dataset.live;
  const entry = op ? liveOps[op] : undefined;
  if (entry) new LivePlate(canvas.parentElement!, plate, makeDriver(entry), { meshBase, dragRotates: true, hoverToPlay: true });
}
