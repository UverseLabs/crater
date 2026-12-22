// The sharing card's composition page (scripts/cover/index.html), rendered
// by scripts/make-cover.mjs into public/og.jpg. It reuses the home page's
// fonts, logo and hero scene; it is not a build input.
import './styles/tokens.css';
import './styles/base.css';
import { mountLogos } from './lib/common';
import { HeroScene } from './hero/scene';

mountLogos();

const cover = document.querySelector<HTMLElement>('[data-cover]')!;
const hero = new HeroScene({
  hero: cover,
  canvas: cover.querySelector<HTMLCanvasElement>('[data-cover-canvas]')!,
  readout: cover.querySelector<HTMLElement>('[data-cover-readout]')!,
});
// The body sits right of the copy, as in the home hero.
hero.setViewShift(0.26);
