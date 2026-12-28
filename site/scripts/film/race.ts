// The words of the film: every operation races the fastest competitor measured,
// slowed down, with the site's own figures.
import data from '../../src/data/crater.json';
import { lightKm } from '../../src/lib/light';

const RACES: Record<string, { id: string; variant?: string; word: string; load: string; from: number }> = {
  lion: { id: 'boolean', word: 'Boolean.', load: 'Same cut repeated, 2.68 million triangles', from: 1.9 },
  bull: { id: 'slice', word: 'Slice.', load: 'Repeated slices, 2.65 million triangles', from: 0.5 },
  horse: { id: 'orientation', word: 'Repair.', load: 'Flipped faces, 2.65 million triangles', from: 0.5 },
  shark: { id: 'hull', word: 'Wrap.', load: '1.33 million points', from: 0.5 },
  simple: { id: 'simplify', variant: 'simplifySurface', word: 'Simplify.', load: 'Surface fitting to half of 2.65 million triangles', from: 0.5 },
  cat: { id: 'split', word: 'Cut.', load: 'One plane through 2.65 million triangles', from: 0.5 },
};
/** In the three.js version (three.html), the call that does it in the npm package. */
const CALLS: Record<string, string> = { lion: 'subtract(lion, ball)', bull: 'slice(bull, planes)', horse: 'orient(horse)', shark: 'convexHull(shark)', simple: 'simplify(horse, { ratio })', cat: 'split(cat, plane)' };
const three = document.documentElement.dataset.film === 'three';
const MORE: [string, string][] = [['cleanup', 'Clean up'], ['minkowski', 'Minkowski sum'], ['geodesic', 'Geodesic paths'], ['midpoint', 'Subdivide'], ['distance', 'Distance field'], ['measure', 'Area and volume'], ['closest', 'Closest point'], ['segmentation', 'Segment']];
const list = document.querySelector<HTMLElement>('.more')!;
const measured = (id: string, variant?: string) => {
  let feature = (data.features as any[]).find((f) => f.id === id);
  if (variant) feature = feature.variants.find((v: any) => v.id === variant);
  const rival = feature.derived.giantRival, ours = feature.rows.Giant[feature.derived.giantHost];
  if (feature.rows.Giant.competitors[rival.name] !== rival.ms || Math.abs(rival.ms / ours - rival.lead) > 1e-6 || rival.lead <= 1) throw new Error(`${id}: figures disagree`);
  return { rival, ours };
};
const times = (lead: number) => `${lead.toFixed(lead < 100 ? 1 : 0)}×`;
list.querySelector('div')!.innerHTML = MORE.map(([id, word]) => `<p><b>${times(measured(id).rival.lead)}</b><span>${word}</span></p>`).join('');
/** The versions behind the raced figures (benchmarks/reports). */
const VERSION: Record<string, string> = { Crater: '0.9', MeshLib: '3.2.0', Trueform: '0.9.17' };
/** Seconds the competitor's bar takes. */
const LAST = 2;
const digits = (ms: number) => (ms >= 100 ? 0 : ms >= 10 ? 1 : ms >= 1 ? 2 : 3);
const step = (a: number, b: number, t: number) => { const x = Math.min(1, Math.max(0, (t - a) / (b - a))); return x * x * (3 - 2 * x); };

const box = document.querySelector<HTMLElement>('.race')!;
const intro = document.querySelector<HTMLElement>('.intro')!;
export function race(name: string, t: number, end: number) {
  intro.style.opacity = String(name === 'lion' ? step(0, 0.01, t + 0.01) * (1 - step(1.45, 1.75, t)) : 0);
  list.style.opacity = name === 'more' ? String(1 - step(end - 0.35, end - 0.05, t)) : '0';
  list.querySelectorAll<HTMLElement>('p').forEach((p, i) => { const on = step(0.2 + i * 0.2, 0.42 + i * 0.2, t); p.style.opacity = String(on); p.style.transform = `translateY(${(1 - on) * 2}vh)`; });
  const simple = name === 'simple';
  const count = document.querySelector<HTMLElement>('.count')!;
  count.style.opacity = String(simple ? step(0.2, 0.5, t) * (1 - step(end - 0.4, end - 0.1, t)) : 0);
  if (simple) count.querySelector('b')!.textContent = (window as any).triangles.toLocaleString('en-US');
  const r = RACES[name];
  if (!r) return void (box.style.opacity = '0');
  const { rival, ours } = measured(r.id, r.variant);
  box.style.opacity = String(step(r.from - 0.3, r.from, t) * (1 - step(end - 0.4, end - 0.1, t)));
  const past = Math.max(0, t - r.from);
  const lanes = [['Crater', ours], [rival.name, rival.ms]] as [string, number][];
  const q = (s: string) => box.querySelector<HTMLElement>(s)!;
  q('.word').textContent = r.word;
  if (three) q('.call').textContent = CALLS[name];
  q('.load').innerHTML = `${r.load}<br>Slowed down. ${three ? 'Rust engine' : 'Measured'} on an RTX 4090 PC`;
  lanes.forEach(([who, ms], i) => {
    const lane = box.querySelectorAll<HTMLElement>('.lane')[i];
    const now = Math.min(ms, (past / LAST) * rival.ms);
    lane.querySelector<HTMLElement>('i')!.style.width = `${(now / rival.ms) * 100}%`;
    if (!VERSION[who]) throw new Error(`no version for ${who}`);
    lane.querySelector('span')!.innerHTML = `${who} <em>${VERSION[who]}</em>`;
    lane.querySelector('b')!.textContent = `${now.toLocaleString('en-US', { minimumFractionDigits: digits(ms), maximumFractionDigits: digits(ms) })} ms`;
  });
  q('.light b').textContent = `${past ? lightKm(Math.min(ours, (past / LAST) * rival.ms)) : 0} km`;
  const done = r.from + LAST / rival.lead;
  const lead = q('.lead');
  lead.style.opacity = String(step(done, done + 0.2, t));
  q('.lead b').textContent = times(rival.lead);
}
