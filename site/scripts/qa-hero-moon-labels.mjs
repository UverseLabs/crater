// An annotated still of the hero's Moon at rest, for checking positions:
//   node scripts/qa-hero-moon-labels.mjs IN.png OUT.png [dpr]
// IN is a 1440x900 hero still at rest (scripts/qa-hero-moon.mjs). Finds the
// disk, projects the maria and named craters of src/hero/body.ts with the
// hero camera (fov 18°, distance 11.15) and labels them.
import { chromium } from 'playwright-core';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [src, out, dprArg = '2'] = process.argv.slice(2);
const dpr = Number(dprArg);
const body = readFileSync(new URL('../src/hero/body.ts', import.meta.url), 'utf8');
const maria = [];
for (const m of body.matchAll(/\['((?:Mare|Oceanus|Sinus|Lacus|Palus)[^']*)', [\d.]+, \[([\s\S]*?)\]\],/g)) {
  const caps = [...m[2].matchAll(/\[(-?[\d.]+), (-?[\d.]+), ([\d.]+)\]/g)].map((c) => c.slice(1).map(Number));
  let w = 0, x = 0, y = 0, z = 0;
  for (const [lat, lon, r] of caps) {
    const p = (lat * Math.PI) / 180, l = (lon * Math.PI) / 180, k = r * r;
    x += k * Math.cos(p) * Math.sin(l); y += k * Math.sin(p); z += k * Math.cos(p) * Math.cos(l); w += k;
  }
  maria.push({ name: m[1], x: x / w, y: y / w, z: z / w, km: 0 });
}
const KEY = ['Tycho', 'Copernicus', 'Kepler', 'Aristarchus', 'Plato', 'Grimaldi', 'Clavius', 'Ptolemaeus', 'Alphonsus', 'Arzachel', 'Theophilus', 'Cyrillus', 'Catharina', 'Langrenus', 'Petavius', 'Archimedes', 'Eratosthenes', 'Gassendi', 'Schickard', 'Proclus'];
const craters = [];
for (const m of body.matchAll(/\['([^']+)', (-?[\d.]+), (-?[\d.]+), ([\d.]+), '(fresh|complex|flooded|old)'/g)) {
  if (!KEY.includes(m[1])) continue;
  const p = (Number(m[2]) * Math.PI) / 180, l = (Number(m[3]) * Math.PI) / 180;
  craters.push({ name: m[1], x: Math.cos(p) * Math.sin(l), y: Math.sin(p), z: Math.cos(p) * Math.cos(l), km: Number(m[4]) });
}

const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const b = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), args: ['--disable-gpu'] });
const p = await b.newPage({ viewport: { width: 1200, height: 1200 } });
await p.setContent('<body style="margin:0;background:#000"><canvas id=c></canvas></body>');
const data = await p.evaluate(async ({ png, maria, craters, dpr }) => {
  const img = new Image();
  img.src = 'data:image/png;base64,' + png;
  await img.decode();
  const w = img.width, h = img.height;
  const work = new OffscreenCanvas(w, h).getContext('2d');
  work.drawImage(img, 0, 0);
  const px = work.getImageData(0, 0, w, h).data;
  const lum = (x, y) => px[(y * w + x) * 4];
  // The disk: right, top and bottom extents in the right half, above the readout.
  let top = h, bottom = 0, right = 0;
  for (let y = Math.round(150 * dpr); y < Math.round(740 * dpr); y++)
    for (let x = Math.round(780 * dpr); x < w; x++)
      if (lum(x, y) > 40) {
        top = Math.min(top, y); bottom = Math.max(bottom, y); right = Math.max(right, x);
      }
  const R = (bottom - top) / 2, cy = (top + bottom) / 2, cx = right - R;
  const D = 11.15, limb = 1 / Math.sqrt(D * D - 1);
  const S = 1100, k = S / (2.5 * R);
  const ctx = document.getElementById('c').getContext('2d');
  ctx.canvas.width = S; ctx.canvas.height = S;
  ctx.drawImage(img, cx - 1.25 * R, cy - 1.25 * R, 2.5 * R, 2.5 * R, 0, 0, S, S);
  const at = (f) => [S / 2 + (R * k * f.x) / (D - f.z) / limb, S / 2 - (R * k * f.y) / (D - f.z) / limb];
  ctx.font = '600 17px sans-serif';
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';
  for (const f of maria) {
    if (f.z < 0.15) continue;
    const [x, y] = at(f);
    ctx.fillStyle = 'rgba(120,200,255,0.95)';
    ctx.textAlign = 'center';
    ctx.strokeStyle = 'rgba(0,0,0,0.8)'; ctx.lineWidth = 4;
    ctx.strokeText(f.name, x, y); ctx.fillText(f.name, x, y);
  }
  ctx.font = '15px sans-serif';
  for (const f of craters) {
    const [x, y] = at(f);
    const r = Math.max(3, (R * k * (f.km / 2 / 1737.4)) / limb / D);
    ctx.strokeStyle = 'rgba(255,190,60,0.95)'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
    ctx.textAlign = 'left';
    ctx.strokeStyle = 'rgba(0,0,0,0.85)'; ctx.lineWidth = 4;
    ctx.strokeText(f.name, x + r + 4, y); ctx.fillStyle = 'rgba(255,200,90,1)'; ctx.fillText(f.name, x + r + 4, y);
  }
  return { cx, cy, R };
}, { png: readFileSync(src).toString('base64'), maria, craters, dpr });
console.log('disk', data);
await (await p.$('#c')).screenshot({ path: out });
await b.close();
