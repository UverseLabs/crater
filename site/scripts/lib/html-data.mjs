// Vite plugin: fills {{ format:path }} tokens in the HTML pages from
// src/data/crater.json, at dev-serve time and at build time, so numbers in
// copy are static text (no layout shift, readable without JavaScript) but
// never typed by hand.
//
//   {{ ms:segmentation.Giant.cpu }}        a lane median, formatted like the tables
//   {{ times:levelset.derived.giantRival.lead }}
//   {{ int:facts.minkowskiGpuMinPairs }}
//   {{ km:segmentation.Giant.emit }}       how far light travels in that many ms
//   {{ text:project.install }}             any string, HTML-escaped
//   {{ count:inventory.groups }}           array length
//   {{ millions:boolean.sizes.Giant }}     a count in millions, two decimals ("2.68 million"),
//                                          from a number or a text that carries one
//   {{ mega:boolean.sizes.Giant }}         the same, compact ("2.68M")
//   {{ fps:segmentation.Giant.fps.emit }}  results per second with unit, or nothing when null
//   {{ fpsFromMs:boolean.modes.derived.giantRival.ms }}  rate for a time in milliseconds
//   {{ int:renders.hero.craters }}          a fact of a baked render (src/data/renders.json)
//
// A path that starts with a feature id reads that feature; a size after it
// (Small, Medium, Huge, Giant) reads that size's lane row.
import { readFileSync } from 'node:fs';
import { fpsText, resultsPerSecond } from '../../src/data/rates.mjs';
export { fpsText };

const LIGHT_KM_PER_MS = 299_792.458 / 1000;

/** How far light travels in `value` ms: whole km below 1,000, else 3 significant digits. */
export function lightKm(value) {
  const km = value * LIGHT_KM_PER_MS;
  if (km < 10) return km.toFixed(1);
  if (km < 1000) return Math.round(km).toLocaleString('en-US');
  const step = 10 ** (Math.floor(Math.log10(km)) - 2);
  return (Math.round(km / step) * step).toLocaleString('en-US');
}

function ms(value) {
  if (value >= 1000) return Math.round(value).toLocaleString('en-US');
  if (value >= 100) return value.toFixed(0);
  if (value >= 10) return value.toFixed(1);
  if (value >= 1) return value.toFixed(2);
  return value.toFixed(3);
}

const formats = {
  ms,
  int: (v) => Math.round(v).toLocaleString('en-US'),
  times: (v) => (v >= 100 ? `${Math.round(v).toLocaleString('en-US')}×` : `${v.toFixed(1)}×`),
  km: (v) => lightKm(v),
  fps: (v) => (v == null ? '' : `${fpsText(v)} fps`),
  fpsFromMs: (ms) => formats.fps(resultsPerSecond(ms)),
  text: (v) => String(v),
  count: (v) => String(v.length),
  // "2,682,304 triangles" or 2682304: the short form for running text.
  millions: (v) => `${(Number(String(v).replace(/[^\d]/g, '')) / 1e6).toFixed(2)} million`,
  // The same, compact ("2.68M"), for lines with no room to spare.
  mega: (v) => `${(Number(String(v).replace(/[^\d]/g, '')) / 1e6).toFixed(2)}M`,
};

const escape = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export function resolvePath(data, path) {
  const parts = path.split('.');
  const feature = data.features.find((f) => f.id === parts[0]);
  let value;
  if (feature) {
    if (data.sizes.includes(parts[1])) value = parts.slice(2).reduce((o, k) => o?.[k], feature.rows[parts[1]]);
    else value = parts.slice(1).reduce((o, k) => o?.[k], feature);
  } else {
    value = parts.reduce((o, k) => o?.[k], data);
  }
  return value;
}

// Conditional blocks: <!-- if:lead.ready --> … <!-- else --> … <!-- endif -->
// keeps the first part when the path is truthy, else the optional second
// part (no nesting).
function fillBlocks(html, data) {
  return html.replace(/<!--\s*if:([\w.]+)\s*-->([\s\S]*?)<!--\s*endif\s*-->/g, (_, path, body) => {
    const [yes, no = ''] = body.split(/<!--\s*else\s*-->/);
    return resolvePath(data, path) ? yes : no;
  });
}

export function fillTokens(html, data) {
  const missing = [];
  const out = fillBlocks(html, data).replace(/\{\{\s*(\w+):([\w.]+)\s*\}\}/g, (token, format, path) => {
    const value = resolvePath(data, path);
    const fmt = formats[format];
    // A missing measurement has no rate. Unknown paths still fail the build.
    if ((value == null && !(format === 'fps' && value === null)) || !fmt) {
      missing.push(token);
      return '??';
    }
    return escape(fmt(value));
  });
  return { html: out, missing };
}

export default function craterData(jsonPath, rendersPath) {
  let command = 'serve';
  return {
    name: 'crater-data',
    configResolved(config) {
      command = config.command;
    },
    transformIndexHtml: {
      order: 'pre',
      handler(html, ctx) {
        const data = JSON.parse(readFileSync(jsonPath, 'utf8'));
        if (rendersPath) data.renders = JSON.parse(readFileSync(rendersPath, 'utf8'));
        const { html: filled, missing } = fillTokens(html, data);
        if (missing.length) {
          const message = `crater-data: ${ctx.path}: unresolved ${missing.join(', ')}`;
          if (command === 'build') throw new Error(message);
          console.warn(message);
        }
        return filled;
      },
    },
    configureServer(server) {
      // A rerun of build-data reloads every page.
      const slash = (p) => p.replace(/\\/g, '/');
      const watched = [jsonPath, rendersPath].filter(Boolean).map(slash);
      server.watcher.add(watched);
      server.watcher.on('change', (file) => {
        if (watched.includes(slash(file))) server.ws.send({ type: 'full-reload' });
      });
    },
  };
}
