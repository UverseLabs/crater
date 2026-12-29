/** Which settings each operation of the Rust wrapper reads, found in its source. */
import { readFileSync } from 'node:fs';

const folder = new URL('../../../crates/crater-bind/src/', import.meta.url);

/** The body of every function, by name. Functions with one name count together. */
function bodies(file) {
  const found = [];
  let [open, depth] = [undefined, 0];
  for (const line of readFileSync(new URL(file, folder), 'utf8').split('\n')) {
    const code = line.replace(/\/\/.*$/, '');
    const start = open ? null : code.match(/\bfn (\w+)/);
    if (start) [open, depth] = [{ name: start[1], exported: /^ {4}pub |^pub (async )?fn/.test(code), file, text: '', body: false }, 0];
    if (!open) continue;
    open.text += `${code}\n`;
    const plain = code.replace(/"(\\.|[^"\\])*"/g, '""').replace(/'[{}]'/g, '');
    for (const sign of plain) if (sign === '{') (depth++, (open.body = true)); else if (sign === '}') depth--;
    if (open.body && depth === 0) (found.push(open), (open = undefined));
    else if (!open.body && /;\s*$/.test(code)) open = undefined;
  }
  return found;
}

export function settingsOf(files = ['lib.rs', 'ops.rs', 'more.rs', 'settings.rs', 'attributes.rs', 'gpu_mesh.rs', 'gpu_ops.rs', 'gpu_resident.rs']) {
  const all = files.flatMap(bodies);
  const reads = ({ text }) => [...text.matchAll(/\.(?:get|number|from_zero|numbers|flag|choice|doubles|floats|uints|ids|radians|degrees)\(\s*"(\w+)"/g)].map((m) => m[1]);
  const inSettings = new Map(all.filter((f) => f.file === 'settings.rs').map((f) => [f.name, f]));
  // Other functions that are handed the settings.
  const helpers = new Map(all.filter((f) => f.file !== 'settings.rs' && /settings: &(settings::)?Settings/.test(f.text)).map((f) => [f.name, f]));
  const known = new Map();
  const collect = (f, seen = new Set()) => {
    if (seen.has(f)) return new Set();
    seen.add(f);
    const names = new Set(f.file === 'settings.rs' || /ettings\b/.test(f.text) ? reads(f) : []);
    if (/\.(limits|grow)(::<[^>]*(<[^>]*>)?>)?\(/.test(f.text)) names.add('limits');
    const calls = [...f.text.matchAll(/(?:ettings\)?|self|\))\s*\.(\w+)\(/g)].map((m) => inSettings.get(m[1]));
    const handed = /ettings\b/.test(f.text) ? [...f.text.matchAll(/\b(\w+)\(/g)].map((m) => helpers.get(m[1])) : [];
    for (const next of [...calls, ...handed]) if (next && next !== f) for (const name of collect(next, seen)) names.add(name);
    return names;
  };
  for (const f of all) if (f.file !== 'settings.rs' && /settings: (&?Value)/.test(f.text)) known.set(`${f.file.replace('.rs', '')}:${f.name}`, [...collect(f)].sort());
  return known;
}

if (process.argv[1]?.endsWith('settings-of.mjs')) for (const [name, names] of settingsOf()) console.log(name, names.join(' '));
