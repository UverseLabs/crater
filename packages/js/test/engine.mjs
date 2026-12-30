import { readdirSync, readFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const crates = fileURLToPath(new URL('../../../crates/', import.meta.url));
const files = (folder) => readdirSync(folder, { recursive: true, withFileTypes: true }).filter((f) => f.isFile() && f.name.endsWith('.rs')).map((f) => join(f.parentPath, f.name).replaceAll('\\', '/'));
const read = (file) => readFileSync(file, 'utf8');

/** Without comments, tests and hidden items. */
const code = (text) => text.replace(/\/\/[^\n]*/g, '').replace(/^#\[cfg\((?:all\()?test\b.*\n(?:#\[.*\n)*(?:.*;\n|[\s\S]*?^[})\]]+;?\n)/gm, '');

/** What the Rust engine offers in public, by kind: functions, methods, settings and choices. */
export function offered() {
  const found = new Set();
  for (const file of files(join(crates, 'crater/src'))) {
    if (/test/.test(basename(file)) || /(^|\/)(main|bin)\b/.test(file.split('/src/')[1])) continue;
    const text = code(read(file));
    for (const [, name] of text.matchAll(/^pub (?:async )?fn (\w+)/gm)) found.add(`fn ${name}`);
    for (const [, type, body] of text.matchAll(/^impl(?:<[^>]*>)? (\w+)(?:<[^>]*>)? \{\n([\s\S]*?)^\}/gm))
      for (const [, name] of body.matchAll(/^ {4}pub (?:async )?fn (\w+)/gm)) found.add(`fn ${type}.${name}`);
    for (const [, type, body] of text.matchAll(/^pub struct (\w*(?:Options|Criteria|Selection|Constraints|Signals|Request))(?:<[^>]*>)? \{\n([\s\S]*?)^\}/gm))
      for (const [, name] of body.matchAll(/^ {4}pub (\w+):/gm)) found.add(`setting ${type}.${name}`);
    for (const [, type, body] of text.matchAll(/^pub enum (\w*(?:Policy|Mode|Method|Kind|Rule|Pattern|Placement|Strategy|Weighting|Weld|Sign|Operation|Kernel|Orientation|Algorithm|Target|Connectivity|Representative|Execution|Format|Constraint|Scheme|Handling|Solve|Phase|Search|Filter|Guarantee|Capture|Fill\w*|Provenance))(?:<[^>]*>)? \{\n([\s\S]*?)^\}/gm))
      for (const [, name] of body.matchAll(/^ {4}([A-Z]\w*)/gm)) found.add(`choice ${type}::${name}`);
  }
  return [...found].sort();
}

/** The functions in a file, with their signatures. */
const functions = (text) => text.split(/^(?= *(?:pub(?:\([a-z]+\))? )?(?:async )?fn )/m);

/**
 * Whether the source of the package uses it. A setting counts only where a
 * function that deals with its type sets it, or where any function does when
 * no other type has a setting of that name. `limits!` lists types with the
 * settings that `limits` changes.
 */
export function uses() {
  // Not what only Python uses.
  const native = /^( *)#\[cfg\(not\(target_arch = "wasm32"\)\)\]\n(?=\1(?:pub |impl |async |fn ))(?:.*\n)*?\1\}\n/gm;
  const told = /\b(?:listening!\((?:[^\n]*\);$|[\s\S]*?^ *\);$)|listening! \{\n[\s\S]*?^( *)\}$|note!\([^;]*;)/gm;
  const others = /\/(native|finish|placing|gpu_live|kept|gpu_chain)\.rs$|\/(reports|calls)\//;
  const all = files(join(crates, 'crater-bind/src')).filter((file) => !others.test(file)).map((file) => code(read(file).replace(native, '').replace(told, '')));
  const text = all.join('\n');
  const words = new Set(text.match(/\w+/g));
  const bodies = all.flatMap(functions).map((body) => ({ body, words: new Set(body.match(/\w+/g)) }));
  const limits = new Set();
  for (const [, block] of text.matchAll(/^limits! \{\n([\s\S]*?)^\}/gm))
    for (const [, type, names] of block.matchAll(/(\w+)(?:<[^>]*>)?:([^;]*);/g)) for (const name of names.match(/\w+/g)) limits.add(`${type}.${name}`);
  const owners = new Map();
  for (const item of offered()) if (item.startsWith('setting ')) { const last = item.split('.')[1]; owners.set(last, (owners.get(last) ?? 0) + 1); }
  return (item) => {
    const [kind, name] = item.split(' ');
    if (kind === 'fn') return new RegExp(`\\b${name.split('.').at(-1)}\\b(?:::<[^>]*>)?\\s*\\(`).test(text);
    const last = name.split(/\.|::/).at(-1);
    const type = name.split(/\.|::/)[0];
    if (kind === 'setting' && (limits.has(name) || (owners.get(last) === 1 && new RegExp(`\\.${last}\\s*=[^=]`).test(text)))) return true;
    if (!words.has(type)) return false;
    if (kind === 'setting') {
      const set = new RegExp(`(?:\\.${last}(?:\\.\\w+)*\\s*=[^=]|\\b${last}\\s*:|^\\s*${last},$|&mut \\w+(?:\\.\\w+)*\\.${last}\\b)`, 'm');
      return bodies.some((part) => part.words.has(type) && part.words.has(last) && set.test(part.body.slice(part.body.indexOf('{'))));
    }
    return new RegExp(`\\b${type}::(?:\\{[^}]*\\b)?${last}\\b`).test(text);
  };
}
