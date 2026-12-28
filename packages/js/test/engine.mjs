import { readdirSync, readFileSync } from 'node:fs';
import { basename, join } from 'node:path';

const crates = new URL('../../../crates/', import.meta.url).pathname;
const files = (folder) => readdirSync(folder, { recursive: true, withFileTypes: true }).filter((f) => f.isFile() && f.name.endsWith('.rs')).map((f) => join(f.parentPath, f.name));
const read = (file) => readFileSync(file, 'utf8');

/** Without comments, tests and hidden items. */
const code = (text) => text.replace(/\/\/[^\n]*/g, '').split(/^#\[cfg\((?:all\()?test\b/m)[0];

/** What the Rust engine offers in public, by kind: functions, methods, settings and choices. */
export function offered() {
  const found = new Set();
  for (const file of files(join(crates, 'crater/src'))) {
    if (/test/.test(basename(file)) || /(^|\/)(main|bin)\b/.test(file.split('/src/')[1])) continue;
    const text = code(read(file));
    for (const [, name] of text.matchAll(/^pub (?:async )?fn (\w+)/gm)) found.add(`fn ${name}`);
    for (const [, type, body] of text.matchAll(/^impl(?:<[^>]*>)? (\w+)(?:<[^>]*>)? \{\n([\s\S]*?)^\}/gm))
      for (const [, name] of body.matchAll(/^ {4}pub (?:async )?fn (\w+)/gm)) if (!type.startsWith('Gpu') || name.startsWith('prepare_')) found.add(`fn ${type}.${name}`);
    for (const [, type, body] of text.matchAll(/^pub struct (\w*(?:Options|Criteria|Selection|Constraints|Signals|Request))(?:<[^>]*>)? \{\n([\s\S]*?)^\}/gm))
      for (const [, name] of body.matchAll(/^ {4}pub (\w+):/gm)) found.add(`setting ${type}.${name}`);
    for (const [, type, body] of text.matchAll(/^pub enum (\w*(?:Policy|Mode|Method|Kind|Rule|Pattern|Placement|Strategy|Weighting|Weld|Sign|Operation|Kernel|Orientation|Algorithm|Target|Connectivity|Representative|Execution|Format|Constraint|Scheme|Handling|Solve|Phase|Search|Filter|Guarantee|Capture|Fill\w*|Provenance))(?:<[^>]*>)? \{\n([\s\S]*?)^\}/gm))
      for (const [, name] of body.matchAll(/^ {4}([A-Z]\w*)/gm)) found.add(`choice ${type}::${name}`);
  }
  return [...found].sort();
}

/** Whether the source of the package uses it. */
export function uses() {
  const text = files(join(crates, 'crater-js/src')).map(read).map(code).join('\n');
  const words = new Set(text.match(/\w+/g));
  return (item) => {
    const [kind, name] = item.split(' ');
    if (kind === 'fn') return new RegExp(`\\b${name.split('.').at(-1)}\\b(?:::<[^>]*>)?\\s*\\(`).test(text);
    const last = name.split(/\.|::/).at(-1);
    if (kind === 'setting' && !words.has(name.split('.')[0])) return false;
    if (kind === 'setting') return new RegExp(`(?:\\.${last}\\s*=[^=]|\\b${last}\\s*:|\\{[^{}]*\\b${last}\\s*,|\\.${last}\\b)`).test(text);
    const type = name.split('::')[0];
    return words.has(type) ? new RegExp(`\\b${type}::(?:\\{[^}]*\\b)?${last}\\b`).test(text) : false;
  };
}
