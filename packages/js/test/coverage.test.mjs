import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { offered, uses } from './engine.mjs';

/**
 * engine.json lists everything in the Rust engine that the package does not
 * use, with the reason. A new function, setting or choice in the engine fails
 * this test until JavaScript has it or the list says why not.
 *
 * It looks for names in the source. That something is used does not show that
 * it works: the other tests do.
 */
test('everything in the engine is in the package, or in the list of what is not', () => {
  const reasons = JSON.parse(readFileSync(new URL('engine.json', import.meta.url), 'utf8'));
  const listed = Object.values(reasons).flat();
  const all = offered();
  assert.ok(all.length > 1000, `only ${all.length} found: the search is broken`);
  assert.equal(new Set(listed).size, listed.length, 'listed twice');
  const used = uses();
  const missing = all.filter((item) => !used(item));
  assert.deepEqual(missing.filter((item) => !listed.includes(item)), [], 'not in JavaScript and not in engine.json');
  assert.deepEqual(listed.filter((item) => !missing.includes(item)), [], 'in engine.json, but used or gone');
});
