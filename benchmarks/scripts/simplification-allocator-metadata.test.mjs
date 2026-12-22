import assert from 'node:assert/strict';
import test from 'node:test';
import {allocatorSelection, allocatorBuildFlag} from './simplification-allocator-metadata.mjs';

test('historical missing metadata makes no allocator claim', () => {
  assert.equal(allocatorSelection({}), 'unrecorded');
  assert.equal(allocatorBuildFlag(new Set(['unrecorded'])),
    'Allocator selection unrecorded; no allocator claim');
});

test('explicit selection survives and unknown/mixed selections fail', () => {
  for (const selected of ['rust-system', 'windows-mimalloc']) {
    assert.equal(allocatorSelection({allocator_selection: selected}), selected);
    assert.equal(allocatorBuildFlag(new Set([selected])),
      `Producer allocator selection: ${selected}`);
  }
  assert.throws(() => allocatorSelection({allocator_selection: 'guess'}));
  assert.throws(() => allocatorBuildFlag(new Set()));
  assert.throws(() => allocatorBuildFlag(new Set(['rust-system', 'windows-mimalloc'])));
});
