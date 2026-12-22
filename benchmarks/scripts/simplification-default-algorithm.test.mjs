import assert from 'node:assert/strict';
import test from 'node:test';
import { assertDefaultSimplificationAlgorithm } from './simplification-default-algorithm.mjs';

test('historical and explicit default reports retain replay compatibility', () => {
  assert.doesNotThrow(() => assertDefaultSimplificationAlgorithm({}));
  assert.doesNotThrow(() => assertDefaultSimplificationAlgorithm({
    algorithm: 'quadric-error-ranking-original-qem-placement',
  }));
});

test('experimental and unknown algorithms cannot enter default certification', () => {
  for (const algorithm of ['midpoint-qem-ranking-original-qem-placement',
    'shortest-edge-ranking-qem-placement', '', null]) {
    assert.throws(() => assertDefaultSimplificationAlgorithm({ algorithm }),
      /requires a separately labeled campaign/);
  }
});

test('compact and unknown queue layouts cannot enter default certification', () => {
  assert.doesNotThrow(() => assertDefaultSimplificationAlgorithm({
    queue_liveness: 'original-vertex-record-bool-u32',
  }));
  for (const queue_liveness of ['compact-authoritative-u64-plane', '', null]) {
    assert.throws(() => assertDefaultSimplificationAlgorithm({ queue_liveness }),
      /requires a separately labeled campaign/);
  }
});

test('encoded and unknown priorities cannot enter default certification', () => {
  assert.doesNotThrow(() => assertDefaultSimplificationAlgorithm({queue_priority_encoding:'original-f64-total-cmp'}));
  for (const queue_priority_encoding of ['encoded-ieee754-total-order-i64','',null]) {
    assert.throws(() => assertDefaultSimplificationAlgorithm({queue_priority_encoding}), /requires a separately labeled campaign/);
  }
});

test('direct and unknown remap implementations cannot enter default certification', () => {
  assert.doesNotThrow(() => assertDefaultSimplificationAlgorithm({remap_application:'original-old-new-snapshot'}));
  for (const remap_application of ['direct-validated-plan-no-snapshot','',null]) {
    assert.throws(() => assertDefaultSimplificationAlgorithm({remap_application}), /requires a separately labeled campaign/);
  }
});
