import assert from 'node:assert/strict';
import test from 'node:test';
import { distribution, formatMilliseconds, verifyDistribution } from './feature-matrix-statistics.mjs';

test('nearest-rank median, tails, and MAD are recomputed from raw samples', () => {
  const expected = { n: 4, median: 2, p95: 4, p99: 4, mad: 1, min: 1, max: 4 };
  assert.deepEqual(distribution([4, 1, 3, 2]), expected);
  assert.deepEqual(verifyDistribution([4, 1, 3, 2], expected, 'lane'), expected);
});

test('each falsified statistic is rejected, including MAD and sample count', () => {
  const samples = [1, 2, 3, 4];
  const valid = distribution(samples);
  for (const key of ['n', 'median', 'p95', 'p99', 'mad', 'min', 'max']) {
    assert.throws(() => verifyDistribution(samples, { ...valid, [key]: valid[key] + 1 }, 'lane'),
      new RegExp(`lane\\.${key}`));
  }
  assert.throws(() => distribution([1, Number.NaN]), /nonnegative finite/);
  assert.throws(() => distribution([0]), /below timer resolution/);
  assert.throws(() => distribution([-1, 1]), /nonnegative finite/);
});

test('sub-resolution zero samples remain raw but cannot define a zero median', () => {
  const samples = [0, 1, 2, 3];
  const expected = { n: 4, median: 1, p95: 3, p99: 3, mad: 1, min: 0, max: 3 };
  assert.deepEqual(distribution(samples), expected);
  assert.deepEqual(verifyDistribution(samples, expected, 'lane'), expected);
  assert.throws(() => distribution([0, 0, 1]), /below timer resolution/);
});

test('sub-millisecond values stay visible in rendered millisecond tables', () => {
  assert.equal(formatMilliseconds(.000016), '0.000016');
  assert.equal(formatMilliseconds(.000375), '0.000375');
  assert.equal(formatMilliseconds(.004375), '0.004');
  assert.equal(formatMilliseconds(12.34567), '12.346');
  assert.equal(formatMilliseconds(0), '0.000');
  assert.notEqual(formatMilliseconds(1e-8), '0.000');
});
