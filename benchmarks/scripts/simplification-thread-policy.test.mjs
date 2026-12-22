import assert from 'node:assert/strict';
import test from 'node:test';
import { simplificationThreadPolicy } from './simplification-thread-policy.mjs';

const native = { library: 'meshlib', driver_threads: 1,
  thread_policy: 'library-default', tbb_max_allowed_parallelism: 32 };

test('native defaults report a scheduler budget rather than one driver thread', () => {
  assert.deepEqual(simplificationThreadPolicy(native), {
    policy: 'library-default', driver_threads: 1, parallelism_budget: 32,
  });
});
test('a one-thread native budget still retains the library-default policy', () => {
  assert.equal(simplificationThreadPolicy({ ...native,
    tbb_max_allowed_parallelism: 1 }).policy, 'library-default');
});
test('scalar PhotonMesh explicitly reports one thread', () => {
  assert.deepEqual(simplificationThreadPolicy({ library: 'photonmesh',
    thread_policy: 'single-thread', driver_threads: 1 }), {
    policy: 'single-thread', driver_threads: 1, parallelism_budget: 1,
  });
});
test('missing telemetry is not silently interpreted as a one-thread limit', () => {
  assert.throws(() => simplificationThreadPolicy({ library: 'meshlib' }));
  const { tbb_max_allowed_parallelism, ...missing } = native;
  assert.throws(() => simplificationThreadPolicy(missing));
});
test('invalid concurrency and unknown policies fail closed', () => {
  for (const value of [0, -1, 1.5, NaN, Infinity, '32', 2 ** 53]) {
    assert.throws(() => simplificationThreadPolicy({ ...native,
      tbb_max_allowed_parallelism: value }));
  }
  assert.throws(() => simplificationThreadPolicy({ ...native, driver_threads: 2 }));
  assert.throws(() => simplificationThreadPolicy({ ...native, thread_policy: 'single-thread' }));
  assert.throws(() => simplificationThreadPolicy({ ...native, library: 'unknown' }));
});
