import assert from 'node:assert/strict';

// Driver process count is not a native library's internal scheduler budget.
// This telemetry describes allowed concurrency, not observed active workers.
export function simplificationThreadPolicy(report) {
  assert.equal(report.driver_threads, 1, 'expected one serial benchmark driver');
  if (report.library === 'photonmesh') {
    assert.equal(report.thread_policy, 'single-thread');
    return { policy: 'single-thread', driver_threads: 1, parallelism_budget: 1 };
  }
  assert.equal(report.library, 'meshlib');
  assert.equal(report.thread_policy, 'library-default');
  assert.ok(Number.isSafeInteger(report.tbb_max_allowed_parallelism) &&
    report.tbb_max_allowed_parallelism >= 1, 'invalid native TBB parallelism budget');
  return { policy: 'library-default', driver_threads: 1,
    parallelism_budget: report.tbb_max_allowed_parallelism };
}
