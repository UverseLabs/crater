import assert from 'node:assert/strict';

// Historical reports predate this field. Explicit experiments must never be
// certified under the default-QEM engine identity by the existing promoter.
export function assertDefaultSimplificationAlgorithm(report) {
  assert.ok(report.remap_application === undefined ||
    report.remap_application === 'original-old-new-snapshot',
  `non-default remap application requires a separately labeled campaign: ${report.remap_application}`);
  assert.ok(report.queue_priority_encoding === undefined ||
    report.queue_priority_encoding === 'original-f64-total-cmp',
  `non-default priority encoding requires a separately labeled campaign: ${report.queue_priority_encoding}`);
  assert.ok(report.queue_liveness === undefined ||
    report.queue_liveness === 'original-vertex-record-bool-u32',
  `non-default queue layout requires a separately labeled campaign: ${report.queue_liveness}`);
  assert.ok(report.algorithm === undefined ||
    report.algorithm === 'quadric-error-ranking-original-qem-placement',
  `non-default simplification algorithm requires a separately labeled campaign: ${report.algorithm}`);
}
