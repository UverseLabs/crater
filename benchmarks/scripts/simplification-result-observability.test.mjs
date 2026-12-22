// Synthetic metadata mutations, not performance measurements.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createHash } from 'node:crypto';
import { assertCurrentSimplificationResultObserved, SIMPLIFICATION_RICH_TIMED_SCOPE }
  from './simplification-result-observability.mjs';

const accepted = () => ({ schema: 'photonmesh-simplification-screen-1', library: 'photonmesh',
  evidence_status: 'development-not-certified', rich_output_observed: true,
  timed_scope: SIMPLIFICATION_RICH_TIMED_SCOPE, input_sha256: '1'.repeat(64),
  samples: 11, one_shot_ms: 1, warm_ms: Array(11).fill(1) });
function rebound(value) {
  const bytes = Buffer.from(JSON.stringify(value));
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  assert.match(sha256, /^[0-9a-f]{64}$/);
  // Every mutation has a matching fresh byte identity; the marker guard must
  // reject semantics rather than rely on a stale digest accidentally failing.
  return JSON.parse(bytes);
}
function checkPair(control, candidate) {
  assertCurrentSimplificationResultObserved(rebound(control));
  assertCurrentSimplificationResultObserved(rebound(candidate));
}

test('same-harness full-rich markers accept both control/candidate orders', () => {
  for (const order of [['control', 'candidate'], ['candidate', 'control']]) {
    const reports = { control: accepted(), candidate: accepted() };
    assert.doesNotThrow(() => checkPair(reports[order[0]], reports[order[1]]));
  }
});
test('new marker alone cannot certify an old or mismatched timed scope', () => {
  for (const value of [undefined, null, '', 'fresh-source-and-owned-mesh-extraction',
    'geometry-only', SIMPLIFICATION_RICH_TIMED_SCOPE + '-other']) {
    const report = accepted(); report.timed_scope = value;
    assert.throws(() => assertCurrentSimplificationResultObserved(rebound(report)), /same rich-result timed scope/);
  }
});
test('scope string alone cannot certify missing, false, or mistyped observation', () => {
  for (const value of [undefined, null, false, 0, 1, 'true', {}, []]) {
    const report = accepted(); report.rich_output_observed = value;
    assert.throws(() => assertCurrentSimplificationResultObserved(rebound(report)), /full-result timing barrier/);
  }
});
test('legacy/legacy and mixed old/new current A/B fail in both orders', () => {
  const old = accepted(); delete old.rich_output_observed; delete old.timed_scope;
  for (const pair of [[old, old], [old, accepted()], [accepted(), old]])
    assert.throws(() => checkPair(...pair), /full-result timing barrier/);
});
test('a single changed lane cannot hide behind an earlier accepted report', () => {
  const reports = [accepted(), accepted(), accepted(), accepted()];
  reports[2].rich_output_observed = false;
  assert.throws(() => reports.forEach(report => assertCurrentSimplificationResultObserved(rebound(report))),
    /full-result timing barrier/);
});
test('native geometry extraction is not relabeled as PhotonMesh rich report observation', () => {
  const native = accepted(); native.library = 'meshlib';
  assert.throws(() => assertCurrentSimplificationResultObserved(rebound(native)), /PhotonMesh A\/B contract/);
});
test('guard neither mutates reports nor turns geometry traces into rich-report parity', () => {
  const report = accepted(), before = JSON.stringify(report);
  assertCurrentSimplificationResultObserved(report);
  assert.equal(JSON.stringify(report), before);
  assert.equal(report.rich_report_parity, undefined);
  assert.equal(report.full_result_checks, undefined);
});
