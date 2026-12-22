import assert from 'node:assert/strict';
import { test } from 'node:test';
import { coverageText } from './generate-feature-matrix.mjs';

test('current competitor capability supersedes an unmeasured historical snapshot', () => {
  const cases = [{ id: 'status-only', lanes: [{
    role: 'trueform', status: 'adapter-missing', reason: 'Old snapshot',
  }] }];
  assert.equal(coverageText(cases, 'trueform', {
    status: 'not-equivalent', reason: 'The current native probe failed its contract.',
  }), '`not-equivalent` — The current native probe failed its contract.');
});

test('measured lanes remain evidence-driven despite a registry fallback', () => {
  const cases = [{ id: 'measured', lanes: [{
    role: 'trueform', status: 'measured-valid', reason: 'Validated native output',
  }] }];
  assert.equal(coverageText(cases, 'trueform', {
    status: 'not-equivalent', reason: 'Other domains are not matched.',
  }), '1 validated case/run lanes');
});
