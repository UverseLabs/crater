#!/usr/bin/env node

// Development-only old/new PCA A/B. Never publishes a competitor row.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { auditBoundsReport, fixtures, generateBoundsFixture, requireRichPcaObservation, sha256,
  validateBoundsTrace } from './oriented-bounds-workloads.mjs';

const [samplesText, directoryArgument, oldArgument, newArgument, mode] = process.argv.slice(2);
const geometryOnly = mode === '--geometry-only';
assert.ok(samplesText && directoryArgument && oldArgument && newArgument &&
  (process.argv.length === 6 || (process.argv.length === 7 && geometryOnly)),
'usage: compare-oriented-bounds-anchor.mjs SAMPLES NEW_RESULT_DIR OLD_BIN NEW_BIN [--geometry-only]');
const samples = Number(samplesText);
assert.ok(Number.isInteger(samples) && samples >= 11 && samples <= 10_000);
const directory = resolve(directoryArgument);
const programs = { old: resolve(oldArgument), new: resolve(newArgument) };
const hashes = Object.fromEntries(Object.entries(programs).map(([name, path]) =>
  [name, sha256(readFileSync(path))]));
assert.notEqual(hashes.old, hashes.new, 'old and new binaries must differ');
mkdirSync(directory);
const rank = (values, fraction) => [...values]
  .sort((left, right) => left - right)[Math.ceil(values.length * fraction) - 1];
const rows = [];
for (const fixture of Object.keys(fixtures)) {
  const input = `${directory}/${fixture}.obp`;
  const sourceBytes = generateBoundsFixture(fixture);
  writeFileSync(input, sourceBytes, { flag: 'wx' });
  for (const [round, order] of [['old', 'new'], ['new', 'old']].entries()) {
    const pair = {};
    for (const label of order) {
      const stem = `${directory}/r${round}-${label}-${fixture}`;
      const tracePath = `${stem}.obt`;
      const reportBytes = execFileSync(programs[label],
        [input, samplesText, tracePath, ...(geometryOnly ? ['--geometry-only'] : [])],
        { maxBuffer: 16 * 1024 * 1024 });
      writeFileSync(`${stem}.json`, reportBytes, { flag: 'wx' });
      const report = JSON.parse(reportBytes.toString('utf8'));
      const traceBytes = readFileSync(tracePath);
      auditBoundsReport({ report, reportBytes, sourceBytes, traceBytes, fixture, samples });
      validateBoundsTrace(sourceBytes, traceBytes);
      assert.equal(report.library, 'photonmesh');
      assert.equal(report.geometry_only, geometryOnly);
      if(!geometryOnly) requireRichPcaObservation(report);
      pair[label] = { report, traceBytes };
      process.stderr.write(`${fixture} round ${round + 1} ${label}: ${report.outputs_checked} outputs validated\n`);
    }
    assert.ok(pair.old.traceBytes.equals(pair.new.traceBytes),
      'the old/new A/B changed geometric trace bytes');
    const old = pair.old.report;
    const candidate = pair.new.report;
    const speedup = (field) => {
      const left = field === 'one_shot' ? old.one_shot_ms : rank(old.warm_ms, field);
      const right = field === 'one_shot' ? candidate.one_shot_ms
        : rank(candidate.warm_ms, field);
      return left / right;
    };
    const row = { fixture, round, one_shot_x: speedup('one_shot'),
      median_x: speedup(0.5), p95_x: speedup(0.95), p99_x: speedup(0.99),
      old_trace_sha256: old.trace_sha256, new_trace_sha256: candidate.trace_sha256 };
    rows.push(row);
    console.log(`${fixture} round ${round + 1}: old/new cold ${row.one_shot_x.toFixed(3)}x, ` +
      `median ${row.median_x.toFixed(3)}x, p95 ${row.p95_x.toFixed(3)}x, ` +
      `p99 ${row.p99_x.toFixed(3)}x`);
  }
}
for (const [label, path] of Object.entries(programs))
  assert.equal(sha256(readFileSync(path)), hashes[label], `${label} binary changed during trial`);
writeFileSync(`${directory}/development-summary.json`,
  `${JSON.stringify({ schema: 'photonmesh-oriented-bounds-anchor-ab-development-1',
    evidence_status: 'development-not-certified', geometry_only: geometryOnly,
    samples_per_run: samples, binary_sha256: hashes,
    order: [['old', 'new'], ['new', 'old']], rows }, null, 2)}\n`, { flag: 'wx' });
