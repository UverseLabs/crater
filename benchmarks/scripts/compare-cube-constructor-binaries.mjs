#!/usr/bin/env node

// Development-only, serialized A/B/competitor screen. It never certifies a
// feature-matrix row: the candidate binary may come from uncommitted source.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { checkCase } from './check-cube-probes.mjs';
import { verifyCubeOutputTraces } from './cube-output-trace.mjs';

const [samplesText, oldArgument, newArgument, trueformArgument] = process.argv.slice(2);
assert.ok(samplesText && oldArgument && newArgument && trueformArgument &&
  process.argv.length === 6,
'usage: compare-cube-constructor-binaries.mjs SAMPLES OLD_PHOTON NEW_PHOTON TRUEFORM');
const samples = Number(samplesText);
assert.ok(Number.isInteger(samples) && samples >= 11 && samples <= 10_000);
const sourceRevision = process.env.PHOTONMESH_SOURCE_REVISION;
assert.match(sourceRevision ?? '', /^[0-9a-f]{40}$/);
const executables = {
  old: resolve(oldArgument),
  new: resolve(newArgument),
  trueform: resolve(trueformArgument),
};
const hashes = Object.fromEntries(Object.entries(executables).map(([name, path]) =>
  [name, createHash('sha256').update(readFileSync(path)).digest('hex')]));
assert.notEqual(hashes.old, hashes.new, 'A/B binaries must differ');
const labels = ['old', 'new', 'trueform'];
const orders = [labels, ['new', 'trueform', 'old'], ['trueform', 'old', 'new']];
const capabilities = Object.fromEntries(labels.map((label) => {
  const args = label === 'trueform' ? [] : [sourceRevision];
  const result = JSON.parse(execFileSync(executables[label], args, { encoding: 'utf8' }));
  assert.equal(result.schema, 'photonmesh-cube-capability-1');
  assert.equal(result.library, label === 'trueform' ? 'trueform' : 'photonmesh');
  assert.deepEqual(result.cases.map((entry) => entry.size), [0.5, 1, 2]);
  for (const entry of result.cases) checkCase(entry, entry.size);
  return [label, result];
}));

const percentile = (values, proportion) => {
  const sorted = [...values].sort((left, right) => left - right);
  return sorted[Math.ceil(sorted.length * proportion) - 1];
};
console.log(`development only; ${samples} measured ticks/run, 4096 fresh outputs/tick; SHA256 ${JSON.stringify(hashes)}`);
for (const size of [0.5, 1, 2]) {
  for (const [round, order] of orders.entries()) {
    const rows = {};
    for (const label of order) {
      const args = ['--bench-batch', samplesText, String(size), '4096'];
      if (label !== 'trueform') args.push(sourceRevision);
      const run = JSON.parse(execFileSync(executables[label], args,
        { encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 }));
      assert.equal(run.schema, 'photonmesh-cube-construction-screen-1');
      assert.equal(run.library, label === 'trueform' ? 'trueform' : 'photonmesh');
      assert.equal(run.timed_scope, 'fresh-native-cpu-indexed-mesh-construction-batch4096-v1');
      assert.equal(run.samples, samples);
      assert.equal(run.operations_per_tick, 4096);
      assert.equal(run.cases.length, 1);
      const timed = run.cases[0];
      assert.equal(timed.size, size);
      verifyCubeOutputTraces(timed,
        capabilities[label].cases.find((entry) => entry.size === size),
        samples, 20, 4096);
      rows[label] = {
        median: percentile(timed.warm_ms, 0.5),
        p95: percentile(timed.warm_ms, 0.95),
        p99: percentile(timed.warm_ms, 0.99),
      };
      process.stderr.write(`${size} round ${round + 1} ${label}: geometry/traces checked\n`);
    }
    const ratio = (baseline, candidate) => ['median', 'p95', 'p99']
      .map((key) => `${(rows[baseline][key] / rows[candidate][key]).toFixed(2)}x`).join(' / ');
    console.log(`edge ${size} round ${round + 1}: new/old ${ratio('old', 'new')}; new/Trueform ${ratio('trueform', 'new')}`);
  }
}
for (const [label, path] of Object.entries(executables))
  assert.equal(createHash('sha256').update(readFileSync(path)).digest('hex'), hashes[label],
    `${label} executable changed during trial`);
