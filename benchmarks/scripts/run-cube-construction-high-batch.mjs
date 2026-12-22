#!/usr/bin/env node

// Serialized high-batch timing screen for the sub-20ns cube constructor pair.
// Producing a raw screen does not by itself certify a feature-matrix row.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkCase } from './check-cube-probes.mjs';
import { verifyCubeOutputTraces } from './cube-output-trace.mjs';

const argv = process.argv.slice(2);
assert.ok(argv.length === 4 || (argv.length === 6 && argv[4] === '--output'),
  'usage: run-cube-construction-high-batch.mjs SAMPLES ROUNDS PHOTON TRUEFORM [--output FILE]');
const [samplesText, roundsText, photonArgument, trueformArgument] = argv;
const samples = Number(samplesText);
const rounds = Number(roundsText);
assert.ok(Number.isInteger(samples) && samples >= 11 && samples <= 10_000);
assert.ok(rounds === 1 || rounds === 4);
const outputPath = argv.length === 6 ? resolve(argv[5]) : null;
const executables = [resolve(photonArgument), resolve(trueformArgument)];
const libraries = ['photonmesh', 'trueform'];
const revision = process.env.PHOTONMESH_SOURCE_REVISION;
assert.match(revision ?? '', /^[0-9a-f]{40}$/);
const trueformRevision = '2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143';
const revisions = [revision, trueformRevision];
const scriptDirectory = dirname(fileURLToPath(import.meta.url));
const repository = resolve(scriptDirectory, '../..');
const manifestBytes = readFileSync(resolve(scriptDirectory, '../cube-construction-high-batch-v1.json'));
const manifest = JSON.parse(manifestBytes);
assert.equal(manifest.schema, 'photonmesh-cube-construction-high-batch-1');
assert.deepEqual(manifest.libraries, libraries);
assert.deepEqual(manifest.edge_lengths, [0.5, 1, 2]);
assert.equal(manifest.fresh_meshes_per_tick, 4096);
assert.equal(manifest.warmup_ticks, 20);
assert.equal(manifest.measured_ticks, 10_000);
const git = (...arguments_) => execFileSync('git', arguments_, {
  cwd: repository, encoding: 'utf8', maxBuffer: 1024 * 1024,
}).trim();
const sourceCommit = git('rev-parse', 'HEAD');
const trackedSourceClean = git('status', '--porcelain', '--untracked-files=no') === '';
if (outputPath) {
  assert.equal(samples, manifest.measured_ticks);
  assert.equal(rounds, manifest.round_orders.length);
  assert.equal(sourceCommit, revision);
  assert.equal(trackedSourceClean, true, 'output report requires clean tracked source');
}
const sha256Bytes = (bytes) => createHash('sha256').update(bytes).digest('hex');
const sha256File = (path) => sha256Bytes(readFileSync(path));
const binarySha256 = Object.fromEntries(executables.map((path, index) =>
  [libraries[index], sha256File(path)]));
const trueformCache = readFileSync(resolve(dirname(dirname(executables[1])), 'CMakeCache.txt'), 'utf8');
const cacheValue = (key) => {
  const line = trueformCache.split(/\r?\n/).find((entry) => entry.startsWith(`${key}:`));
  assert.ok(line, `Trueform CMake cache missing ${key}`);
  return line.slice(line.indexOf('=') + 1);
};
assert.equal(cacheValue('TRUEFORM_REVISION'), trueformRevision);
const trueformSource = cacheValue('TRUEFORM_SOURCE_DIR');
const trueformGit = (...arguments_) => execFileSync('git', ['-C', trueformSource, ...arguments_],
  { encoding: 'utf8' }).trim();
assert.equal(trueformGit('rev-parse', 'HEAD'), trueformRevision);
if (outputPath) assert.equal(trueformGit('status', '--porcelain', '--untracked-files=no'), '',
  'output report requires clean Trueform source');
const startedAtUtc = new Date().toISOString();

const capability = executables.map((executable, index) => {
  const probe = JSON.parse(execFileSync(executable, index === 0 ? [revision] : [], {
    encoding: 'utf8', maxBuffer: 1024 * 1024,
  }));
  assert.equal(probe.schema, 'photonmesh-cube-capability-1');
  assert.equal(probe.library, libraries[index]);
  assert.equal(probe.revision, revisions[index]);
  assert.equal(probe.cases.length, 3);
  for (const [caseIndex, size] of manifest.edge_lengths.entries())
    checkCase(probe.cases[caseIndex], size);
  return probe;
});
const raw = [];
for (const size of manifest.edge_lengths) {
  for (let round = 0; round < rounds; round++) {
    for (const library of manifest.round_orders[round]) {
      const index = libraries.indexOf(library);
      const invocation = ['--bench-batch', samplesText, String(size), '4096'];
      if (index === 0) invocation.push(revision);
      const run = JSON.parse(execFileSync(executables[index], invocation, {
        encoding: 'utf8', maxBuffer: 8 * 1024 * 1024,
      }));
      assert.equal(run.schema, 'photonmesh-cube-construction-screen-1');
      assert.equal(run.library, library);
      assert.equal(run.revision, revisions[index]);
      assert.equal(run.timed_scope, 'fresh-native-cpu-indexed-mesh-construction-batch4096-v1');
      assert.equal(run.samples, samples);
      assert.equal(run.warmup, 20);
      assert.equal(run.operations_per_tick, 4096);
      assert.equal(run.cases.length, 1);
      const single = run.cases[0];
      assert.equal(single.size, size);
      assert.equal(single.outputs_checked, 1 + (samples + 20) * 4096);
      assert.equal(single.warm_ms.length, samples);
      assert.ok([single.one_shot_ms, ...single.warm_ms].every((value) =>
        Number.isFinite(value) && value > 0));
      verifyCubeOutputTraces(single, capability[index].cases.find((entry) => entry.size === size),
        samples, 20, 4096);
      raw.push({ round, ...run });
      process.stderr.write(`${size} round ${round + 1}/${rounds} ${library}: ${samples} checked\n`);
    }
  }
}
assert.deepEqual(Object.fromEntries(executables.map((path, index) => [libraries[index], sha256File(path)])),
  binarySha256, 'executable changed during timing');
if (outputPath) {
  assert.equal(git('status', '--porcelain', '--untracked-files=no'), '',
    'tracked source changed during timing');
  assert.equal(trueformGit('status', '--porcelain', '--untracked-files=no'), '',
    'Trueform source changed during timing');
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.ceil(sorted.length * fraction) - 1];
}
const rows = manifest.edge_lengths.flatMap((size) => libraries.map((library) => {
  const runs = raw.filter((run) => run.library === library && run.cases[0].size === size);
  assert.equal(runs.length, rounds);
  const warm = runs.flatMap((run) => run.cases[0].warm_ms);
  return { size, library, one_shot_median_ms: percentile(runs.map((run) => run.cases[0].one_shot_ms), 0.5),
    median_ms: percentile(warm, 0.5), p95_ms: percentile(warm, 0.95),
    p99_ms: percentile(warm, 0.99) };
}));
const pairedRoundRows = manifest.edge_lengths.flatMap((size) =>
  Array.from({ length: rounds }, (_, round) => {
    const pair = Object.fromEntries(libraries.map((library) => {
      const run = raw.find((entry) => entry.round === round &&
        entry.library === library && entry.cases[0].size === size);
      assert.ok(run);
      const warm = run.cases[0].warm_ms;
      return [library, {
        median_ms: percentile(warm, 0.5),
        p95_ms: percentile(warm, 0.95),
        p99_ms: percentile(warm, 0.99),
      }];
    }));
    return { size, round, photonmesh: pair.photonmesh, trueform: pair.trueform,
      speedup: Object.fromEntries(['median_ms', 'p95_ms', 'p99_ms'].map((key) =>
        [key, pair.trueform[key] / pair.photonmesh[key]])) };
  }));
const report = {
  schema: 'photonmesh-cube-construction-high-batch-screen-1',
  evidence_status: 'development-not-certified', samples_per_run: samples, rounds,
  provenance: { source_commit: sourceCommit, tracked_source_clean: trackedSourceClean,
    trueform_revision: trueformRevision, trueform_source_clean:
      trueformGit('status', '--porcelain', '--untracked-files=no') === '',
    workload_manifest_sha256: sha256Bytes(manifestBytes), binary_sha256: binarySha256,
    trueform_cmake_cache_sha256: sha256Bytes(Buffer.from(trueformCache)),
    started_at_utc: startedAtUtc, finished_at_utc: new Date().toISOString(),
    machine: { os: `${os.type()} ${os.release()}`, architecture: os.arch(),
      cpu_model: os.cpus()[0]?.model ?? 'unknown', logical_cores: os.cpus().length },
    serialized: true, benchmark_processes: 1, benchmark_agents: 1,
    outlier_removal: 'none', exact_result_cache_allowed: false },
  capability, rows, paired_round_rows: pairedRoundRows, raw,
};
if (outputPath) writeFileSync(outputPath, `${JSON.stringify(report)}\n`, { flag: 'wx' });
console.log('size | pooled marginal median / p95 / p99 speedup (descriptive, not a paired win)');
for (const size of manifest.edge_lengths) {
  const photon = rows.find((row) => row.size === size && row.library === 'photonmesh');
  const trueform = rows.find((row) => row.size === size && row.library === 'trueform');
  console.log(`${size} | ${['median_ms', 'p95_ms', 'p99_ms'].map((key) =>
    `${(trueform[key] / photon[key]).toFixed(2)}x`).join(' / ')}`);
}
console.log('size round | paired within-round median / p95 / p99 speedup (baseline/candidate)');
for (const row of pairedRoundRows)
  console.log(`${row.size} ${row.round + 1} | ${['median_ms', 'p95_ms', 'p99_ms']
    .map((key) => `${row.speedup[key].toFixed(2)}x`).join(' / ')}`);
