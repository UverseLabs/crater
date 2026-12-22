#!/usr/bin/env node

// Development timing screen. This is not a feature-matrix result fragment.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { verifyCubeOutputTraces } from './cube-output-trace.mjs';

const args = process.argv.slice(2);
assert.ok(args.length === 6 || args.length === 8,
  'usage: run-cube-construction-screen.mjs SAMPLES ROUNDS PHOTON TRUEFORM MESHLIB MANIFOLD [--output FILE]');
const [samplesText, roundsText, ...rest] = args;
const samples = Number(samplesText);
const rounds = Number(roundsText);
assert.ok(Number.isInteger(samples) && samples >= 11 && samples <= 10_000);
assert.ok(rounds === 1 || rounds === 4);
const executables = rest.slice(0, 4).map((path) => resolve(path));
const outputIndex = rest.indexOf('--output');
assert.ok((args.length === 6 && outputIndex === -1)
  || (args.length === 8 && outputIndex === 4 && rest[5]));
const outputPath = outputIndex === -1 ? null : resolve(rest[5]);
const revision = process.env.PHOTONMESH_SOURCE_REVISION;
assert.match(revision ?? '', /^[0-9a-f]{40}$/);
const libraries = ['photonmesh', 'trueform', 'meshlib', 'manifold'];
const expectedRevisions = [
  revision,
  '2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143',
  '9009f67556f9d24ef9747a9292d1a0383b54bd03',
  '0d9abcd72a95a7b3c0ee937e16b644ef4028d40f',
];
const scriptDirectory = dirname(fileURLToPath(import.meta.url));
const repository = resolve(scriptDirectory, '../..');
const workloadBytes = readFileSync(resolve(scriptDirectory, '../cube-construction-workloads-v1.json'));
const workload = JSON.parse(workloadBytes);
assert.equal(workload.schema, 'photonmesh-cube-construction-workloads-1');
assert.deepEqual(workload.edge_lengths, [0.5, 1, 2]);
assert.deepEqual(workload.libraries, libraries);
assert.equal(workload.warmup_ticks, 20);
assert.equal(workload.measured_ticks, 10_000);
assert.equal(workload.fresh_meshes_per_tick, 128);
const git = (...arguments_) => execFileSync('git', arguments_, {
  cwd: repository, encoding: 'utf8', maxBuffer: 1024 * 1024,
}).trim();
const sourceCommit = git('rev-parse', 'HEAD');
const trackedChanges = git('status', '--porcelain', '--untracked-files=no');
if (outputPath) {
  assert.equal(samples, workload.measured_ticks, 'output report requires the full workload');
  assert.equal(rounds, workload.round_orders.length, 'output report requires all order-balanced rounds');
  assert.equal(sourceCommit, revision, 'output report requires the current source commit');
  assert.equal(trackedChanges, '', 'output report requires clean tracked source');
}
const sha256File = (path) => createHash('sha256').update(readFileSync(path)).digest('hex');
const binarySha256 = Object.fromEntries(executables.map((path, index) => [libraries[index], sha256File(path)]));
const nativeStatePaths = {};
const nativeBuild = Object.fromEntries(libraries.slice(1).map((library, nativeIndex) => {
  const executable = executables[nativeIndex + 1];
  const cachePath = resolve(dirname(dirname(executable)), 'CMakeCache.txt');
  const cacheText = readFileSync(cachePath, 'utf8');
  const cacheValue = (key) => {
    const line = cacheText.split(/\r?\n/).find((entry) => entry.startsWith(`${key}:`));
    assert.ok(line, `${library} CMake cache is missing ${key}`);
    return line.slice(line.indexOf('=') + 1);
  };
  const sourcePath = library === 'trueform' ? cacheValue('TRUEFORM_SOURCE_DIR')
    : library === 'meshlib' ? resolve(cacheValue('MeshLib_DIR'), '../../../../source')
      : cacheValue('MANIFOLD_SOURCE_DIR');
  nativeStatePaths[library] = { sourcePath, cachePath };
  const sourceRevision = execFileSync('git', ['-C', sourcePath, 'rev-parse', 'HEAD'],
    { encoding: 'utf8' }).trim();
  const sourceClean = execFileSync('git', ['-C', sourcePath, 'status', '--porcelain', '--untracked-files=no'],
    { encoding: 'utf8' }).trim() === '';
  assert.equal(sourceRevision, expectedRevisions[nativeIndex + 1], `${library} source revision`);
  if (outputPath) assert.equal(sourceClean, true, `${library} tracked source must be clean`);
  if (library !== 'manifold')
    assert.equal(cacheValue(library === 'trueform' ? 'TRUEFORM_REVISION' : 'MESHLIB_REVISION'),
      sourceRevision, `${library} configured revision`);
  return [library, {
    source_revision: sourceRevision, tracked_source_clean: sourceClean,
    cmake_cache_sha256: sha256File(cachePath),
    cmake_generator: cacheValue('CMAKE_GENERATOR'),
    release_flags: cacheValue('CMAKE_CXX_FLAGS_RELEASE'),
  }];
}));
const startedAtUtc = new Date().toISOString();
const capabilityOutput = execFileSync(process.execPath, [
  resolve(scriptDirectory, 'check-cube-probes.mjs'), ...executables,
], { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
process.stderr.write(capabilityOutput);
const capability = executables.map((executable, index) => {
  const probeOutput = execFileSync(executable, index === 0 ? [revision] : [], {
    encoding: 'utf8', maxBuffer: 1024 * 1024,
  });
  const probe = JSON.parse(probeOutput);
  assert.equal(probe.library, libraries[index]);
  assert.equal(probe.revision, expectedRevisions[index]);
  return probe;
});

const order = [
  [0, 1, 2, 3],
  [1, 3, 0, 2],
  [2, 0, 3, 1],
  [3, 2, 1, 0],
];
assert.deepEqual(workload.round_orders, order.map((indices) => indices.map((index) => libraries[index])));
const sizes = ['0.5', '1', '2'];
const raw = [];
for (const size of sizes) {
  for (let round = 0; round < rounds; round++) {
    for (const libraryIndex of order[round]) {
      const invocation = ['--bench', samplesText, size];
      if (libraryIndex === 0) invocation.push(revision);
      const output = execFileSync(executables[libraryIndex], invocation, {
        encoding: 'utf8', maxBuffer: 16 * 1024 * 1024,
      });
      const screen = JSON.parse(output);
      assert.equal(screen.schema, 'photonmesh-cube-construction-screen-1');
      assert.equal(screen.library, libraries[libraryIndex]);
      assert.equal(screen.revision, expectedRevisions[libraryIndex]);
      assert.equal(screen.timed_scope, 'fresh-native-cpu-indexed-mesh-construction-batch128-v1');
      assert.equal(screen.samples, samples);
      assert.equal(screen.warmup, 20);
      assert.equal(screen.operations_per_tick, 128);
      assert.equal(screen.cases.length, 1);
      const single = screen.cases[0];
      assert.equal(single.size, Number(size));
      assert.equal(single.outputs_checked, 1 + (samples + 20) * 128);
      assert.equal(single.warm_ms.length, samples);
      assert.ok([single.one_shot_ms, ...single.warm_ms]
        .every((value) => typeof value === 'number' && Number.isFinite(value) && value > 0));
      const probeMesh = capability[libraryIndex].cases.find((entry) => entry.size === single.size);
      assert.ok(probeMesh);
      verifyCubeOutputTraces(single, probeMesh, samples, 20, 128);
      raw.push({ round, ...screen });
      process.stderr.write(`${size} round ${round + 1}/${rounds} ${screen.library}: ${samples} samples checked\n`);
    }
  }
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(sorted.length * fraction) - 1)];
}
const rows = [];
for (const size of sizes) {
  for (const library of libraries) {
    const runs = raw.filter((run) => run.library === library && run.cases[0].size === Number(size));
    assert.equal(runs.length, rounds);
    const warm = runs.flatMap((run) => run.cases[0].warm_ms);
    const oneShot = runs.map((run) => run.cases[0].one_shot_ms);
    rows.push({
      size: Number(size), library,
      one_shot_median_ms: percentile(oneShot, 0.5),
      median_ms: percentile(warm, 0.5),
      p95_ms: percentile(warm, 0.95),
      p99_ms: percentile(warm, 0.99),
    });
  }
}
const speedups = [];
for (const size of sizes) {
  const candidate = rows.find((row) => row.size === Number(size) && row.library === 'photonmesh');
  for (const baseline of rows.filter((row) => row.size === Number(size) && row.library !== 'photonmesh')) {
    speedups.push({
      size: Number(size), baseline: baseline.library,
      one_shot_x: baseline.one_shot_median_ms / candidate.one_shot_median_ms,
      median_x: baseline.median_ms / candidate.median_ms,
      p95_x: baseline.p95_ms / candidate.p95_ms,
      p99_x: baseline.p99_ms / candidate.p99_ms,
    });
  }
}
const report = {
  schema: 'photonmesh-cube-construction-development-screen-2',
  evidence_status: 'development-not-certified',
  samples_per_run: samples,
  rounds,
  provenance: {
    source_commit: sourceCommit,
    tracked_source_clean: trackedChanges === '',
    library_revisions: Object.fromEntries(libraries.map((library, index) => [library, expectedRevisions[index]])),
    binary_sha256: binarySha256,
    native_build: nativeBuild,
    workload_manifest_sha256: createHash('sha256').update(workloadBytes).digest('hex'),
    started_at_utc: startedAtUtc,
    finished_at_utc: new Date().toISOString(),
    machine: {
      os: `${os.type()} ${os.release()}`,
      architecture: os.arch(),
      cpu_model: os.cpus()[0]?.model ?? 'unknown',
      logical_cores: os.cpus().length,
      memory_bytes: os.totalmem(),
    },
    toolchain: {
      node: process.version,
      rustc: execFileSync('rustc', ['--version'], { encoding: 'utf8' }).trim(),
      cmake: execFileSync('cmake', ['--version'], { encoding: 'utf8' }).split('\n')[0].trim(),
    },
    serialized: true,
    benchmark_processes: 1,
    benchmark_agents: 1,
    outlier_removal: 'none',
    exact_result_cache_allowed: false,
    schedule: 'sizes 0.5/1/2; four fixed position-balanced library orders; one process at a time',
  },
  capability,
  note: 'All executions serialized; warm values are per-operation averages of 128 fresh CPU indexed mesh constructions per tick. They are not individual-call tails or feature-matrix rows.',
  rows, speedups, raw,
};
assert.deepEqual(Object.fromEntries(executables.map((path, index) => [libraries[index], sha256File(path)])),
  binarySha256, 'benchmark executable changed during the run');
if (outputPath) assert.equal(git('status', '--porcelain', '--untracked-files=no'), '',
  'tracked source changed during benchmark');
if (outputPath) for (const [library, { sourcePath, cachePath }] of Object.entries(nativeStatePaths)) {
  assert.equal(execFileSync('git', ['-C', sourcePath, 'rev-parse', 'HEAD'],
    { encoding: 'utf8' }).trim(), nativeBuild[library].source_revision,
  `${library} source revision changed during benchmark`);
  assert.equal(execFileSync('git', ['-C', sourcePath, 'status', '--porcelain', '--untracked-files=no'],
    { encoding: 'utf8' }).trim(), '', `${library} source changed during benchmark`);
  assert.equal(sha256File(cachePath), nativeBuild[library].cmake_cache_sha256,
    `${library} CMake cache changed during benchmark`);
}
if (outputPath) writeFileSync(outputPath, `${JSON.stringify(report)}\n`, { flag: 'wx' });
console.log('size | library | one-shot | median | p95 | p99 (ms)');
for (const row of rows) {
  console.log(`${row.size} | ${row.library} | ${row.one_shot_median_ms.toFixed(6)} | ${row.median_ms.toFixed(6)} | ${row.p95_ms.toFixed(6)} | ${row.p99_ms.toFixed(6)}`);
}
console.log('size | baseline | PhotonMesh speedup one-shot / median / p95 / p99');
for (const row of speedups) {
  console.log(`${row.size} | ${row.baseline} | ${row.one_shot_x.toFixed(2)}x / ${row.median_x.toFixed(2)}x / ${row.p95_x.toFixed(2)}x / ${row.p99_x.toFixed(2)}x`);
}
