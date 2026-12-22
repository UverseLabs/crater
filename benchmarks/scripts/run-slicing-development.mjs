#!/usr/bin/env node
// Serialized two-order development screen; not a publishable matrix campaign.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { distribution } from './feature-matrix-statistics.mjs';
import { expectedSection, validateSection } from './probe-slicing-compatibility.mjs';

const [fixtureArg, photonArg, meshlibArg, outputArg] = process.argv.slice(2);
assert.ok(fixtureArg && photonArg && meshlibArg && outputArg,
  'usage: node run-slicing-development.mjs FIXTURE_DIR PHOTON_EXE MESHLIB_EXE OUTPUT_DIR');
const fixtureDir = resolve(fixtureArg), output = resolve(outputArg);
assert.ok(!existsSync(output), 'refusing to overwrite development evidence');
const executables = { photonmesh: resolve(photonArg), meshlib: resolve(meshlibArg) };
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const binaryHashes = Object.fromEntries(Object.entries(executables).map(([name, file]) =>
  [name, hash(readFileSync(file))]));
mkdirSync(output, { recursive: true });
const entries = [];
for (const [name, fixture] of [
  ['cube-grid-8', 'cube-grid-8.sfp'],
  ['sphere-deformed-24x12', 'sphere-deformed-24x12.sfp'],
]) {
  const fixturePath = join(fixtureDir, fixture);
  const expected = expectedSection(fixturePath);
  for (const [round, order] of [
    [0, ['meshlib', 'photonmesh']],
    [1, ['photonmesh', 'meshlib']],
  ]) {
    for (const library of order) {
      const run = spawnSync(executables[library], [fixturePath, '10000'],
        { encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 });
      assert.equal(run.status, 0, `${name}/r${round}/${library}: ${run.stderr}`);
      const report = JSON.parse(run.stdout);
      assert.equal(report.warm_ms.length, 10_000);
      assert.ok(report.warm_ms.every(ms => Number.isFinite(ms) && ms > 0));
      const audit = validateSection(report, expected, library);
      const warm = distribution(report.warm_ms);
      const entry = { name, round, library, fixture_sha256: hash(readFileSync(fixturePath)),
        executable_sha256: binaryHashes[library], one_shot_ms: report.one_shot_ms,
        warm, audit, warm_ms: report.warm_ms };
      entries.push(entry);
      process.stdout.write(`${name} r${round} ${library}: ${JSON.stringify({
        one_shot_ms: entry.one_shot_ms, median_ms: warm.median, p95_ms: warm.p95,
        p99_ms: warm.p99, maximum_error: audit.maximum_error })}\n`);
    }
  }
}
writeFileSync(join(output, 'report.json'), `${JSON.stringify({
  schema: 'photonmesh-slicing-development-1', evidence_status: 'development-not-certified',
  samples_per_lane: 10_000, serialized: true, benchmark_processes: 1,
  binary_sha256: binaryHashes, entries,
}, null, 2)}\n`, { flag: 'wx' });
