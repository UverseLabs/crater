#!/usr/bin/env node
// Serialized two-order, fresh-call CPU edge-geodesic screen. Dirty-source runs
// and this development schema must not be promoted into the feature matrix.
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { validateGeodesicTrace } from './validate-geodesic-screen.mjs';

if (process.argv.length !== 7) {
  throw new Error('usage: node run-geodesic-development.mjs OUTPUT_DIR SAMPLES FIXTURE_DIR PHOTON_EXE MESHLIB_EXE');
}
const [, , outputArgument, samplesArgument, fixtureArgument, photonArgument, meshlibArgument] = process.argv;
const outputDir = resolve(outputArgument);
const fixtureDir = resolve(fixtureArgument);
const samples = Number(samplesArgument);
if (!Number.isInteger(samples) || samples < 1 || samples > 10_000) {
  throw new Error('samples must be 1..10000');
}
const executable = { photonmesh: resolve(photonArgument), meshlib: resolve(meshlibArgument) };
const fixtures = [
  { name: 'cube-grid-8', source: 0, target: 161,
    sha256: '28ebeacb95671c63985001bf6c6a081313f5f22f966af7dcaaf4403a00da598e' },
  { name: 'sheet-grid-8', source: 0, target: 80,
    sha256: '05d1b7e417aa9936132e797fbf8271b017b6cf1422fd0693207d303c3ebabbe1' },
  { name: 'sphere-deformed-24x12', source: 0, target: 243,
    sha256: '973983d4ed87baee14371a66ad5cd6018f3e0e56d5466f8195440f86de0d4c54' },
  { name: 'nonmanifold', source: 2, target: 4,
    sha256: '43256e18985d7340f26322703f6934bc1e6b5eb269b5de65b98d6804e28f82d0' },
];
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

function execute(program, args) {
  const result = spawnSync(program, args, { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, windowsHide: true });
  if (result.error || result.status !== 0) {
    throw new Error(`${program} failed (${result.status}): ${result.error ?? result.stderr}`);
  }
  return result.stdout;
}

function distribution(values) {
  if (!Array.isArray(values) || values.length !== samples ||
      values.some(value => !Number.isFinite(value) || value < 0)) {
    throw new Error('invalid or incomplete warm timing array');
  }
  const sorted = [...values].sort((left, right) => left - right);
  const rank = fraction => sorted[Math.ceil(fraction * sorted.length) - 1];
  const median = rank(0.5);
  const deviations = values.map(value => Math.abs(value - median)).sort((left, right) => left - right);
  return { median, p95: rank(0.95), p99: rank(0.99),
    mad: deviations[Math.ceil(0.5 * deviations.length) - 1] };
}

const changes = execute('git', ['status', '--porcelain', '--untracked-files=normal'])
  .split(/\r?\n/).filter(Boolean)
  .filter(line => !line.slice(3).replaceAll('\\', '/').startsWith('.local/'));
const summary = {
  schema: 'photonmesh-geodesic-development-campaign-1',
  evidence_status: 'development-not-certified',
  contract: 'fresh CPU mesh construction plus one source-to-target shortest indexed-edge path',
  caveat: 'PhotonMesh computes a full source distance field internally; MeshLib targets one vertex.',
  source_state: `${execute('git', ['rev-parse', 'HEAD']).trim()}-${changes.length ? 'dirty' : 'clean'}`,
  samples, warmups: 20,
  binary_sha256: Object.fromEntries(Object.entries(executable).map(([name, path]) => [name, hash(readFileSync(path))])),
  rows: [],
};

await mkdir(outputDir);
for (const fixture of fixtures) {
  const input = join(fixtureDir, `${fixture.name}.sfp`);
  const inputBytes = readFileSync(input);
  if (hash(inputBytes) !== fixture.sha256) throw new Error(`${fixture.name}: frozen input mismatch`);
  for (const [round, order] of [[0, ['meshlib', 'photonmesh']], [1, ['photonmesh', 'meshlib']]]) {
    const results = {};
    for (const library of order) {
      const trace = join(outputDir, `r${round}-${library}-${fixture.name}.gft`);
      const stem = `r${round}-${library}-${fixture.name}`;
      const reportBytes = execute(executable[library],
        [input, String(samples), String(fixture.source), String(fixture.target), trace]);
      const report = JSON.parse(reportBytes);
      const audit = validateGeodesicTrace(inputBytes, readFileSync(trace),
        fixture.source, fixture.target, samples);
      if (report.evidence_status !== 'development-not-certified' ||
          report.library !== library || report.samples !== samples ||
          (library === 'photonmesh' && report.input_sha256 !== fixture.sha256) ||
          report.source_vertices !== audit.source_vertices ||
          report.source_faces !== audit.source_faces ||
          report.source !== fixture.source || report.target !== fixture.target) {
        throw new Error(`${fixture.name}/${library}: producer metadata mismatch`);
      }
      await writeFile(join(outputDir, `${stem}.json`), reportBytes, { flag: 'wx' });
      await writeFile(join(outputDir, `${stem}-audit.json`), `${JSON.stringify(audit, null, 2)}\n`,
        { flag: 'wx' });
      results[library] = {
        one_shot_ms: report.one_shot_ms,
        ...distribution(report.warm_ms),
        trace_sha256: audit.trace_sha256,
        unique_outputs: audit.unique_outputs,
        max_shortest_path_error: audit.max_shortest_path_error,
        max_recorded_length_error: audit.max_recorded_length_error,
        revision: report.revision ?? null,
      };
      process.stdout.write(`${fixture.name} round ${round} ${library}: audited ${audit.records} paths\n`);
    }
    summary.rows.push({ fixture: fixture.name, source: fixture.source, target: fixture.target,
      input_sha256: fixture.sha256, round, order, photonmesh: results.photonmesh,
      meshlib: results.meshlib,
      photonmesh_vs_meshlib: {
        one_shot: results.meshlib.one_shot_ms / results.photonmesh.one_shot_ms,
        median: results.meshlib.median / results.photonmesh.median,
        p95: results.meshlib.p95 / results.photonmesh.p95,
        p99: results.meshlib.p99 / results.photonmesh.p99,
      },
    });
  }
}
await writeFile(join(outputDir, 'development.json'), `${JSON.stringify(summary, null, 2)}\n`);
process.stdout.write(`${JSON.stringify(summary)}\n`);
