#!/usr/bin/env node
// Serialized, two-order fresh CPU binary-PLY export comparison. Only closed,
// directed-manifold sources enter this campaign. No disk I/O is timed.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { validatePlyGeometry } from './validate-ply-interchange-probe.mjs';

assert.equal(process.argv.length, 7,
  'usage: run-ply-export-development.mjs OUTPUT_DIR SAMPLES FIXTURE_DIR PHOTON_EXE MESHLIB_EXE');
const [, , outputArgument, sampleArgument, fixtureArgument, photonArgument, meshlibArgument] = process.argv;
const outputDir = resolve(outputArgument);
const fixtureDir = resolve(fixtureArgument);
const samples = Number(sampleArgument);
assert.ok(Number.isInteger(samples) && samples >= 1 && samples <= 10_000);
const executable = { photonmesh: resolve(photonArgument), meshlib: resolve(meshlibArgument) };
const fixtures = [
  { name: 'cube-grid-8', sha256: '28ebeacb95671c63985001bf6c6a081313f5f22f966af7dcaaf4403a00da598e' },
  { name: 'sphere-deformed-24x12', sha256: '973983d4ed87baee14371a66ad5cd6018f3e0e56d5466f8195440f86de0d4c54' },
];
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

function execute(program, args) {
  const result = spawnSync(program, args, { encoding: 'utf8', windowsHide: true,
    maxBuffer: 8 * 1024 * 1024 });
  if (result.error || result.status !== 0) {
    throw new Error(`${program} failed (${result.status}): ${result.error ?? result.stderr}`);
  }
  return result.stdout;
}

function requireClosedOriented(source) {
  const vertices = source.readUInt32LE(4);
  const faces = source.readUInt32LE(8);
  assert.equal(source.length, 20 + 12 * (vertices + faces));
  const edges = new Map();
  for (let face = 0; face < faces; face++) {
    const offset = 20 + 12 * vertices + 12 * face;
    const triangle = [0, 1, 2].map(index => source.readUInt32LE(offset + 4 * index));
    for (const index of triangle) assert.ok(index < vertices);
    for (let corner = 0; corner < 3; corner++) {
      const from = triangle[corner];
      const to = triangle[(corner + 1) % 3];
      assert.notEqual(from, to);
      const key = `${Math.min(from, to)}:${Math.max(from, to)}`;
      const direction = from < to ? 1 : -1;
      const incidence = edges.get(key) ?? { count: 0, direction: 0 };
      incidence.count++;
      incidence.direction += direction;
      edges.set(key, incidence);
    }
  }
  for (const edge of edges.values()) {
    assert.equal(edge.count, 2, 'source has a boundary or non-manifold edge');
    assert.equal(edge.direction, 0, 'source has a directed-orientation defect');
  }
  return { vertices, faces, edges: edges.size, boundary_edges: 0,
    nonmanifold_edges: 0, orientation_conflicts: 0 };
}

function distribution(values) {
  assert.equal(values.length, samples);
  assert.ok(values.every(value => Number.isFinite(value) && value > 0));
  const sorted = [...values].sort((a, b) => a - b);
  const rank = fraction => sorted[Math.ceil(fraction * sorted.length) - 1];
  const median = rank(0.5);
  const deviations = values.map(value => Math.abs(value - median)).sort((a, b) => a - b);
  return { median, p95: rank(0.95), p99: rank(0.99),
    mad: deviations[Math.ceil(0.5 * deviations.length) - 1] };
}

const changes = execute('git', ['status', '--porcelain', '--untracked-files=normal'])
  .split(/\r?\n/).filter(Boolean)
  .filter(line => !line.slice(3).replaceAll('\\', '/').startsWith('.local/'));
const report = {
  schema: 'photonmesh-ply-export-development-campaign-1',
  evidence_status: changes.length ? 'development-dirty-source' : 'development-clean-source',
  contract: 'prepared CPU indexed geometry to fresh in-memory binary little-endian PLY bytes',
  excluded: 'input decode, mesh construction, file I/O, all non-position attributes, import',
  source_state: execute('git', ['rev-parse', 'HEAD']).trim(), samples, warmups: 20,
  binary_sha256: Object.fromEntries(Object.entries(executable).map(([library, path]) =>
    [library, hash(readFileSync(path))])),
  rows: [],
};

await mkdir(outputDir);
for (const fixture of fixtures) {
  const input = join(fixtureDir, `${fixture.name}.sfp`);
  const source = readFileSync(input);
  assert.equal(hash(source), fixture.sha256);
  const topology = requireClosedOriented(source);
  for (const [round, order] of [[0, ['meshlib', 'photonmesh']], [1, ['photonmesh', 'meshlib']]]) {
    const result = {};
    for (const library of order) {
      const stem = `r${round}-${library}-${fixture.name}`;
      const output = join(outputDir, `${stem}.ply`);
      const raw = execute(executable[library], [input, output, String(samples)]);
      const producer = JSON.parse(raw);
      const audit = validatePlyGeometry(source, readFileSync(output));
      assert.equal(producer.schema, 'photonmesh-ply-export-screen-1');
      assert.equal(producer.library, library);
      assert.equal(producer.vertices, topology.vertices);
      assert.equal(producer.triangles, topology.faces);
      assert.equal(producer.output_bytes, readFileSync(output).length);
      assert.equal(producer.samples, samples);
      assert.equal(producer.warmups, 20);
      assert.ok(Number.isFinite(producer.one_shot_ms) && producer.one_shot_ms > 0);
      await writeFile(join(outputDir, `${stem}.json`), raw, { flag: 'wx' });
      await writeFile(join(outputDir, `${stem}-audit.json`),
        `${JSON.stringify(audit, null, 2)}\n`, { flag: 'wx' });
      result[library] = { one_shot_ms: producer.one_shot_ms,
        ...distribution(producer.warm_ms), output_sha256: audit.output_sha256 };
      process.stdout.write(`${fixture.name} round ${round} ${library}: ${samples + 21} exports checked\n`);
    }
    report.rows.push({ fixture: fixture.name, round, order,
      input_sha256: fixture.sha256, topology, ...result,
      photonmesh_vs_meshlib: {
        one_shot: result.meshlib.one_shot_ms / result.photonmesh.one_shot_ms,
        median: result.meshlib.median / result.photonmesh.median,
        p95: result.meshlib.p95 / result.photonmesh.p95,
        p99: result.meshlib.p99 / result.photonmesh.p99,
      } });
  }
}
await writeFile(join(outputDir, 'development.json'), `${JSON.stringify(report, null, 2)}\n`,
  { flag: 'wx' });
process.stdout.write(`${JSON.stringify(report)}\n`);
