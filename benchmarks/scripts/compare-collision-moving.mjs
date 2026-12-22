// Serialized A/B then B/A native moving-collision campaign. A completed
// campaign is a narrow case measurement, not whole-feature parity.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { encodeCollisionFixture, frozenCollisionFixture, frozenSheetCollisionFixture,
  sha256 } from './collision-workloads.mjs';
import { movingManifest, validateCollisionMoving } from './validate-collision-moving.mjs';

function run(program, inputPath, tracePath, pairOnly) {
  const args = [inputPath, tracePath];
  if (pairOnly) args.push('--pairs-only');
  const result = spawnSync(program, args, {
    encoding: 'utf8', maxBuffer: 16 * 1024 * 1024, windowsHide: true,
  });
  assert.equal(result.error, undefined, `${program}: ${result.error}`);
  assert.equal(result.status, 0, `${program}: ${result.stderr}`);
  return JSON.parse(result.stdout);
}

function statistics(values) {
  assert.equal(values.length, 10_000);
  const sorted = values.toSorted((a, b) => a - b);
  const midpoint = (sorted[4999] + sorted[5000]) / 2;
  const absolute = values.map(value => Math.abs(value - midpoint)).sort((a, b) => a - b);
  return { median_ms: midpoint, p95_ms: sorted[9499], p99_ms: sorted[9899],
    mad_ms: (absolute[4999] + absolute[5000]) / 2 };
}

export function compareCollisionMoving(outputDir, photonProgram, meshlibProgram,
  pairOnly = false, sheet = false) {
  const repository = fileURLToPath(new URL('../..', import.meta.url));
  const head = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: repository,
    encoding: 'utf8', windowsHide: true });
  assert.equal(head.status, 0, head.stderr);
  const sourceCommit = head.stdout.trim();
  const sourceStatus = spawnSync('git', ['status', '--porcelain', '--untracked-files=all', '--',
    'Cargo.toml', 'Cargo.lock', 'crates', 'benchmarks/COLLISION_COMPARISON_CONTRACT.md',
    'benchmarks/collision-moving-workload-v1.json', 'benchmarks/scripts/collision-workloads.mjs',
    'benchmarks/collision-sheet-workload-v1.json',
    'benchmarks/scripts/collision-workloads.test.mjs',
    'benchmarks/scripts/validate-collision-moving.mjs',
    'benchmarks/scripts/compare-collision-moving.mjs',
    'benchmarks/adapters/meshlib-nonboolean'],
  { cwd: repository, encoding: 'utf8', windowsHide: true });
  assert.equal(sourceStatus.status, 0, sourceStatus.stderr);
  assert.equal(sourceStatus.stdout.trim(), '', 'benchmark source worktree must be clean');
  const manifest = movingManifest(sheet);
  const input = encodeCollisionFixture(sheet ? frozenSheetCollisionFixture() :
    frozenCollisionFixture());
  assert.equal(sha256(input), manifest.input_sha256);
  fs.mkdirSync(outputDir);
  const inputPath = path.resolve(outputDir, 'input.cqp');
  fs.writeFileSync(inputPath, input, { flag: 'wx' });
  const binaries = { photonmesh: sha256(fs.readFileSync(photonProgram)),
    meshlib: sha256(fs.readFileSync(meshlibProgram)) };
  const output = [];
  for (const [order, libraries] of [['ab', ['photonmesh', 'meshlib']],
    ['ba', ['meshlib', 'photonmesh']]]) {
    const entries = [];
    for (const library of libraries) {
      const tracePath = path.resolve(outputDir, `${order}-${library}.cqt`);
      const program = library === 'photonmesh' ? photonProgram : meshlibProgram;
      const report = run(program, inputPath, tracePath,
        library === 'photonmesh' && pairOnly);
      const trace = fs.readFileSync(tracePath);
      fs.writeFileSync(path.resolve(outputDir, `${order}-${library}.json`),
        JSON.stringify(report), { flag: 'wx' });
      entries.push({ report, trace });
    }
    const validation = validateCollisionMoving(input, entries, manifest);
    assert.equal(validation.results.length, 2);
    for (const { report } of entries) {
      if (report.library === 'photonmesh') {
        assert.equal(report.source_state, `${sourceCommit}-clean`);
        assert.equal(report.build_profile, 'release');
        assert.equal(report.query_variant, pairOnly ? 'pairs-only' : 'rich-contacts');
      } else {
        assert.equal(report.adapter_revision, sourceCommit);
        assert.equal(report.build_configuration, 'Release');
      }
    }
    output.push({ order, validation, measurements: entries.map(({ report }) => ({
      library: report.library, one_shot_ms: report.one_shot_ms,
      preparation_ms: report.preparation_ms, ...statistics(report.warm_ms),
    })) });
  }
  const campaign = {
    schema: 'photonmesh-collision-moving-campaign-1',
    evidence_status: 'narrow-case-all-outputs-validated-two-order-native-run',
    caveat: pairOnly
      ? 'Both timed queries emit complete source face pairs; this narrow case does not establish whole-feature parity.'
      : 'MeshLib emits face pairs; PhotonMesh constructs rich contact geometry inside its timer.',
    feature: 'collision.triangle-mesh', case: manifest.case,
    photonmesh_query_variant: pairOnly ? 'pairs-only' : 'rich-contacts',
    source_commit: sourceCommit,
    input_sha256: manifest.input_sha256, oracle_sha256: manifest.oracle_sha256,
    binary_sha256: binaries, orders: output,
  };
  fs.writeFileSync(path.resolve(outputDir, 'campaign.json'), JSON.stringify(campaign, null, 2),
    { flag: 'wx' });
  return campaign;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [outputDir, photonProgram, meshlibProgram, ...extra] = process.argv.slice(2);
  assert.ok(outputDir && photonProgram && meshlibProgram &&
    extra.every(arg => ['--pairs-only', '--sheet'].includes(arg)) &&
    new Set(extra).size === extra.length,
  'usage: node compare-collision-moving.mjs NEW_OUTPUT_DIR PHOTON_EXE MESHLIB_EXE [--pairs-only] [--sheet]');
  console.log(JSON.stringify(compareCollisionMoving(outputDir,
    path.resolve(photonProgram), path.resolve(meshlibProgram),
    extra.includes('--pairs-only'), extra.includes('--sheet'))));
}
