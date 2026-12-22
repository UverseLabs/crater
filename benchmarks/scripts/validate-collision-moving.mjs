// Validates both complete native CQT1 outputs against the frozen independent
// f64 face-pair oracle. It does not certify a two-order timing campaign.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import {
  collisionOraclePairs, decodeCollisionFixture, decodeCollisionTrace, sha256,
} from './collision-workloads.mjs';

const meshlibRevision = '9009f67556f9d24ef9747a9292d1a0383b54bd03';

export function movingManifest(sheet) {
  return JSON.parse(fs.readFileSync(new URL(sheet ? '../collision-sheet-workload-v1.json' :
    '../collision-moving-workload-v1.json', import.meta.url)));
}

export function validateCollisionMoving(input, entries, manifest) {
  assert.equal(sha256(input), manifest.input_sha256);
  assert.equal(input.length, manifest.input_bytes);
  const fixture = decodeCollisionFixture(input);
  const schema = manifest.operand_a_faces === 80 ? 'photonmesh-collision-moving-2' :
    'photonmesh-collision-moving-cube-1';
  const expected = fixture.poses.map((_, index) => collisionOraclePairs(fixture, index));
  const results = [];
  for (const { report, trace } of entries) {
    assert.equal(report.schema, schema);
    assert.ok(['photonmesh', 'meshlib'].includes(report.library));
    assert.equal(report.feature, 'collision.triangle-mesh');
    assert.equal(report.case, manifest.case);
    assert.equal(report.input_format, manifest.input_format);
    assert.equal(report.output_format, manifest.output_format);
    assert.equal(report.input_sha256, manifest.input_sha256);
    assert.equal(report.trace_sha256, sha256(trace));
    assert.equal(report.trace_sha256, manifest.oracle_sha256);
    assert.equal(report.poses, 10_021);
    assert.equal(report.warmup, 20);
    assert.equal(report.samples, 10_000);
    assert.equal(report.outputs_checked, 10_021);
    assert.equal(report.exact_result_cache_hits, 0);
    assert.ok(Number.isFinite(report.one_shot_ms) && report.one_shot_ms >= 0);
    assert.ok(Number.isFinite(report.preparation_ms) && report.preparation_ms >= 0);
    assert.equal(report.warm_ms.length, 10_000);
    assert.ok(report.warm_ms.every(ms => Number.isFinite(ms) && ms >= 0));
    if (report.library === 'meshlib') {
      assert.equal(report.meshlib_revision, meshlibRevision);
      assert.equal(report.build_configuration, 'Release');
    } else {
      assert.ok(/^[a-f0-9]{40}-(clean|dirty)$/.test(report.source_state));
      assert.ok(['correctness', 'release', 'bench'].includes(report.build_profile));
    }
    const records = decodeCollisionTrace(trace, fixture);
    for (const [index, pairs] of records.entries()) {
      assert.deepEqual(pairs, expected[index], `${report.library} pose ${index}`);
    }
    results.push({ library: report.library, source_state: report.source_state ??
      report.adapter_revision, trace_sha256: report.trace_sha256,
      validated_records: records.length });
  }
  assert.deepEqual(results.map(result => result.library).sort(), ['meshlib', 'photonmesh']);
  return { schema: 'photonmesh-collision-moving-validation-1',
    evidence_status: 'all-records-oracle-matched-not-two-order-campaign',
    input_sha256: manifest.input_sha256, results };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  const sheet = args.at(-1) === '--sheet';
  if (sheet) args.pop();
  const [inputPath, photonReportPath, photonTracePath, meshlibReportPath,
    meshlibTracePath, ...extra] = args;
  assert.ok(meshlibTracePath && extra.length === 0,
    'usage: node validate-collision-moving.mjs INPUT.cqp PHOTON.json PHOTON.cqt MESHLIB.json MESHLIB.cqt [--sheet]');
  const manifest = movingManifest(sheet);
  const entries = [
    { report: JSON.parse(fs.readFileSync(photonReportPath)), trace: fs.readFileSync(photonTracePath) },
    { report: JSON.parse(fs.readFileSync(meshlibReportPath)), trace: fs.readFileSync(meshlibTracePath) },
  ];
  console.log(JSON.stringify(validateCollisionMoving(fs.readFileSync(inputPath), entries,
    manifest)));
}
