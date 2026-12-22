import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { smoothingResultFragment } from './smoothing-result-fragment.mjs';
import { auditSmoothingSource } from './smoothing-source-binding.mjs';

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const commit = 'a'.repeat(40);
function fixture(library = 'photonmesh') {
  const sourceBytes = Buffer.from('v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n');
  const positions = [[0.5, 0.5, 0], [1, 0.5, 0], [0.5, 1, 0]];
  const sidecarBytes = Buffer.alloc(52);
  sidecarBytes.write('BCV1'); sidecarBytes.writeUInt32LE(13, 4); sidecarBytes.writeBigUInt64LE(3n, 8);
  positions.flat().forEach((value, i) => sidecarBytes.writeFloatLE(value, 16 + 4 * i));
  const engine = { id: library, library: { photonmesh: 'BoolCompute', trueform: 'Trueform', meshlib: 'MeshLib' }[library],
    version: library === 'trueform' ? '0.9.17' : 'test', commit: library === 'photonmesh' ? commit : 'b'.repeat(40),
    adapter_commit: commit, device: 'cpu', threads: 16, build_flags: ['/O2'] };
  const execution = { serialized: true, benchmark_processes: 1, benchmark_agents: 1 };
  const report = { schema: 'photonmesh-smoothing-screen-2', library,
    validation: 'all-call-bitwise-stability-v1', boolcompute_source_state: `${commit}-clean`,
    threads: 16, passes: 1, samples: 10000, warmup: 20, outputs_checked: 10021,
    vertices: 3, triangles: 1, positions, warm_ms: Array(10000).fill(0.1),
    one_shot_ms: 0.2, preparation_ms: 0.3, output_kind: 'ordered-positions',
    input_exact_sha256: auditSmoothingSource(sourceBytes).input_exact_hash,
    output_exact_sha256: sha(sidecarBytes.subarray(8)), output_sidecar_sha256: sha(sidecarBytes),
    build_identity: { configured_library_revision: engine.commit, configured_adapter_revision: commit,
      configuration: 'Release', flags: '/O2', library_version: engine.version } };
  const reportBytes = Buffer.from(JSON.stringify(report));
  return { reportBytes, sidecarBytes, sourceBytes,
    manifestBytes: readFileSync(new URL('../feature-workload-manifest-smoothing-longrun-v2.json', import.meta.url)),
    metadata: { boolcompute_commit: commit, dirty_worktree: false, run_group_id: 'test-only', engines: [engine], execution },
    engine, buildAudit: { adapter_commit: commit, source_clean: true, library_revision: engine.commit,
      binary_sha256: 'c'.repeat(64), executed_binary_sha256: 'c'.repeat(64), report_sha256: sha(reportBytes),
      configuration: 'Release', execution }, fixture: 'small', operationId: 'smoothing_uniform_prepared_p1' };
}
function changeReport(args, mutate) {
  const report = JSON.parse(args.reportBytes);
  mutate(report);
  args.reportBytes = Buffer.from(JSON.stringify(report));
  args.buildAudit.report_sha256 = sha(args.reportBytes);
}

function gpuFixture(lane = 'gpu-readback') {
  const args = fixture();
  args.engine.device = lane === 'cpu' ? 'cpu' : 'gpu';
  changeReport(args, report => {
    report.schema = 'photonmesh-gpu-smoothing-screen-1';
    report.lane = lane;
    report.adapter = lane === 'cpu' ? null : 'test GPU';
    report.validation_contract = 'uniform-laplacian-source-order-diagonal-quality-v1';
    report.source_diagonal = auditSmoothingSource(args.sourceBytes).input_scale;
    report.allowed_coordinate_error = report.source_diagonal * 1e-6;
    report.maximum_coordinate_error = 0;
    report.violating_coordinates = 0;
    delete report.positions;
    delete report.library;
    delete report.build_identity;
  });
  return args;
}

function residentFixture(lane = 'gpu-resident') {
  const args = gpuFixture(lane);
  args.engine.device = lane === 'cpu-upload' ? 'cpu' : 'gpu';
  args.operationId += '_resident';
  args.manifestBytes = readFileSync(new URL('../feature-workload-manifest-smoothing-resident-longrun-v2.json', import.meta.url));
  return args;
}

test('resident reports preserve measured CPU upload and GPU compute identities', () => {
  for (const lane of ['cpu-upload', 'gpu-resident']) {
    const args = residentFixture(lane);
    const result = smoothingResultFragment(args);
    assert.equal(result.matrix_lane.role, lane === 'cpu-upload' ? 'boolcompute-cpu' : 'boolcompute-gpu');
    assert.equal(result.matrix_lane.device, args.engine.device);
    assert.equal(result.matrix_lane.cpu_assisted, lane === 'gpu-resident');
    assert.equal(result.matrix_identity.output_residency, 'gpu');
    assert.equal(result.matrix_identity.feature_id, 'resources.gpu-mesh-assets');
    assert.equal(result.matrix_identity.residency_contract, 'gpu-resident-source-order-position-vec4-f32-v1');
    assert.equal(result.matrix_lane.publishable, false);
    assert.deepEqual(result.matrix_lane.observations.warm_operation_ms, JSON.parse(args.reportBytes).warm_ms);
  }
});

test('resident reports reject cheap timing substitutions and invalid proof bindings', () => {
  const mutations = [
    a => changeReport(a, r => { r.lane = 'cpu'; }),
    a => changeReport(a, r => { r.lane = 'gpu-readback'; }),
    a => changeReport(a, r => { r.adapter = null; }),
    a => changeReport(a, r => { r.boolcompute_source_state = `${commit}-dirty`; }),
    a => changeReport(a, r => { r.outputs_checked--; }),
    a => changeReport(a, r => { r.allowed_coordinate_error *= 2; }),
    a => { a.sidecarBytes[20] ^= 1; },
    a => { a.operationId = 'smoothing_uniform_prepared_p1'; },
  ];
  for (const lane of ['cpu-upload', 'gpu-resident']) for (const mutate of mutations) {
    const args = residentFixture(lane); mutate(args);
    assert.throws(() => smoothingResultFragment(args));
  }
  for (const field of ['feature_id', 'exactness_class', 'output_residency', 'residency_contract', 'equivalence_contract']) {
    const args = residentFixture();
    const manifest = JSON.parse(args.manifestBytes);
    manifest.operations[args.operationId][field] = manifest.operations.smoothing_uniform_prepared_p1[field];
    args.manifestBytes = Buffer.from(JSON.stringify(manifest));
    assert.throws(() => smoothingResultFragment(args));
  }
});

test('GPU producer materialized lanes preserve samples, output bytes and CPU assistance', () => {
  for (const lane of ['cpu', 'gpu-readback']) {
    const args = gpuFixture(lane);
    const result = smoothingResultFragment(args);
    assert.equal(result.matrix_lane.role, lane === 'cpu' ? 'boolcompute-cpu' : 'boolcompute-gpu');
    assert.equal(result.matrix_lane.cpu_assisted, lane === 'gpu-readback');
    assert.equal(result.matrix_lane.device, args.engine.device);
    assert.equal(result.matrix_identity.output_residency, 'cpu');
    assert.equal(result.matrix_identity.residency_contract, 'cpu-materialized-v1');
    assert.equal(result.matrix_lane.publishable, false);
    assert.equal(result.boolcompute_source_state, `${commit}-clean`);
    assert.deepEqual(result.matrix_lane.observations.warm_operation_ms, JSON.parse(args.reportBytes).warm_ms);
    assert.equal(result.matrix_identity.output_hash, smoothingResultFragment(fixture()).matrix_identity.output_hash);
  }
});

test('GPU materialized adapter rejects resident lanes and invalid evidence', () => {
  const mutations = [
    a => changeReport(a, r => { r.lane = 'gpu-resident'; }),
    a => changeReport(a, r => { r.lane = 'cpu-upload'; }),
    a => changeReport(a, r => { delete r.validation; }),
    a => changeReport(a, r => { r.adapter = null; }),
    a => changeReport(a, r => { r.violating_coordinates = 1; }),
    a => changeReport(a, r => { r.maximum_coordinate_error = 1; }),
    a => changeReport(a, r => { r.allowed_coordinate_error *= 2; }),
    a => changeReport(a, r => { r.source_diagonal *= 2; }),
    a => changeReport(a, r => { r.validation_contract = 'other'; }),
    a => changeReport(a, r => { r.boolcompute_source_state = `${commit}-dirty`; }),
    a => changeReport(a, r => { r.samples = 11; }),
    a => changeReport(a, r => { r.outputs_checked--; }),
    a => { a.sidecarBytes[20] ^= 1; },
    a => { a.engine.device = 'cpu'; },
  ];
  mutations.forEach((mutate, index) => {
    const args = gpuFixture(); mutate(args);
    assert.throws(() => smoothingResultFragment(args), `GPU mutation ${index}`);
  });
});

test('three library fragments preserve raw samples and remain unpublished', () => {
  for (const library of ['photonmesh', 'trueform', 'meshlib']) {
    const args = fixture(library);
    const fragment = smoothingResultFragment(args);
    assert.equal(fragment.schema, 'boolcompute-feature-result-fragment-1');
    assert.equal(fragment.matrix_lane.publishable, false);
    assert.deepEqual(fragment.matrix_lane.observations.warm_operation_ms, JSON.parse(args.reportBytes).warm_ms);
    assert.equal(fragment.matrix_identity.output_exact_hash, sha(args.sidecarBytes.subarray(8)));
    assert.equal(fragment.matrix_identity.case_id, 'smoothing_uniform_prepared_p1/small');
    assert.equal(fragment.matrix_lane.validation.samples_checked, 10021);
  }
});

test('steady-state v3 binds the expanded warmup without changing measured samples', () => {
  const args = fixture();
  args.manifestBytes = readFileSync(new URL('../feature-workload-manifest-smoothing-longrun-v3.json', import.meta.url));
  changeReport(args, report => {
    report.warmup = 2048;
    report.outputs_checked = 12049;
  });
  const fragment = smoothingResultFragment(args);
  assert.equal(fragment.execution.warmup, 2048);
  assert.equal(fragment.execution.measured_samples, 10000);
  assert.equal(fragment.matrix_lane.validation.samples_checked, 12049);

  changeReport(args, report => { report.warmup = 20; });
  assert.throws(() => smoothingResultFragment(args));
});

test('reject report, binary, source, sampling and operation tampering', () => {
  const mutations = [
    a => { a.buildAudit.report_sha256 = '0'.repeat(64); },
    a => { a.buildAudit.executed_binary_sha256 = '0'.repeat(64); },
    a => { a.buildAudit.source_clean = false; },
    a => { a.metadata.dirty_worktree = true; },
    a => { a.buildAudit.adapter_commit = '0'.repeat(40); },
    a => { a.buildAudit.execution.benchmark_processes = 2; },
    a => { a.sidecarBytes[20] ^= 1; },
    a => { a.sourceBytes = Buffer.from('v 1 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n'); },
    a => { a.operationId = 'smoothing_uniform_prepared_p3'; },
    a => changeReport(a, r => { r.boolcompute_source_state = `${commit}-dirty`; }),
    a => changeReport(a, r => { r.passes = 3; }),
    a => changeReport(a, r => { r.outputs_checked = 10020; }),
    a => changeReport(a, r => { r.warm_ms.pop(); }),
    a => changeReport(a, r => { r.warm_ms[0] = 0; }),
    a => changeReport(a, r => { r.samples = 11; }),
    a => changeReport(a, r => { r.positions[0][0] = 0.7; }),
    a => changeReport(a, r => { r.output_kind = 'normals'; }),
  ];
  mutations.forEach((mutate, i) => {
    const args = fixture(); mutate(args);
    assert.throws(() => smoothingResultFragment(args), `mutation ${i} must be rejected`);
  });
  for (const library of ['trueform', 'meshlib']) {
    const args = fixture(library);
    changeReport(args, r => { r.build_identity.configured_adapter_revision = '30d9fbf-dirty'; });
    assert.throws(() => smoothingResultFragment(args));
  }
});
