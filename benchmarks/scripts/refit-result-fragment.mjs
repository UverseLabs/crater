import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { auditRefitHits, auditRefitWorkload } from './refit-source-binding.mjs';

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const roles = {
  boolcompute: ['boolcompute-cpu', 'BoolCompute'],
  trueform: ['trueform', 'Trueform'],
  meshlib: ['meshlib', 'MeshLib'],
};
const positive = value => typeof value === 'number' && Number.isFinite(value) && value > 0;

export function refitResultFragment({ reportBytes, workloadBytes, hitBytes, sourceBytes,
  manifestBytes, metadata, engine, buildAudit, fixture, operationId, queryEvidence }) {
  const report = JSON.parse(reportBytes);
  const manifestText = manifestBytes.toString('utf8').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const manifest = JSON.parse(manifestText);
  const operation = manifest.operations?.[operationId];
  assert.equal(manifest.schema, 'boolcompute-feature-workload-manifest-2');
  assert.equal(manifest.identity_protocol, 'boolcompute-cross-library-equivalence-1');
  assert.ok(operation, 'undeclared refit operation');
  assert.equal(operation.feature_id, 'spatial.refittable-mesh-query');
  assert.equal(operation.equivalence_contract,
    'absolute-vertex-update-native-maintenance-parallel-first-hit-ordered-4096-v1');
  assert.equal(operation.exactness_class, 'deterministic-numeric');
  assert.equal(operation.output_residency, 'cpu');
  assert.equal(operation.residency_contract, 'cpu-materialized-v1');
  assert.equal(operation.output_hash_algorithm,
    'fnv1a64-refit-frame-ray-hit-distance-xyz-q1e-6-le-v1');
  assert.equal(operation.output_exact_hash_algorithm,
    'sha256-refit-frame-ray-hit-distance-xyz-f32-v1');
  assert.equal(operation.query_hash_algorithm, 'sha256-byte-stream-v1');
  assert.equal(operation.query_sidecar, 'refit_workload_sidecar');
  assert.deepEqual(operation.output_count, { dynamic: true, order: 'frame-order-then-ray-order' });
  assert.equal(operation.output_validation.mode, 'refit-ray-first-hit-certificate');
  assert.equal(operation.output_validation.oracle_algorithm, 'fresh-immutable-mesh-query-replay-v1');
  assert.equal(operation.operations_per_sample, 1);
  assert.match(fixture, /^[a-z0-9][a-z0-9-]*$/);
  const fixtureContract = manifest.fixture_family.scales[fixture];
  assert.ok(fixtureContract, 'undeclared refit fixture');
  assert.match(queryEvidence, /^benchmarks\//);
  assert.ok(!queryEvidence.includes('/.local/'));

  const [role, library] = roles[report.library] ?? [];
  assert.ok(role, 'unsupported refit producer');
  assert.equal(report.schema, 'boolcompute-refit-development-v1');
  assert.equal(report.feature_id, operation.feature_id);
  assert.equal(report.validation_status, 'requires-separate-replay-and-cross-library-certification');
  assert.equal(report.execution, 'cpu');
  assert.equal(report.thread_budget, 16);
  assert.equal(report.result_cache_hits, 0);
  assert.equal(report.build_configuration?.toLowerCase(), 'release', 'refit producer was not built in Release');
  assert.equal(typeof report.build_flags, 'string');
  assert.ok(report.build_flags.length > 0 && !report.build_flags.includes('non-Release'),
    'refit producer did not report qualified optimization flags');
  assert.equal(engine.library, library);
  assert.equal(engine.device, 'cpu');
  assert.equal(engine.threads, 16);
  assert.deepEqual(metadata.engines.find(value => value.id === engine.id), engine,
    'refit engine differs from assembly metadata');

  const commit = metadata.boolcompute_commit;
  assert.match(commit, /^[0-9a-f]{40}$/);
  assert.equal(metadata.dirty_worktree, false);
  assert.equal(engine.adapter_commit, commit);
  assert.equal(buildAudit.adapter_commit, commit);
  assert.equal(buildAudit.source_clean, true);
  assert.equal(buildAudit.library_revision, engine.commit);
  assert.match(buildAudit.binary_sha256, /^[0-9a-f]{64}$/);
  assert.equal(buildAudit.executed_binary_sha256, buildAudit.binary_sha256);
  assert.equal(buildAudit.report_sha256, sha256(reportBytes));
  assert.equal(buildAudit.configuration, report.build_configuration);
  for (const execution of [manifest.timing_protocol, metadata.execution, buildAudit.execution]) {
    assert.equal(execution.serialized, true);
    assert.equal(execution.benchmark_processes, 1);
    assert.equal(execution.benchmark_agents, 1);
  }
  if (role === 'boolcompute-cpu') {
    assert.equal(engine.commit, commit);
    assert.equal(report.source_state, `${commit}-clean`);
    assert.equal(report.build_strategy, 'trace-optimized');
    assert.equal(report.build_strategy_explicit, false);
    assert.ok(Array.isArray(engine.build_flags) && engine.build_flags.length > 0,
      'BoolCompute engine omitted build flags');
    assert.equal(report.build_flags, engine.build_flags.join(' '),
      'reported Rust build flags differ from engine metadata');
  } else {
    assert.equal(report.adapter_revision, commit);
    assert.equal(report.library_revision, engine.commit);
    assert.ok(report.native_scalar.startsWith('f64'), 'matrix refit competitor must use its qualified f64 lane');
    assert.ok(Array.isArray(engine.build_flags) && engine.build_flags.length > 0,
      'competitor engine omitted build flags');
    assert.equal(report.build_flags, engine.build_flags.join(' '),
      'reported native build flags differ from engine metadata');
  }
  assert.equal(operation[`${role === 'boolcompute-cpu' ? 'boolcompute' : role}_operation`],
    role === 'boolcompute-cpu' ? operationId : `${operationId}_f64`);

  const timing = manifest.timing_protocol;
  assert.equal(timing.one_shot_samples, 1);
  assert.equal(timing.warmup_samples, 1);
  assert.equal(timing.warm_samples, 10000);
  assert.equal(timing.unique_operations, true);
  assert.equal(timing.exact_result_cache_allowed, false);
  assert.equal(manifest.refit_workload_sidecar.frames, timing.one_shot_samples + timing.warmup_samples + timing.warm_samples);
  const workload = auditRefitWorkload(workloadBytes, sourceBytes, manifest.refit_workload_sidecar);
  assert.equal(workload.vertices_count, fixtureContract.vertices, 'fixture vertex count differs from manifest');
  assert.equal(workload.triangles_count, fixtureContract.triangles, 'fixture triangle count differs from manifest');
  assert.equal(workload.input_exact_hash, fixtureContract.input_exact_hash, 'fixture exact identity differs from manifest');
  assert.equal(workload.input_canonical_exact_hash, fixtureContract.input_canonical_exact_hash,
    'fixture canonical identity differs from manifest');
  assert.equal(workload.input_hash, fixtureContract.input_hash, 'fixture diagnostic identity differs from manifest');
  assert.equal(workload.input_validation.scale_bits, fixtureContract.input_scale_bits,
    'fixture scale differs from manifest');
  assert.equal(workload.ray_query_hash, fixtureContract.ray_query_hash,
    'refit ray query identity differs from manifest');
  assert.equal(workload.ray_payload_sha256, fixtureContract.ray_payload_sha256,
    'refit ray payload differs from manifest');
  assert.equal(workload.frames, manifest.refit_workload_sidecar.frames);
  assert.equal(workload.rays, manifest.refit_workload_sidecar.rays_per_frame);
  assert.equal(report.input_sha256, workload.workload_sha256);
  const output = auditRefitHits(hitBytes, workload);
  assert.equal(report.output_sha256, output.stream_sha256);
  assert.equal(report.vertices, workload.vertices_count);
  assert.equal(report.triangles, workload.triangles_count);
  assert.equal(report.ray_count, workload.rays);
  assert.ok(Array.isArray(report.frames) && report.frames.length === workload.frames);
  assert.ok(Array.isArray(report.samples_ms) && report.samples_ms.length === timing.warm_samples);
  assert.ok([report.preparation_ms, report.prepared_first_ms, report.discarded_warmup_ms,
    ...report.samples_ms].every(positive));

  const identity = {
    protocol: manifest.identity_protocol,
    run_group_id: metadata.run_group_id,
    feature_id: operation.feature_id,
    case_id: `${operation.case_prefix}/${fixture}`,
    operation_id: operationId,
    input_exact_hash_algorithm: manifest.input_exact_hash_algorithm,
    input_exact_hash: workload.input_exact_hash,
    input_canonical_exact_hash_algorithm: manifest.input_canonical_exact_hash_algorithm,
    input_canonical_exact_hash: workload.input_canonical_exact_hash,
    input_hash_algorithm: manifest.input_hash_algorithm,
    input_hash: workload.input_hash,
    input_scale_algorithm: manifest.input_scale_algorithm,
    input_scale: workload.input_scale,
    input_scale_bits: workload.input_validation.scale_bits,
    input_vertices: workload.vertices_count,
    input_triangles: workload.triangles_count,
    query_hash_algorithm: operation.query_hash_algorithm,
    query_hash: workload.workload_sha256,
    query_evidence: queryEvidence,
    equivalence_contract: operation.equivalence_contract,
    exactness_class: operation.exactness_class,
    output_residency: operation.output_residency,
    residency_contract: operation.residency_contract,
    output_hash_algorithm: operation.output_hash_algorithm,
    output_hash: output.output_hash,
    output_exact_hash_algorithm: operation.output_exact_hash_algorithm,
    output_exact_hash: output.output_exact_hash,
    output_count: output.output_count,
    output_order: operation.output_count.order,
    workload_manifest_sha256: sha256(Buffer.from(manifestText)),
    seed: timing.seed,
    operations: operation.operations_per_sample,
    unique_operations: timing.unique_operations,
    exact_result_cache_allowed: timing.exact_result_cache_allowed,
  };
  return {
    schema: 'boolcompute-feature-result-fragment-1',
    publication_metadata_complete: true,
    execution: { serialized: true, benchmark_processes: 1, benchmark_agents: 1,
      measured_samples: timing.warm_samples, warmup: timing.warmup_samples },
    ...(role === 'boolcompute-cpu' ? { boolcompute_source_state: report.source_state } : {}),
    producer_binding: { report_sha256: sha256(reportBytes), binary_sha256: buildAudit.binary_sha256,
      workload_sha256: workload.workload_sha256, output_stream_sha256: output.stream_sha256,
      build_configuration: report.build_configuration, build_flags: report.build_flags },
    input_validation: workload.input_validation,
    matrix_identity: identity,
    matrix_engine: structuredClone(engine),
    matrix_lane: {
      id: `${role}/${identity.case_id}`,
      engine_id: engine.id,
      role,
      status: 'measured-valid',
      publishable: false,
      device: 'cpu',
      cpu_assisted: false,
      exactness_class: identity.exactness_class,
      output_residency: identity.output_residency,
      observations: { input_import_ms: [], input_preparation_ms: [report.preparation_ms],
        one_shot_ms: [report.prepared_first_ms], warm_operation_ms: [...report.samples_ms] },
      cache: { immutable_input_hits: 0, exact_result_hits: 0 },
      validation: { passed: true, samples_checked: workload.frames,
        canonical_output_hash: output.output_hash, exact_output_sha256: output.output_exact_hash,
        validation_output_kind: 'moving-first-hit-stream',
        validation_sidecar_sha256: output.stream_sha256,
        hit_count: output.hit_count, miss_count: output.miss_count },
    },
  };
}
