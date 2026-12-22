// Fresh-run adapter only. This does not independently certify geometry or builds.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { auditSmoothingSource, orderedPositionsHash } from './smoothing-source-binding.mjs';

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const roles = { photonmesh: ['boolcompute-cpu', 'BoolCompute'], trueform: ['trueform', 'Trueform'], meshlib: ['meshlib', 'MeshLib'] };
const positive = value => Number.isFinite(value) && value > 0;

// buildAudit must be captured by the executor before running the hashed binary.
// Supplying this object is NOT a substitute for the executor verifying its source.
export function smoothingResultFragment({ reportBytes, sidecarBytes, sourceBytes,
  manifestBytes, metadata, engine, buildAudit, fixture, operationId }) {
  const report = JSON.parse(reportBytes);
  const manifestText = manifestBytes.toString('utf8').replace(/\r\n/g, '\n');
  const manifest = JSON.parse(manifestText);
  const operation = manifest.operations[operationId];
  const resident = operationId.endsWith('_resident');
  assert.ok(operation, 'undeclared smoothing operation');
  assert.equal(manifest.schema, 'boolcompute-feature-workload-manifest-2');
  assert.equal(operation.feature_id, resident ? 'resources.gpu-mesh-assets' : 'smoothing.mesh-smoothing');
  assert.equal(operation.exactness_class, resident ? 'resource-semantics' : 'deterministic-numeric');
  assert.equal(operation.output_residency, resident ? 'gpu' : 'cpu');
  assert.equal(operation.residency_contract, resident ? 'gpu-resident-source-order-position-vec4-f32-v1' : 'cpu-materialized-v1');
  assert.equal(operation.output_hash_algorithm, 'fnv1a64-ordered-xyz-q1e-6-le-v1');
  assert.equal(operation.output_exact_hash_algorithm, 'sha256-ordered-f32xyz-v1');
  assert.deepEqual(operation.output_count, { per_input_vertex: 1, order: 'source-vertex-order' });
  assert.equal(operation.operations_per_sample, 1);
  assert.equal(manifest.input_exact_hash_algorithm, 'sha256-indexed-f32le-u32le-v1');
  assert.equal(manifest.input_canonical_exact_hash_algorithm, 'sha256-oriented-face-soup-exact-f32-v1');
  assert.equal(manifest.input_hash_algorithm, 'fnv1a64-oriented-face-soup-q1e-6-le-v1');
  assert.equal(manifest.input_scale_algorithm, 'aabb-diagonal-f64-v1');
  assert.equal(manifest.identity_protocol, 'boolcompute-cross-library-equivalence-1');
  assert.equal(operation.equivalence_contract, resident ? 'gpu-resident-uniform-laplacian-source-order-diagonal-quality-v1' : 'uniform-laplacian-source-order-diagonal-quality-v1');
  assert.deepEqual(operation.output_validation, {
    mode: 'uniform-laplacian-positions-certificate',
    oracle_algorithm: 'source-index-uniform-jacobi-f64-constant-field-exact-v1',
    passes: report.passes, relaxation: 0.5, absolute_diagonal_factor: 1e-6,
  });
  assert.ok([1, 3, 10, 50].includes(report.passes));
  assert.equal(operationId, `smoothing_uniform_prepared_p${report.passes}${resident ? '_resident' : ''}`);
  assert.match(fixture, /^[a-z0-9][a-z0-9-]*$/);
  assert.ok(manifest.fixture_family.scales[fixture], 'undeclared fixture');
  const gpuProducer = report.schema === 'photonmesh-gpu-smoothing-screen-1';
  if (resident) assert.ok(gpuProducer, 'resident smoothing requires the GPU-aware producer');
  if (gpuProducer) {
    assert.ok((resident ? ['cpu-upload', 'gpu-resident'] : ['cpu', 'gpu-readback']).includes(report.lane),
      'smoothing lane differs from the declared residency contract');
    // Producer geometry validation is independent of the timed output residency.
    assert.equal(report.validation_contract, 'uniform-laplacian-source-order-diagonal-quality-v1');
    assert.equal(report.violating_coordinates, 0);
    assert.ok(Number.isFinite(report.maximum_coordinate_error) && report.maximum_coordinate_error >= 0);
    assert.ok(positive(report.allowed_coordinate_error));
    assert.ok(report.maximum_coordinate_error <= report.allowed_coordinate_error);
  } else {
    assert.equal(report.schema, 'photonmesh-smoothing-screen-2');
  }
  assert.equal(report.validation, 'all-call-bitwise-stability-v1');
  const gpuComputation = gpuProducer && ['gpu-readback', 'gpu-resident'].includes(report.lane);
  const [role, library] = gpuProducer
    ? [gpuComputation ? 'boolcompute-gpu' : 'boolcompute-cpu', 'BoolCompute']
    : roles[report.library] ?? [];
  assert.ok(role, 'unsupported library');
  const photonmesh = role.startsWith('boolcompute-');
  assert.equal(operation[`${photonmesh ? 'boolcompute' : role}_operation`], operationId);
  assert.equal(engine.library, library);
  assert.equal(engine.device, gpuComputation ? 'gpu' : 'cpu');
  if (gpuProducer) {
    if (gpuComputation || resident) assert.ok(typeof report.adapter === 'string' && report.adapter.trim().length > 0);
    else assert.equal(report.adapter, null);
  }
  assert.equal(engine.threads, 16);
  assert.deepEqual(metadata.engines.find(value => value.id === engine.id), engine, 'engine differs from assembly metadata');
  const commit = metadata.boolcompute_commit;
  assert.match(commit, /^[0-9a-f]{40}$/);
  assert.equal(metadata.dirty_worktree, false);
  assert.equal(engine.adapter_commit, commit);
  assert.equal(buildAudit.adapter_commit, commit);
  assert.equal(buildAudit.source_clean, true);
  assert.equal(buildAudit.library_revision, engine.commit);
  assert.match(buildAudit.binary_sha256, /^[0-9a-f]{64}$/);
  assert.equal(buildAudit.report_sha256, sha(reportBytes));
  assert.equal(buildAudit.executed_binary_sha256, buildAudit.binary_sha256);
  assert.equal(buildAudit.configuration, 'Release');
  if (photonmesh) {
    assert.equal(engine.commit, commit);
    assert.equal(report.boolcompute_source_state, `${commit}-clean`);
    assert.equal(report.threads, engine.threads);
  } else {
    assert.equal(report.build_identity.configured_adapter_revision, commit);
    assert.equal(report.build_identity.configured_library_revision, engine.commit);
    assert.equal(report.build_identity.configuration, 'Release');
    assert.deepEqual(engine.build_flags, [report.build_identity.flags]);
    if (role === 'trueform') assert.equal(report.build_identity.library_version, engine.version);
  }
  const timing = manifest.timing_protocol;
  assert.equal(timing.warm_samples, 10000);
  assert.ok(Number.isSafeInteger(timing.warmup_samples)
    && timing.warmup_samples >= timing.warmup_minimum
    && timing.warmup_samples <= 100000);
  assert.equal(timing.one_shot_samples, 1);
  assert.equal(timing.unique_operations, false);
  assert.equal(timing.exact_result_cache_allowed, false);
  for (const execution of [timing, metadata.execution, buildAudit.execution]) {
    assert.equal(execution.serialized, true);
    assert.equal(execution.benchmark_processes, 1);
    assert.equal(execution.benchmark_agents, 1);
  }
  assert.equal(report.samples, timing.warm_samples);
  assert.equal(report.warmup, timing.warmup_samples);
  assert.equal(report.outputs_checked, 1 + report.warmup + report.samples);
  assert.equal(report.warm_ms.length, report.samples);
  assert.ok([report.one_shot_ms, ...report.warm_ms].every(positive));
  assert.ok(Number.isFinite(report.preparation_ms) && report.preparation_ms >= 0);
  const source = auditSmoothingSource(sourceBytes);
  assert.ok(positive(source.input_scale), 'source has zero or invalid spatial extent');
  assert.equal(report.input_exact_sha256, source.input_exact_hash);
  assert.equal(report.vertices, source.vertices.length);
  assert.equal(report.triangles, source.faces.length);
  if (!gpuProducer) assert.equal(report.positions.length, source.vertices.length);
  if (gpuProducer) {
    assert.equal(report.source_diagonal, source.input_scale);
    assert.equal(report.allowed_coordinate_error, source.input_scale * 1e-6);
  }
  assert.equal(report.output_kind, 'ordered-positions');
  assert.equal(sidecarBytes.length, 16 + report.vertices * 12);
  assert.equal(sidecarBytes.subarray(0, 4).toString(), 'BCV1');
  assert.equal(sidecarBytes.readUInt32LE(4), 13);
  assert.equal(sidecarBytes.readBigUInt64LE(8), BigInt(report.vertices));
  assert.equal(report.output_sidecar_sha256, sha(sidecarBytes));
  assert.equal(report.output_exact_sha256, sha(sidecarBytes.subarray(8)));
  const positions = Array.from({ length: report.vertices }, (_, vertex) => {
    const point = report.positions?.[vertex];
    if (!gpuProducer || report.positions !== undefined) assert.equal(point.length, 3);
    return [0, 1, 2].map(axis => {
      const decoded = sidecarBytes.readFloatLE(16 + vertex * 12 + axis * 4);
      if (point !== undefined) {
        assert.ok(Number.isFinite(point[axis]));
        assert.ok(Object.is(decoded, Math.fround(point[axis])), 'output coordinate differs from sidecar');
      }
      assert.ok(Number.isFinite(decoded));
      return decoded;
    });
  });
  const outputHash = orderedPositionsHash(positions);
  const identity = {
    protocol: manifest.identity_protocol, run_group_id: metadata.run_group_id,
    feature_id: operation.feature_id, case_id: `${operation.case_prefix}/${fixture}`,
    operation_id: operationId,
    input_exact_hash_algorithm: manifest.input_exact_hash_algorithm,
    input_exact_hash: source.input_exact_hash,
    input_canonical_exact_hash_algorithm: manifest.input_canonical_exact_hash_algorithm,
    input_canonical_exact_hash: source.input_canonical_exact_hash,
    input_hash_algorithm: manifest.input_hash_algorithm, input_hash: source.input_hash,
    input_scale_algorithm: manifest.input_scale_algorithm, input_scale: source.input_scale,
    input_scale_bits: source.input_validation.scale_bits,
    input_vertices: report.vertices, input_triangles: report.triangles,
    equivalence_contract: operation.equivalence_contract,
    exactness_class: operation.exactness_class, output_residency: operation.output_residency,
    residency_contract: operation.residency_contract,
    output_hash_algorithm: operation.output_hash_algorithm, output_hash: outputHash,
    output_exact_hash_algorithm: operation.output_exact_hash_algorithm,
    output_exact_hash: report.output_exact_sha256, output_count: report.vertices,
    output_order: operation.output_count.order, workload_manifest_sha256: sha(manifestText),
    seed: timing.seed, operations: operation.operations_per_sample,
    unique_operations: false, exact_result_cache_allowed: false,
  };
  return {
    schema: 'boolcompute-feature-result-fragment-1', publication_metadata_complete: true,
    execution: { serialized: true, benchmark_processes: 1, benchmark_agents: 1,
      measured_samples: report.samples, warmup: report.warmup },
    ...(photonmesh ? { boolcompute_source_state: report.boolcompute_source_state } : {}),
    producer_binding: { report_sha256: sha(reportBytes), binary_sha256: buildAudit.binary_sha256 },
    input_validation: source.input_validation, matrix_identity: identity,
    matrix_engine: structuredClone(engine),
    matrix_lane: {
      id: `${role}/${identity.case_id}`, engine_id: engine.id, role,
      status: 'measured-valid', publishable: false, device: engine.device, cpu_assisted: gpuComputation,
      exactness_class: identity.exactness_class, output_residency: identity.output_residency,
      observations: { input_import_ms: [], input_preparation_ms: [report.preparation_ms],
        one_shot_ms: [report.one_shot_ms], warm_operation_ms: [...report.warm_ms] },
      cache: { immutable_input_hits: 0, exact_result_hits: 0 },
      validation: { passed: true, samples_checked: report.outputs_checked,
        canonical_output_hash: outputHash, exact_output_sha256: report.output_exact_sha256,
        validation_output_kind: 'ordered-positions',
        validation_sidecar_sha256: report.output_sidecar_sha256 },
    },
  };
}
