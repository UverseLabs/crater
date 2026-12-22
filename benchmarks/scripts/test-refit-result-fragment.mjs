import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { refitResultFragment } from './refit-result-fragment.mjs';
import { auditRefitPayload } from './refit-source-binding.mjs';
import { auditSmoothingSource } from './smoothing-source-binding.mjs';

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const commit = 'a'.repeat(40);
const frames = 10002;

function workload() {
  const header = Buffer.alloc(24 + 3 * 12 + 12 + 28);
  header.write('BCREFIT1');
  header.writeUInt32LE(3, 8); header.writeUInt32LE(1, 12);
  header.writeUInt32LE(1, 16); header.writeUInt32LE(frames, 20);
  let offset = 24;
  for (const value of [0, 0, 0, 2, 0, 0, 0, 2, 0]) { header.writeFloatLE(value, offset); offset += 4; }
  for (const value of [0, 1, 2]) { header.writeUInt32LE(value, offset); offset += 4; }
  for (const value of [0.2, 0.2, 1, 0, 0, -1, 10]) { header.writeFloatLE(value, offset); offset += 4; }
  const edits = Buffer.alloc(frames * 20);
  const diagonal = Math.sqrt(8);
  for (let frame = 0; frame < frames; ++frame) {
    const base = frame * 20;
    edits.writeUInt32LE(1, base); edits.writeUInt32LE(0, base + 4);
    for (let axis = 0; axis < 3; ++axis) {
      const phase = (Math.imul(frame + 1, 4051) + Math.imul(axis, 0x61c9)) & 0xffff;
      edits.writeFloatLE(Math.fround((phase - 32768) / 32768 * diagonal * 0.001), base + 8 + axis * 4);
    }
  }
  return Buffer.concat([header, edits]);
}

function hits() {
  const output = Buffer.alloc(16 + frames * 24);
  output.write('BCRHIT01'); output.writeUInt32LE(frames, 8); output.writeUInt32LE(1, 12);
  let offset = 16;
  for (let frame = 0; frame < frames; ++frame) {
    output.writeUInt32LE(frame, offset); offset += 4;
    output.fill(0, offset, offset + 20); offset += 20;
  }
  return output;
}

function fixture(library = 'boolcompute') {
  const sourceBytes = Buffer.from('v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n');
  const workloadBytes = workload();
  const hitBytes = hits();
  const manifest = JSON.parse(readFileSync(new URL('../feature-workload-manifest-refit-longrun-v1.json', import.meta.url)));
  manifest.refit_workload_sidecar.rays_per_frame = 1;
  const source = auditSmoothingSource(sourceBytes);
  const payload = auditRefitPayload(workloadBytes, manifest.refit_workload_sidecar);
  Object.assign(manifest.fixture_family.scales.small, {
    vertices: 3, triangles: 1, input_exact_hash: source.input_exact_hash,
    input_canonical_exact_hash: source.input_canonical_exact_hash,
    input_hash: source.input_hash, input_scale_bits: source.input_validation.scale_bits,
    ray_query_hash: payload.ray_query_hash, ray_payload_sha256: payload.ray_payload_sha256,
  });
  const manifestBytes = Buffer.from(JSON.stringify(manifest));
  const names = {
    boolcompute: ['BoolCompute', commit],
    trueform: ['Trueform', 'b'.repeat(40)],
    meshlib: ['MeshLib', 'c'.repeat(40)],
  };
  const [name, revision] = names[library];
  const buildFlags = library === 'boolcompute'
    ? 'Cargo.toml profile.release; CARGO_ENCODED_RUSTFLAGS_HEX=; CARGO_PROFILE_RELEASE_OVERRIDES_HEX='
    : '/O2';
  const engine = { id: library, library: name, version: 'test', commit: revision,
    adapter_commit: commit, device: 'cpu', threads: 16, build_flags: [buildFlags] };
  const execution = { serialized: true, benchmark_processes: 1, benchmark_agents: 1 };
  const report = {
    schema: 'boolcompute-refit-development-v1', feature_id: 'spatial.refittable-mesh-query',
    library, validation_status: 'requires-separate-replay-and-cross-library-certification',
    execution: 'cpu', thread_budget: 16, result_cache_hits: 0,
    build_configuration: 'release', build_flags: buildFlags,
    input_sha256: sha256(workloadBytes), output_sha256: sha256(hitBytes),
    vertices: 3, triangles: 1, ray_count: 1, preparation_ms: 0.3,
    prepared_first_ms: 0.2, discarded_warmup_ms: 0.15,
    samples_ms: Array(10000).fill(0.1), frames: Array.from({ length: frames }, () => ({})),
    ...(library === 'boolcompute' ? { source_state: `${commit}-clean`, build_strategy: 'trace-optimized',
      build_strategy_explicit: false } : { adapter_revision: commit, library_revision: revision,
      native_scalar: library === 'trueform' ? 'f64' : 'f64-query/f32-mesh' }),
  };
  const reportBytes = Buffer.from(JSON.stringify(report));
  const metadata = { boolcompute_commit: commit, dirty_worktree: false, run_group_id: 'test-refit',
    engines: [engine], execution };
  const buildAudit = { adapter_commit: commit, source_clean: true, library_revision: revision,
    binary_sha256: 'd'.repeat(64), executed_binary_sha256: 'd'.repeat(64),
    report_sha256: sha256(reportBytes), configuration: 'release', execution };
  return { reportBytes, workloadBytes, hitBytes, sourceBytes, manifestBytes, metadata, engine,
    buildAudit, fixture: 'small', operationId: 'refit_first_hit_parallel_4096',
    queryEvidence: 'benchmarks/results/test-refit/moving.bcr' };
}

test('refit bridge preserves all moving timings and binds both byte streams', () => {
  for (const library of ['boolcompute', 'trueform', 'meshlib']) {
    const value = refitResultFragment(fixture(library));
    assert.equal(value.schema, 'boolcompute-feature-result-fragment-1');
    assert.equal(value.matrix_lane.role,
      { boolcompute: 'boolcompute-cpu', trueform: 'trueform', meshlib: 'meshlib' }[library]);
    assert.equal(value.matrix_identity.output_count, frames);
    assert.equal(value.matrix_identity.query_hash, sha256(fixture(library).workloadBytes));
    assert.equal(value.matrix_lane.observations.warm_operation_ms.length, 10000);
    assert.equal(value.matrix_lane.validation.samples_checked, frames);
    assert.equal(value.matrix_lane.validation.validation_output_kind, 'moving-first-hit-stream');
  }
});

test('refit bridge rejects report, workload, output and provenance tampering', () => {
  const mutations = [
    value => { value.hitBytes[value.hitBytes.length - 1] ^= 1; },
    value => { value.workloadBytes.writeFloatLE(0, 24 + 3 * 12 + 12 + 28 + 16); },
    value => { value.buildAudit.report_sha256 = '0'.repeat(64); },
    value => { value.buildAudit.source_clean = false; },
    value => {
      const report = JSON.parse(value.reportBytes); report.build_configuration = 'Debug';
      value.reportBytes = Buffer.from(JSON.stringify(report));
      value.buildAudit.report_sha256 = sha256(value.reportBytes);
      value.buildAudit.configuration = 'Debug';
    },
    value => { value.queryEvidence = '.local/refit.bcr'; },
  ];
  for (const [index, mutate] of mutations.entries()) {
    const value = fixture(); mutate(value);
    assert.throws(() => refitResultFragment(value), `mutation ${index} must fail`);
  }
});
