import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { samplingProtocol } from './feature-sampling-protocol.mjs';

const read = name => JSON.parse(readFileSync(`benchmarks/${name}`, 'utf8'));
test('ray long-run manifest preserves the shared input and output contract', () => {
  const base = read('feature-workload-manifest.json');
  const current = read('feature-workload-manifest-ray-longrun-v2.json');
  const id = 'raycast_first_parallel_4096';
  assert.deepEqual(Object.keys(current.operations), [id]);
  const { manifold_operation, ...operation } = current.operations[id];
  assert.equal(manifold_operation, id);
  assert.deepEqual(operation, base.operations[id]);
  for (const key of Object.keys(base).filter(k => !['schema', 'operations', 'timing_protocol'].includes(k))) {
    assert.deepEqual(current[key], base[key], key);
  }
  assert.equal(current.schema, 'boolcompute-feature-workload-manifest-2');
  assert.deepEqual(samplingProtocol(current), { version: 2, measured: 10000, warmup: 20, retained: 10001 });
  assert.throws(() => samplingProtocol({ ...current, schema: base.schema }), /eleven warm samples/);
  assert.equal(current.timing_protocol.warm_samples, 10000);
  assert.equal(current.timing_protocol.warmup_samples, 20);
  assert.equal(current.timing_protocol.serialized, true);
  assert.equal(current.timing_protocol.benchmark_processes, 1);
  assert.equal(current.timing_protocol.exact_result_cache_allowed, false);
  assert.equal(current.timing_protocol.outlier_removal, 'none');
});
