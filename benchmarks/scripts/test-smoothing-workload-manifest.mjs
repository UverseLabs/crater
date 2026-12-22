import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { samplingProtocol } from './feature-sampling-protocol.mjs';

test('smoothing extension binds pass identities without changing the historical manifest', () => {
  const text = readFileSync('benchmarks/feature-workload-manifest.json','utf8').replaceAll('\r\n','\n');
  assert.equal(createHash('sha256').update(text).digest('hex'),'011a32d853f43028ce736e7ff7274749b32ed8a4cbcd1717b404340b1d456575');
  const base = JSON.parse(text);
  const current = JSON.parse(readFileSync('benchmarks/feature-workload-manifest-smoothing-longrun-v2.json','utf8'));
  const contract = JSON.parse(readFileSync('benchmarks/smoothing-workload-contract.json','utf8'));
  for (const key of Object.keys(base).filter(k => !['schema','operations','timing_protocol'].includes(k))) {
    assert.deepEqual(current[key],base[key],key);
  }
  assert.deepEqual(Object.keys(current.operations),[1,3,10,50].map(p=>`smoothing_uniform_prepared_p${p}`));
  for (const p of contract.benchmark_pass_counts) {
    const op=current.operations[`smoothing_uniform_prepared_p${p}`];
    assert.equal(op.feature_id,contract.feature_id);
    assert.equal(op.equivalence_contract,contract.contract);
    assert.equal(op.output_validation.passes,p);
    assert.equal(op.output_validation.relaxation,contract.relaxation);
    assert.equal(op.output_validation.absolute_diagonal_factor,contract.validation.absolute_diagonal_factor);
    assert.equal(op.output_validation.oracle_algorithm,contract.validation.oracle);
    assert.equal(op.output_exact_hash_algorithm,contract.output.exact_hash_algorithm);
    assert.deepEqual(op.output_count,{per_input_vertex:1,order:'source-vertex-order'});
  }
  assert.deepEqual(samplingProtocol(current),{version:2,measured:10000,warmup:20,retained:10001});
});

test('smoothing steady-state v3 changes only the explicit discarded warmup protocol', () => {
  const previous = JSON.parse(readFileSync('benchmarks/feature-workload-manifest-smoothing-longrun-v2.json','utf8'));
  const current = JSON.parse(readFileSync('benchmarks/feature-workload-manifest-smoothing-longrun-v3.json','utf8'));
  assert.deepEqual(samplingProtocol(current), { version: 2, measured: 10000, warmup: 2048, retained: 10001 });
  const note = current.timing_protocol.note;
  previous.timing_protocol.note = note;
  previous.timing_protocol.warmup_samples = 2048;
  assert.deepEqual(current, previous);
});
