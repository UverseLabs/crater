import assert from 'node:assert/strict';
import {auditSimilarityFixture,generateSimilarityFixture,sha256,workloads} from './similarity-fit-workloads.mjs';

for(const [fixture,count] of Object.entries(workloads.fixtures)) {
  const bytes=generateSimilarityFixture(fixture);
  assert.equal(bytes.toString('ascii',0,4),'SFP1');
  assert.equal(bytes.readBigUInt64LE(4),BigInt(count));
  assert.equal(bytes.length,140+count*24);
  assert.equal(sha256(bytes),workloads.fixture_sha256[fixture]);
  assert.equal(auditSimilarityFixture(bytes,fixture).count,count);
  for(let index=0;index<16;index++)
    assert.ok(Object.is(bytes.readDoubleLE(12+index*8),workloads.expected_transform[index]));
  for(let offset=140;offset<Math.min(bytes.length,140+128*24);offset+=4)
    assert.ok(Number.isFinite(bytes.readFloatLE(offset)));
  const changed=Buffer.from(bytes);
  changed[changed.length-1]^=1;
  assert.throws(()=>auditSimilarityFixture(changed,fixture));
}

assert.equal(workloads.feature_id,'registration.similarity');
assert.equal(workloads.operation_id,'similarity_fit_known_pairs_f32');
assert.equal(workloads.timing_protocol.warm_samples,10000);
assert.equal(workloads.timing_protocol.exact_result_cache_allowed,false);
assert.deepEqual(workloads.timing_protocol.run_orders,[['photonmesh','trueform'],['trueform','photonmesh']]);
console.log('similarity-fit workload tests passed');
