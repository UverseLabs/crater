import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {generateRigidFixture,auditRigidFixture,sha256,workloads} from './rigid-fit-workloads.mjs';
import {auditRigidReport} from './rigid-fit-report-binding.mjs';

const encodeMatrix=matrix=>{
  const bytes=Buffer.alloc(80);bytes.write('BCV1');bytes.writeUInt32LE(14,4);bytes.writeBigUInt64LE(1n,8);
  matrix.forEach((v,i)=>bytes.writeFloatLE(v,16+4*i));return bytes;
};
const encodeTrace=matrix=>{
  const bytes=Buffer.alloc(12+10021*64);bytes.write('RFT1');bytes.writeBigUInt64LE(10021n,4);
  const payload=encodeMatrix(matrix).subarray(16);
  for(let i=0;i<10021;i++) payload.copy(bytes,12+i*64);
  return bytes;
};

test('frozen paired fixtures reproduce exact bytes at every declared size',()=>{
  for(const [fixture,count] of Object.entries(workloads.fixtures)) {
    const bytes=generateRigidFixture(fixture);
    assert.equal(bytes.length,140+count*24);
    assert.equal(auditRigidFixture(bytes,fixture).input_sha256,workloads.fixture_sha256[fixture]);
    assert.deepEqual([0,1,2].map(i=>bytes.readFloatLE(140+4*i)),[.3009033203125,.739349365234375,.754730224609375]);
    // Independently evaluate targets in f64 with the declared written order.
    for(let i=0;i<count;i++) for(let r=0;r<3;r++) {
      const [x,y,z]=[0,1,2].map(k=>bytes.readFloatLE(140+i*24+k*4));
      const m=workloads.expected_transform;
      assert.equal(bytes.readFloatLE(152+i*24+r*4),Math.fround(m[r*4]*x+m[r*4+1]*y+m[r*4+2]*z+m[r*4+3]));
    }
  }
  assert.throws(()=>generateRigidFixture('small'));
  const original=generateRigidFixture('pairs-1k');
  for(const offset of [12,140,152]) {
    const changed=Buffer.from(original);changed[offset]^=1;
    assert.throws(()=>auditRigidFixture(changed,'pairs-1k'));
  }
  const reordered=Buffer.from(original);
  original.copy(reordered,140,164,188);original.copy(reordered,164,140,164);
  assert.throws(()=>auditRigidFixture(reordered,'pairs-1k'));
});

test('report binding rejects tampered counts, timings, hashes and typed output',()=>{
  const sourceBytes=generateRigidFixture('pairs-1k'),matrix=workloads.expected_transform.map(Math.fround);
  const sidecarBytes=encodeMatrix(matrix);
  const traceBytes=encodeTrace(matrix);
  const report={schema:'photonmesh-rigid-fit-screen-1',evidence_status:'development-not-certified',library:'photonmesh',
    count:1024,input_format:workloads.input_format,input_sha256:sha256(sourceBytes),output_kind:'ordered-rigid-transform',
    matrix_layout:'row-major-f32',samples:10000,warmup:20,threads:16,outputs_checked:10021,
    validation:'all-call-finite-trace-v1',trace_count:10021,trace_sha256:sha256(traceBytes),warm_ms:Array(10000).fill(1),one_shot_ms:1,preparation_ms:0,
    output_sidecar_sha256:sha256(sidecarBytes),output_exact_sha256:sha256(sidecarBytes.subarray(8)),matrix};
  const audit=(r=report,b=sidecarBytes,t=traceBytes)=>auditRigidReport({reportBytes:Buffer.from(JSON.stringify(r)),sidecarBytes:b,traceBytes:t,sourceBytes,fixture:'pairs-1k'});
  assert.equal(audit().count,1024);
  for(const [field,value] of [['count',6],['samples',3],['warmup',0],['threads',1],['outputs_checked',1],['input_sha256','0'.repeat(64)],
    ['output_exact_sha256','0'.repeat(64)],['output_sidecar_sha256','0'.repeat(64)],['one_shot_ms',0],['one_shot_ms','1'],['preparation_ms',-1],
    ['warm_ms',Array(10000).fill(0)],['output_kind','normals'],['matrix_layout','column-major-f32'],['matrix',Array(16).fill(0)]]) {
    assert.throws(()=>audit({...report,[field]:value}),field);
  }
  const wrongKind=Buffer.from(sidecarBytes);wrongKind.writeUInt32LE(13,4);
  assert.throws(()=>audit({...report,output_sidecar_sha256:sha256(wrongKind)},wrongKind));
  const wrongCount=Buffer.from(sidecarBytes);wrongCount.writeBigUInt64LE(2n,8);
  assert.throws(()=>audit({...report,output_sidecar_sha256:sha256(wrongCount),output_exact_sha256:sha256(wrongCount.subarray(8))},wrongCount));
  // This layer intentionally does not certify geometry. Hash-consistent wrong
  // geometry must subsequently fail the independent native validator.
  const wrong=matrix.slice();wrong[3]+=10;const wrongBytes=encodeMatrix(wrong);
  const wrongTrace=encodeTrace(wrong);
  assert.equal(audit({...report,matrix:wrong,trace_sha256:sha256(wrongTrace),output_sidecar_sha256:sha256(wrongBytes),output_exact_sha256:sha256(wrongBytes.subarray(8))},wrongBytes,wrongTrace).count,1024);
  assert.throws(()=>audit(report,sidecarBytes,traceBytes.subarray(0,traceBytes.length-64)));
  const nanTrace=Buffer.from(traceBytes);nanTrace.writeFloatLE(NaN,12);
  assert.throws(()=>audit({...report,trace_sha256:sha256(nanTrace)},sidecarBytes,nanTrace));
});

const validator=process.env.PHOTONMESH_RIGID_FIT_VALIDATOR;
for(const [library,binary] of [['photonmesh',process.env.PHOTONMESH_RIGID_FIT_SCREEN],['trueform',process.env.TRUEFORM_RIGID_FIT_SCREEN]]) {
  test(`${library}: declared 1k workload, 10k calls and independent validation`,{skip:!binary||!validator},t=>{
    const dir=fs.mkdtempSync(path.join(os.tmpdir(),'photonmesh-rigid-workload-'));
    const run=(exe,args)=>spawnSync(exe,args,{encoding:'utf8',windowsHide:true,timeout:60000});
    try {
      const input=path.join(dir,'input.rfp'),output=path.join(dir,'output.bcv'),trace=path.join(dir,'all-calls.rft');
      const sourceBytes=generateRigidFixture('pairs-1k');fs.writeFileSync(input,sourceBytes);
      const result=run(binary,[input,'10000',output,trace]);assert.equal(result.status,0,result.stderr);
      const sidecarBytes=fs.readFileSync(output);
      const traceBytes=fs.readFileSync(trace);
      const binding=auditRigidReport({reportBytes:Buffer.from(result.stdout),sidecarBytes,traceBytes,sourceBytes,fixture:'pairs-1k'});
      assert.equal(binding.library,library);
      const checked=run(validator,['--sidecars',input,output,binding.input_sha256,binding.output_sha256]);
      assert.equal(checked.status,0,checked.stderr);assert.equal(JSON.parse(checked.stdout).comparison.pairs_checked,1024);
      const traceChecked=run(validator,['--trace',input,trace,binding.input_sha256,binding.trace_sha256]);
      assert.equal(traceChecked.status,0,traceChecked.stderr);
      assert.equal(JSON.parse(traceChecked.stdout).transforms_checked,10021);
      const checkedTrace=JSON.parse(traceChecked.stdout);
      t.diagnostic(JSON.stringify({library,transforms:checkedTrace.transforms_checked,unique:checkedTrace.unique_transforms_checked,maximum_position_error:checkedTrace.maximum_position_error}));
      const corruptTrace=Buffer.from(traceBytes);corruptTrace.writeFloatLE(10,12+123*64+3*4);fs.writeFileSync(trace,corruptTrace);
      const badTrace=run(validator,['--trace',input,trace,binding.input_sha256,sha256(corruptTrace)]);
      assert.notEqual(badTrace.status,0);assert.equal(badTrace.stdout,'');
      const corrupt=Buffer.from(sidecarBytes);corrupt.writeFloatLE(10,28);fs.writeFileSync(output,corrupt);
      const invalid=run(validator,['--sidecars',input,output,binding.input_sha256,sha256(corrupt)]);
      assert.notEqual(invalid.status,0);assert.equal(invalid.stdout,'');
    } finally {
      assert.equal(path.dirname(path.resolve(dir)),path.resolve(os.tmpdir()));
      assert.ok(path.basename(dir).startsWith('photonmesh-rigid-workload-'));fs.rmSync(dir,{recursive:true,force:true});
    }
  });
}
