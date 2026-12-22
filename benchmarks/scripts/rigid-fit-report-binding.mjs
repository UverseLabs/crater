// Exact byte/report binding, not geometry certification or a matrix fragment.
import assert from 'node:assert/strict';
import {auditRigidFixture,sha256,workloads} from './rigid-fit-workloads.mjs';

export function auditRigidReport({reportBytes,sidecarBytes,traceBytes,sourceBytes,fixture}) {
  const input=auditRigidFixture(sourceBytes,fixture),report=JSON.parse(reportBytes);
  assert.equal(report.schema,'photonmesh-rigid-fit-screen-1');
  assert.equal(report.evidence_status,'development-not-certified');
  assert.ok(['photonmesh','trueform'].includes(report.library));
  assert.equal(report.count,input.count);
  assert.equal(report.input_format,workloads.input_format);
  assert.equal(report.input_sha256,input.input_sha256);
  assert.equal(report.output_kind,workloads.output_kind);
  assert.equal(report.matrix_layout,'row-major-f32');
  assert.equal(report.samples,workloads.timing_protocol.warm_samples);
  assert.equal(report.warmup,workloads.timing_protocol.warmup_samples);
  assert.equal(report.threads,workloads.timing_protocol.threads);
  assert.equal(report.outputs_checked,1+report.warmup+report.samples);
  assert.equal(report.validation,'all-call-finite-trace-v1');
  assert.ok(Buffer.isBuffer(traceBytes),'all-call output trace is required');
  assert.equal(report.trace_count,report.outputs_checked);
  assert.equal(traceBytes.length,12+report.trace_count*64);
  assert.equal(traceBytes.toString('ascii',0,4),'RFT1');
  assert.equal(traceBytes.readBigUInt64LE(4),BigInt(report.trace_count));
  assert.equal(report.trace_sha256,sha256(traceBytes));
  for(let i=12;i<traceBytes.length;i+=4) assert.ok(Number.isFinite(traceBytes.readFloatLE(i)));
  assert.ok(Array.isArray(report.warm_ms));
  assert.equal(report.warm_ms.length,report.samples);
  assert.ok([report.one_shot_ms,...report.warm_ms].every(v=>typeof v==='number'&&Number.isFinite(v)&&v>0));
  assert.ok(typeof report.preparation_ms==='number'&&Number.isFinite(report.preparation_ms)&&report.preparation_ms>=0);
  assert.equal(sidecarBytes.length,80);
  assert.equal(sidecarBytes.toString('ascii',0,4),'BCV1');
  assert.equal(sidecarBytes.readUInt32LE(4),14);
  assert.equal(sidecarBytes.readBigUInt64LE(8),1n);
  assert.equal(report.output_sidecar_sha256,sha256(sidecarBytes));
  assert.equal(report.output_exact_sha256,sha256(sidecarBytes.subarray(8)));
  assert.ok(traceBytes.subarray(traceBytes.length-64).equals(sidecarBytes.subarray(16)), 'final output differs from last traced call');
  assert.ok(Array.isArray(report.matrix));assert.equal(report.matrix.length,16);
  report.matrix.forEach((v,i)=>{
    assert.ok(typeof v==='number'&&Number.isFinite(v));
    assert.ok(Object.is(Math.fround(v),sidecarBytes.readFloatLE(16+i*4)),'matrix differs from actual typed output');
  });
  return {...input,library:report.library,report_sha256:sha256(reportBytes),
    output_sha256:sha256(sidecarBytes),trace_sha256:sha256(traceBytes),output_exact_sha256:report.output_exact_sha256};
}
