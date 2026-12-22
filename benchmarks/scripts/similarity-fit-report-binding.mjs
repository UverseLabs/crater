// Exact byte/report binding; independent geometry checks are performed by the Rust validator.
import assert from 'node:assert/strict';
import {auditSimilarityFixture,sha256,workloads} from './similarity-fit-workloads.mjs';

export function auditSimilarityReport({reportBytes,sidecarBytes,traceBytes,sourceBytes,fixture}) {
  const input=auditSimilarityFixture(sourceBytes,fixture),report=JSON.parse(reportBytes);
  assert.equal(report.schema,'photonmesh-similarity-fit-screen-1');
  assert.equal(report.evidence_status,'development-not-certified');
  assert.ok(['photonmesh','trueform'].includes(report.library));
  if(report.library==='trueform')
    assert.equal(report.source_representation,'uniform-frame-sqrt-count-local-divided-v1');
  else
    assert.equal(report.source_representation,undefined);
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
  for(let offset=12;offset<traceBytes.length;offset+=4)
    assert.ok(Number.isFinite(traceBytes.readFloatLE(offset)));
  assert.ok(Array.isArray(report.warm_ms));
  assert.equal(report.warm_ms.length,report.samples);
  assert.ok([report.one_shot_ms,...report.warm_ms].every(value=>
    typeof value==='number'&&Number.isFinite(value)&&value>0));
  assert.ok(typeof report.preparation_ms==='number'&&Number.isFinite(report.preparation_ms)&&report.preparation_ms>=0);
  assert.equal(sidecarBytes.length,80);
  assert.equal(sidecarBytes.toString('ascii',0,4),'BCV1');
  assert.equal(sidecarBytes.readUInt32LE(4),14);
  assert.equal(sidecarBytes.readBigUInt64LE(8),1n);
  assert.equal(report.output_sidecar_sha256,sha256(sidecarBytes));
  assert.equal(report.output_exact_sha256,sha256(sidecarBytes.subarray(8)));
  assert.ok(traceBytes.subarray(traceBytes.length-64).equals(sidecarBytes.subarray(16)),
    'final output differs from last traced call');
  assert.ok(Array.isArray(report.matrix));
  assert.equal(report.matrix.length,16);
  report.matrix.forEach((value,index)=>{
    assert.ok(typeof value==='number'&&Number.isFinite(value));
    assert.ok(Object.is(Math.fround(value),sidecarBytes.readFloatLE(16+index*4)),
      'matrix differs from actual typed output');
  });
  return {...input,library:report.library,report_sha256:sha256(reportBytes),
    output_sha256:sha256(sidecarBytes),trace_sha256:sha256(traceBytes),
    output_exact_sha256:report.output_exact_sha256};
}
