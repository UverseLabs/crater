import assert from 'node:assert/strict';
import { test } from 'node:test';
import { auditBoundsReport, decodeBoundsFixture, fixtures, generateBoundsFixture, prepareBoundsReference,
  requireRichPcaObservation, RICH_PCA_TIMED_SCOPE, sha256, validateBounds, validateBoundsTrace } from './oriented-bounds-workloads.mjs';

const points=[[3,0,0],[-3,0,0],[0,2,0],[0,-2,0],[0,0,1],[0,0,-1]];
const box=[0,0,0, 1,0,0, 0,1,0, 0,0,1, 3,2,1];
function inputBytes(points) {
  const bytes=Buffer.alloc(12+points.length*12);
  bytes.write('OBP1');bytes.writeBigUInt64LE(BigInt(points.length),4);
  points.flat().forEach((value,i)=>bytes.writeFloatLE(value,12+i*4));
  return bytes;
}
function traceBytes(outputs) {
  const bytes=Buffer.alloc(12+outputs.length*120);
  bytes.write('OBT1');bytes.writeBigUInt64LE(BigInt(outputs.length),4);
  outputs.flat().forEach((value,i)=>bytes.writeDoubleLE(value,12+i*8));
  return bytes;
}
function reportInput(report) {
  const reportBytes=Buffer.from(JSON.stringify(report));
  return {report:JSON.parse(reportBytes.toString('utf8')),reportBytes};
}
test('frozen generator preserves f32 multiplicity and separated PCA eigenspaces',()=>{
  for(const [fixture,count] of Object.entries(fixtures)) {
    const bytes=generateBoundsFixture(fixture),points=decodeBoundsFixture(bytes);
    assert.equal(points.length,count);
    assert.ok(bytes.equals(generateBoundsFixture(fixture)));
    for(let index=17;index<count;index+=17) assert.deepEqual(points[index],points[index-1]);
    assert.ok(prepareBoundsReference(points).eigenvalues.every(value=>value>0));
  }
});
test('box validation is independent of PCA axis signs and permutations',()=>{
  const reference=prepareBoundsReference(points);
  assert.equal(validateBounds(box,reference).maximumSupportError,0);
  const changed=[0,0,0, 0,0,-1, -1,0,0, 0,1,0, 1,3,2];
  assert.equal(validateBounds(changed,reference).maximumSupportError,0);
});
test('invalid, loose, shrunken, displaced and non-PCA boxes are rejected',()=>{
  const reference=prepareBoundsReference(points);
  for(const [index,value] of [[0,NaN],[3,Infinity],[12,-1],[12,3.01],[12,2.99],[0,.01],[3,1.01]]) {
    const changed=[...box];changed[index]=value;
    assert.throws(()=>validateBounds(changed,reference));
  }
  const c=Math.SQRT1_2;
  assert.throws(()=>validateBounds([0,0,0, c,c,0, -c,c,0, 0,0,1, 4,4,1],reference),/PCA eigenvectors/);
});
test('planar, repeated and tied-eigenspace fixtures are not silently certified',()=>{
  for(const invalid of [Array(4).fill([1,1,1]),points.map(p=>[p[0],p[1],0]),
    [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]])
    assert.throws(()=>prepareBoundsReference(invalid));
});
test('all trace outputs, including first and last, are checked',()=>{
  const source=inputBytes(points),trace=traceBytes([box,box,box]);
  const valid=validateBoundsTrace(source,trace);
  assert.equal(valid.outputs_checked,3);assert.equal(valid.unique_outputs_checked,1);
  for(const index of [0,1,2]) {
    const changed=Buffer.from(trace);changed.writeDoubleLE(.01,12+index*120);
    assert.throws(()=>validateBoundsTrace(source,changed),/tight enclosing support/);
  }
});
test('typed input and output bounds reject malformed or nonfinite buffers',()=>{
  const source=inputBytes(points),trace=traceBytes([box]);
  for(const bytes of [source.subarray(0,5),source.subarray(0,-1),Buffer.concat([source,Buffer.alloc(1)])])
    assert.throws(()=>decodeBoundsFixture(bytes));
  const bad=Buffer.from(source);bad.writeFloatLE(NaN,12);
  assert.throws(()=>decodeBoundsFixture(bad));
  for(const bytes of [trace.subarray(0,5),trace.subarray(0,-1),Buffer.concat([trace,Buffer.alloc(1)])])
    assert.throws(()=>validateBoundsTrace(source,bytes));
  for(let index=0;index<4;index++) {
    const badSource=Buffer.from(source);badSource[index]|=0x80;
    assert.throws(()=>decodeBoundsFixture(badSource),/invalid OBP1 header/);
    assert.throws(()=>validateBoundsTrace(badSource,trace),/invalid OBP1 header/);
    const badTrace=Buffer.from(trace);badTrace[index]|=0x80;
    assert.throws(()=>validateBoundsTrace(source,badTrace),/invalid OBT1 header/);
  }
});

test('run binding rejects truncated traces, incomplete timing arrays and wrong scope',()=>{
  const sourceBytes=generateBoundsFixture('cloud-256'),trace=traceBytes(Array(22).fill(box));
  const report={schema:'photonmesh-oriented-bounds-screen-1',library:'photonmesh',evidence_status:'development-not-certified',
    scope:'full-dimensional-point-pca-box-geometry-only',timed_scope:'full-native-point-pca-build-and-constant-size-output-conversion',
    input_format:'OBP1-count-u64-points-f32le-v1',output_format:'OBT1-count-u64-boxes-15-f64le-v1',
    output_layout:'center-xyz-axes-axis-major-xyz-half-extents-xyz',validation:'all-call-finite-nonnegative-extents-trace-v1',
    count:256,samples:1,warmup:20,threads:16,trace_count:22,outputs_checked:22,
    input_sha256:sha256(sourceBytes),trace_sha256:sha256(trace),warm_ms:[1],one_shot_ms:1,preparation_ms:0};
  const options={...reportInput(report),sourceBytes,traceBytes:trace,fixture:'cloud-256',samples:1};
  assert.equal(auditBoundsReport(options).samples,1);
  assert.equal(auditBoundsReport(options).report_sha256,sha256(options.reportBytes));
  const observed={...report,geometry_only:false,rich_output_observed:true,timed_scope:RICH_PCA_TIMED_SCOPE};
  requireRichPcaObservation(observed);
  assert.equal(auditBoundsReport({...options,...reportInput(observed)}).samples,1);
  assert.throws(()=>requireRichPcaObservation(report));
  for(const change of [{rich_output_observed:false},{rich_output_observed:'true'},
    {rich_output_observed:1},{geometry_only:true},{geometry_only:undefined},
    {library:'trueform'},{timed_scope:report.timed_scope}]) {
    assert.throws(()=>requireRichPcaObservation({...observed,...change}));
    if(change.rich_output_observed!==false) {
      assert.throws(()=>auditBoundsReport({...options,...reportInput({...observed,...change})}));
    }
  }
  // Preserve native stdout formatting, including CRLF, in the evidence hash.
  const formatted=Buffer.from(`${JSON.stringify(report,null,2).replaceAll('\n','\r\n')}\r\n`);
  const formattedHash=auditBoundsReport({...options,reportBytes:formatted}).report_sha256;
  assert.equal(formattedHash,sha256(formatted));
  assert.notEqual(formattedHash,auditBoundsReport(options).report_sha256);
  for(const reportBytes of [undefined,options.reportBytes.toString('utf8'),Buffer.from('{invalid')])
    assert.throws(()=>auditBoundsReport({...options,reportBytes}));
  assert.throws(()=>auditBoundsReport({...options,report:{...report,one_shot_ms:2}}),/differs from raw report bytes/);
  assert.throws(()=>auditBoundsReport({...options,reportBytes:Buffer.from(JSON.stringify({...report,one_shot_ms:2}))}),/differs from raw report bytes/);
  assert.throws(()=>auditBoundsReport({...options,samples:10000}));
  for(const change of [{samples:2},{warmup:0},{threads:1},{count:100},{trace_count:1},{outputs_checked:1},
    {warm_ms:[]},{warm_ms:[NaN]},{one_shot_ms:0},{input_sha256:'fake'},{trace_sha256:'fake'},{scope:'prepared-only'}])
    assert.throws(()=>auditBoundsReport({...options,...reportInput({...report,...change})}));
  const shortened=traceBytes([box]);
  assert.throws(()=>auditBoundsReport({...options,traceBytes:shortened,...reportInput({...report,trace_sha256:sha256(shortened)})}));
  for(let index=0;index<4;index++) {
    const changed=Buffer.from(trace);changed[index]|=0x80;
    assert.throws(()=>auditBoundsReport({...options,traceBytes:changed,
      ...reportInput({...report,trace_sha256:sha256(changed)})}),/wrong trace size or header/);
  }
  // Binding alone is not geometric validation: the axis-aligned fake trace is rejected by the oracle.
  assert.throws(()=>validateBoundsTrace(sourceBytes,trace),/PCA eigenvectors/);
});
