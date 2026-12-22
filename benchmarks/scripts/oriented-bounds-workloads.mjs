import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

export const fixtures = { 'cloud-256': 256, 'cloud-4k': 4096 };
export const quality = Object.freeze({ minimumScatterRatio: 1e-5, minimumEigenGapRatio: .04,
  orthogonality: 1e-9, eigenResidualRatio: 1e-8, supportDiagonalRatio: 1e-8 });
export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
export const workloads = JSON.parse(readFileSync(new URL('../oriented-bounds-workloads-v1.json',import.meta.url),'utf8'));
assert.equal(workloads.schema,'photonmesh-oriented-bounds-workloads-1');
assert.deepEqual(workloads.fixtures,fixtures);
assert.deepEqual(workloads.quality,quality);
const dot = (a,b) => a.reduce((sum,value,i) => sum + value*b[i],0);
const norm = a => Math.hypot(...a);
const sub = (a,b) => a.map((value,i) => value-b[i]);
const INPUT_MAGIC = Buffer.from('OBP1');
const TRACE_MAGIC = Buffer.from('OBT1');

export function generateBoundsFixture(fixture) {
  assert.ok(Object.hasOwn(fixtures,fixture), 'unknown bounds fixture');
  const count=fixtures[fixture], bytes=Buffer.alloc(12+count*12);
  bytes.write('OBP1'); bytes.writeBigUInt64LE(BigInt(count),4);
  function coordinate(index,salt) {
    let x=(index^salt)>>>0;
    x^=x>>>16; x=Math.imul(x,0x7feb352d); x^=x>>>15;
    x=Math.imul(x,0x846ca68b); x^=x>>>16;
    return ((x&65535)-32768)/32768;
  }
  const rotation=[[.36,-.48,.8],[.8,.6,0],[-.48,.64,.6]], translation=[.25,-.5,.75];
  for(let i=0;i<count;i++) {
    // Repeat each 17th predecessor to exercise multiplicity without preprocessing.
    const index=i>0&&i%17===0?i-1:i;
    const p=[coordinate(index,0x243f6a88)*3,coordinate(index,0x85a308d3),coordinate(index,0x13198a2e)*.25];
    for(let axis=0;axis<3;axis++) bytes.writeFloatLE(Math.fround(dot(rotation[axis],p)+translation[axis]),12+i*12+axis*4);
  }
  assert.equal(sha256(bytes),workloads.fixture_sha256[fixture],'fixture differs from frozen bytes');
  return bytes;
}

export function decodeBoundsFixture(bytes) {
  assert.ok(bytes.length>=12 && bytes.subarray(0,4).equals(INPUT_MAGIC),'invalid OBP1 header');
  const count=Number(bytes.readBigUInt64LE(4));
  assert.ok(Number.isSafeInteger(count)&&count>=4&&count<=1000000&&bytes.length===12+count*12,'invalid OBP1 length');
  const points=Array.from({length:count},(_,i)=>[0,1,2].map(axis=>bytes.readFloatLE(12+i*12+axis*4)));
  assert.ok(points.every(p=>p.every(Number.isFinite)),'nonfinite input');
  return points;
}

// Neumaier accumulation; no production box/eigen API is used by the oracle.
function sum(values) {
  let total=0,correction=0;
  for(const value of values) {
    const next=total+value;
    correction+=Math.abs(total)>=Math.abs(value)?(total-next)+value:(value-next)+total;
    total=next;
  }
  return total+correction;
}
function eigenvalues(covariance) {
  const a=covariance.map(row=>[...row]);
  for(let step=0;step<64;step++) {
    const [p,q]=[[0,1],[0,2],[1,2]].sort((u,v)=>Math.abs(a[v[0]][v[1]])-Math.abs(a[u[0]][u[1]]))[0];
    if(Math.abs(a[p][q])<=1e-15*Math.max(...a.map((row,i)=>Math.abs(row[i]))))
      return a.map((row,i)=>row[i]).sort((x,y)=>x-y);
    const theta=.5*Math.atan2(2*a[p][q],a[q][q]-a[p][p]), c=Math.cos(theta),s=Math.sin(theta);
    const pp=a[p][p],qq=a[q][q],pq=a[p][q];
    a[p][p]=c*c*pp-2*c*s*pq+s*s*qq;
    a[q][q]=s*s*pp+2*c*s*pq+c*c*qq;
    a[p][q]=a[q][p]=0;
    const r=3-p-q, rp=a[r][p],rq=a[r][q];
    a[r][p]=a[p][r]=c*rp-s*rq;
    a[r][q]=a[q][r]=s*rp+c*rq;
  }
  throw new Error('reference covariance eigensolve did not converge');
}
export function prepareBoundsReference(points) {
  const center=[0,1,2].map(axis=>sum(points.map(p=>p[axis]))/points.length);
  const delta=points.map(p=>sub(p,center));
  const covariance=[0,1,2].map(i=>[0,1,2].map(j=>sum(delta.map(p=>p[i]*p[j]))/points.length));
  const eigen=eigenvalues(covariance), maximum=eigen[2];
  assert.ok(maximum>0 && eigen[0]/maximum>quality.minimumScatterRatio,'fixture lacks full-dimensional conditioning');
  assert.ok(Math.min(eigen[1]-eigen[0],eigen[2]-eigen[1])/maximum>quality.minimumEigenGapRatio,'fixture has ambiguous PCA eigenspaces');
  const minimum=[Infinity,Infinity,Infinity], maxima=[-Infinity,-Infinity,-Infinity];
  for(const p of points) for(let axis=0;axis<3;axis++) {minimum[axis]=Math.min(minimum[axis],p[axis]);maxima[axis]=Math.max(maxima[axis],p[axis]);}
  return { points,covariance,eigenvalues:eigen,diagonal:norm(sub(maxima,minimum)) };
}

export function validateBounds(values, reference) {
  assert.ok(values.length===15&&values.every(Number.isFinite),'nonfinite or malformed box');
  const center=values.slice(0,3),axes=[values.slice(3,6),values.slice(6,9),values.slice(9,12)],half=values.slice(12);
  assert.ok(half.every(value=>value>=0),'negative half extent');
  for(let i=0;i<3;i++) for(let j=0;j<3;j++)
    assert.ok(Math.abs(dot(axes[i],axes[j])-(i===j?1:0))<=quality.orthogonality,'nonorthonormal axes');
  let maxEigenResidual=0;
  for(const axis of axes) {
    const product=reference.covariance.map(row=>dot(row,axis)), lambda=dot(axis,product);
    const residual=norm(product.map((value,i)=>value-lambda*axis[i]));
    maxEigenResidual=Math.max(maxEigenResidual,residual);
    assert.ok(residual<=quality.eigenResidualRatio*reference.eigenvalues[2],'box is not aligned to PCA eigenvectors');
  }
  const minimum=[Infinity,Infinity,Infinity],maximum=[-Infinity,-Infinity,-Infinity];
  for(const point of reference.points) for(let axis=0;axis<3;axis++) {
    const projection=dot(point,axes[axis]);
    minimum[axis]=Math.min(minimum[axis],projection);maximum[axis]=Math.max(maximum[axis],projection);
  }
  const tolerance=quality.supportDiagonalRatio*reference.diagonal;
  let maximumSupportError=0;
  for(let axis=0;axis<3;axis++) {
    const mid=dot(center,axes[axis]);
    const error=Math.max(Math.abs(mid-half[axis]-minimum[axis]),Math.abs(mid+half[axis]-maximum[axis]));
    maximumSupportError=Math.max(maximumSupportError,error);
    assert.ok(error<=tolerance,'box is not a tight enclosing support box');
  }
  return { maximumSupportError,maxEigenResidual };
}

export function validateBoundsTrace(sourceBytes, traceBytes) {
  assert.ok(traceBytes.length>=12&&traceBytes.subarray(0,4).equals(TRACE_MAGIC),'invalid OBT1 header');
  const count=Number(traceBytes.readBigUInt64LE(4));
  assert.ok(count>=1&&count<=10021&&traceBytes.length===12+count*120,'invalid OBT1 length');
  const reference=prepareBoundsReference(decodeBoundsFixture(sourceBytes));
  const seen=new Set(); let maximumSupportError=0,maxEigenResidual=0;
  for(let i=0;i<count;i++) {
    const bytes=traceBytes.subarray(12+i*120,12+(i+1)*120), identity=bytes.toString('hex');
    if(seen.has(identity)) continue; // Identical typed bytes have identical geometry.
    seen.add(identity);
    const result=validateBounds(Array.from({length:15},(_,j)=>bytes.readDoubleLE(j*8)),reference);
    maximumSupportError=Math.max(maximumSupportError,result.maximumSupportError);
    maxEigenResidual=Math.max(maxEigenResidual,result.maxEigenResidual);
  }
  return { schema:'photonmesh-oriented-bounds-validation-1',input_sha256:sha256(sourceBytes),trace_sha256:sha256(traceBytes),
    outputs_checked:count,unique_outputs_checked:seen.size,points:reference.points.length,maximumSupportError,maxEigenResidual,
    covariance_eigenvalues:reference.eigenvalues,quality };
}

// Timing/typed-output binding is a separate gate from geometric equivalence.
// Screens may explicitly request fewer samples; publication requires 10,000.
export const RICH_PCA_TIMED_SCOPE='full-rich-point-pca-build-and-constant-size-output-conversion';
export function requireRichPcaObservation(report) {
  assert.equal(report.library,'photonmesh');
  assert.equal(report.geometry_only,false);
  assert.equal(report.rich_output_observed,true,'current rich PCA A/B requires complete output observation in both producers');
  assert.equal(report.timed_scope,RICH_PCA_TIMED_SCOPE);
}

export function auditBoundsReport({report,reportBytes,sourceBytes,traceBytes,fixture,samples=10000}) {
  assert.ok(Buffer.isBuffer(reportBytes),'exact raw report bytes are required');
  assert.deepEqual(report,JSON.parse(reportBytes.toString('utf8')),'report differs from raw report bytes');
  assert.ok(sourceBytes.equals(generateBoundsFixture(fixture)),'not the frozen bounds fixture');
  assert.equal(report.schema,'photonmesh-oriented-bounds-screen-1');
  assert.ok(['photonmesh','trueform','meshlib'].includes(report.library));
  assert.equal(report.evidence_status,'development-not-certified');
  assert.equal(report.scope,'full-dimensional-point-pca-box-geometry-only');
  if(Object.hasOwn(report,'rich_output_observed')) {
    assert.equal(typeof report.rich_output_observed,'boolean');
    if(report.rich_output_observed) requireRichPcaObservation(report);
  }
  if(report.library==='meshlib') {
    assert.equal(report.timed_scope,'native-point-pca-plus-adapter-tight-projection');
    assert.equal(report.adapter_owned_projection,true);
  } else if(report.library==='photonmesh' && report.geometry_only===true) {
    assert.equal(report.timed_scope,'fresh-geometry-only-point-pca-build-and-constant-size-output-conversion');
  } else if(report.library==='photonmesh' && report.rich_output_observed===true) {
    assert.equal(report.timed_scope,RICH_PCA_TIMED_SCOPE);
  } else {
    assert.equal(report.timed_scope,'full-native-point-pca-build-and-constant-size-output-conversion');
  }
  assert.equal(report.input_format,'OBP1-count-u64-points-f32le-v1');
  assert.equal(report.output_format,'OBT1-count-u64-boxes-15-f64le-v1');
  assert.equal(report.output_layout,'center-xyz-axes-axis-major-xyz-half-extents-xyz');
  assert.equal(report.validation,'all-call-finite-nonnegative-extents-trace-v1');
  assert.ok(Number.isInteger(samples)&&samples>=1&&samples<=10000);
  assert.equal(report.count,fixtures[fixture]);
  assert.equal(report.samples,samples);assert.equal(report.warmup,20);assert.equal(report.threads,16);
  assert.equal(report.trace_count,samples+21);assert.equal(report.outputs_checked,samples+21);
  assert.ok(traceBytes.length===12+(samples+21)*120&&traceBytes.subarray(0,4).equals(TRACE_MAGIC),'wrong trace size or header');
  assert.equal(traceBytes.readBigUInt64LE(4),BigInt(samples+21));
  assert.equal(report.input_sha256,sha256(sourceBytes));assert.equal(report.trace_sha256,sha256(traceBytes));
  assert.ok(Array.isArray(report.warm_ms)&&report.warm_ms.length===samples);
  assert.ok([report.one_shot_ms,...report.warm_ms].every(value=>Number.isFinite(value)&&value>0));
  assert.ok(Number.isFinite(report.preparation_ms)&&report.preparation_ms>=0);
  return { fixture,samples,report_sha256:sha256(reportBytes),
    input_sha256:report.input_sha256,trace_sha256:report.trace_sha256 };
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    const [mode,input,output,...extra]=process.argv.slice(2);
    assert.ok(input&&output&&!extra.length,'usage: oriented-bounds-workloads.mjs generate FIXTURE OUTPUT.obp | validate INPUT.obp TRACE.obt');
    if(mode==='generate') {
      const bytes=generateBoundsFixture(input);
      const reference=prepareBoundsReference(decodeBoundsFixture(bytes));
      writeFileSync(output,bytes,{flag:'wx'});
      console.log(JSON.stringify({fixture:input,sha256:sha256(bytes),count:reference.points.length,eigenvalues:reference.eigenvalues}));
    } else {
      assert.equal(mode,'validate');
      console.log(JSON.stringify(validateBoundsTrace(readFileSync(input),readFileSync(output))));
    }
  } catch(error) {console.error(error.message);process.exitCode=1;}
}
