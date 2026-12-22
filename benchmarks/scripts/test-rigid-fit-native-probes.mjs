// Run native correctness probes serially. No timings or feature-matrix rows.
import assert from 'node:assert/strict';
import test from 'node:test';
import {spawnSync} from 'node:child_process';
const binaries=[process.env.PHOTONMESH_RIGID_FIT_PROBE,process.env.TRUEFORM_RIGID_FIT_PROBE];
const enabled=binaries.every(Boolean);
const validator=process.env.PHOTONMESH_RIGID_FIT_VALIDATOR;
const identity=[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
const f=Math.fround;
const apply=(m,p)=>[0,1,2].map(r=>m[r*4]*p[0]+m[r*4+1]*p[1]+m[r*4+2]*p[2]+m[r*4+3]);
const input=(source,target)=>`${source.length}\n`+source.map((p,i)=>[...p,...target[i]].join(' ')).join('\n');
function run(binary,source,target) {
 const result=spawnSync(binary,[],{input:input(source,target),encoding:'utf8',windowsHide:true,timeout:30000});
 assert.equal(result.status,0,result.stderr);
 const report=JSON.parse(result.stdout);
 assert.equal(report.schema,'photonmesh-rigid-fit-probe-1');
 assert.equal(report.matrix_layout,'row-major-f32');
 assert.equal(report.count,source.length);
 assert.equal(report.matrix.length,16);
 assert.ok(report.matrix.every(Number.isFinite));
 return report.matrix;
}
function proper(m) {
 const d=m[0]*(m[5]*m[10]-m[6]*m[9])-m[1]*(m[4]*m[10]-m[6]*m[8])+m[2]*(m[4]*m[9]-m[5]*m[8]);
 let error=0;
 for(let i=0;i<3;i++)for(let j=0;j<3;j++)error=Math.max(error,Math.abs([0,1,2].reduce((s,k)=>s+m[k*4+i]*m[k*4+j],0)-(i===j?1:0)));
 return Math.abs(d-1)<=2e-5&&error<=2e-5&&m.slice(12).every((v,i)=>v===(i===3?1:0));
}
const base=[[-3,-1,0],[2,0,-1],[0,4,2],[1,-2,3],[-2,1,-4],[4,3,1],[-1,-3,-2],[2,-1,1]];
const c=Math.cos(.63),s=Math.sin(.63);
const axis=[2/3,1/3,2/3];
const general=identity.map((v,i)=>{
 const row=Math.floor(i/4),col=i%4;
 if(row>=3||col>=3)return v;
 const skew=[[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]];
 return (row===col?c:0)+(1-c)*axis[row]*axis[col]+s*skew[row][col];
});
general[3]=.3;general[7]=-.4;general[11]=.7;
const transforms=[identity,[1,0,0,2,0,1,0,-3,0,0,1,.5,0,0,0,1],
 [0,-1,0,1,1,0,0,-2,0,0,1,3,0,0,0,1],
 [c,-s,0,.25,s,c,0,-.75,0,0,1,1.5,0,0,0,1],general];
for(const scale of [.125,1,8])for(const [index,expected] of transforms.entries()) {
 test(`paired rigid fit scale=${scale} transform=${index}`,{skip:!enabled},()=>{
  const source=base.map(p=>p.map(v=>f(v*scale)));
  const target=source.map(p=>apply(expected,p).map(f));
  const matrices=binaries.map(binary=>run(binary,source,target));
  for(const matrix of matrices) {
   assert.ok(proper(matrix),'output must be a proper rigid transform');
   matrix.forEach((v,i)=>assert.ok(Math.abs(v-expected[i])<=2e-5*Math.max(1,scale),`matrix[${i}] ${v} != ${expected[i]}`));
   source.forEach((p,i)=>assert.ok(Math.hypot(...apply(matrix,p).map((v,k)=>v-target[i][k]))<=2e-5*Math.max(1,scale),'paired residual exceeds fixed bound'));
   if(validator) {
    const result=spawnSync(validator,[],{input:JSON.stringify({source,target,expected,matrix}),encoding:'utf8',windowsHide:true,timeout:30000});
    assert.equal(result.status,0,result.stderr);
    const validation=JSON.parse(result.stdout);
    assert.equal(validation.contract,'known-rigid-pairs-f32-conditioned-diagonal-v1');
    assert.equal(validation.pairs_checked,source.length);
   }
  }
  matrices[0].forEach((v,i)=>assert.ok(Math.abs(v-matrices[1][i])<=2e-5*Math.max(1,scale)));
 });
}
test('reflected anisotropic pairs select the known closest proper rotation',{skip:!enabled},()=>{
 const source=[[3,0,0],[-3,0,0],[0,2,0],[0,-2,0],[0,0,1],[0,0,-1]];
 const target=source.map(([x,y,z])=>[-x,y,z]);
 const expected=[-1,0,0,0,0,1,0,0,0,0,-1,0,0,0,0,1];
 for(const binary of binaries){const matrix=run(binary,source,target);assert.ok(proper(matrix));matrix.forEach((v,i)=>assert.ok(Math.abs(v-expected[i])<=2e-5));}
});
test('independent validator rejects false transforms and rank-deficient inputs',{skip:!validator},()=>{
 const source=base.map(p=>p.map(f)),target=source;
 const shifted=[...identity];shifted[3]=.1;
 const reflected=[...identity];reflected[0]=-1;
 const rankTwo=[...identity];rankTwo[10]=0;
 const planar=source.map(([x,y])=>[x,y,0]);
 const malformed=[{source,target,expected:identity,matrix:shifted},
  {source,target,expected:identity,matrix:reflected},
  {source:planar,target:planar,expected:identity,matrix:rankTwo},
  {source:planar,target:planar,expected:identity,matrix:identity},
  {source,target,expected:identity,matrix:identity,untrusted_tolerance:100}];
 for(const payload of malformed){const result=spawnSync(validator,[],{input:JSON.stringify(payload),encoding:'utf8',windowsHide:true,timeout:30000});assert.equal(result.error,undefined);assert.notEqual(result.status,0);assert.equal(result.stdout,'');}
});
test('malformed, nonfinite, truncated and trailing input fails without JSON',{skip:!enabled},()=>{
 const good=input(base,base);
 for(const binary of binaries)for(const invalid of ['', '2', '-3', '4097', '3 0 0',good+' extra',good.replace('-3','NaN'),good.replace('-3','inf'),good.replace('-3','1e999')]){
  const result=spawnSync(binary,[],{input:invalid,encoding:'utf8',windowsHide:true,timeout:30000});
  assert.equal(result.error,undefined);
  assert.notEqual(result.status,0);assert.equal(result.stdout,'');
 }
});
test('rank-deficient native behavior is diagnosed, not admitted for timing',{skip:!enabled},t=>{
 for(const [name,source] of [['planar',[[-2,-1,0],[3,-1,0],[0,4,0],[1,1,0]]],['collinear',[[-2,0,0],[0,0,0],[3,0,0]]]]){
  const outcomes=binaries.map(binary=>{
   const r=spawnSync(binary,[],{input:input(source,source),encoding:'utf8',windowsHide:true,timeout:30000});
   assert.equal(r.error,undefined);
   if(r.status!==0)return {status:'rejected',error:r.stderr.trim()};
   const m=JSON.parse(r.stdout).matrix;
   return {status:proper(m)?'proper':'not-proper',matrix:m};
  });
  t.diagnostic(JSON.stringify({name,outcomes,performance_admitted:false}));
 }
});
