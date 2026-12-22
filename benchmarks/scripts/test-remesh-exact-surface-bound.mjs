import assert from 'node:assert/strict';
import {test} from 'node:test';
import {exactPointWithinTriangle,certifyDirectedSurfaceBound,replayDirectedSurfaceBound} from './remesh-exact-surface-bound.mjs';
const triangle={positions:[[0,0,0],[1,0,0],[0,1,0]],triangles:[[0,1,2]]};
test('exact plane/edge/corner and degenerate rational distance predicates',()=>{
 const t=[[0n,0n,0n],[2n,0n,0n],[0n,2n,0n]];
 assert.equal(exactPointWithinTriangle([1n,1n,3n],t,9n),true);
 assert.equal(exactPointWithinTriangle([1n,1n,3n],t,8n),false);
 assert.equal(exactPointWithinTriangle([2n,2n,0n],t,2n),true);
 assert.equal(exactPointWithinTriangle([2n,2n,0n],t,1n),false);
 assert.equal(exactPointWithinTriangle([-2n,0n,0n],t,4n),true);
 assert.equal(exactPointWithinTriangle([1n,1n,0n],[[0n,0n,0n],[1n,0n,0n],[2n,0n,0n]],1n),true);
 assert.equal(exactPointWithinTriangle([0n,0n,2n],Array(3).fill([0n,0n,0n]),4n),true);
});
test('parallel triangles certify exact threshold equality, not next lower f32',()=>{
 const shifted={...triangle,positions:triangle.positions.map(p=>[p[0],p[1],3])};
 for(const [a,b] of [[triangle,shifted],[shifted,triangle]]) {
  const proof=certifyDirectedSurfaceBound(a,b,3,{maxDepth:0});assert.equal(proof.proved,true);
  assert.equal(replayDirectedSurfaceBound(a,b,3,proof),true);
  const nextLower=3-2**-22;
  assert.equal(Math.fround(nextLower),nextLower);
  assert.equal(certifyDirectedSurfaceBound(a,b,nextLower,{maxDepth:0}).proved,false);
 }
});
test('same target facet is mandatory even when all three corners touch different facets',()=>{
 const points={positions:triangle.positions,triangles:[[0,0,0],[1,1,1],[2,2,2]]};
 assert.equal(certifyDirectedSurfaceBound(triangle,points,0,{maxDepth:1}).proved,false);
});
test('one direction containment does not prove the reverse bound',()=>{
 const small={...triangle,positions:triangle.positions.map(p=>p.map(x=>x*.5))};
 assert.equal(certifyDirectedSurfaceBound(small,triangle,0,{maxDepth:0}).proved,true);
 assert.equal(certifyDirectedSurfaceBound(triangle,small,0,{maxDepth:1}).proved,false);
});
test('noncoplanar diagonal flip cannot pass from unchanged vertices',()=>{
 const old={positions:[[0,0,0],[1,0,0],[1,1,1],[0,1,0]],triangles:[[0,1,2],[0,2,3]]};
 const flipped={positions:old.positions,triangles:[[0,1,3],[1,2,3]]};
 assert.equal(certifyDirectedSurfaceBound(old,flipped,0,{maxDepth:1}).proved,false);
 assert.equal(certifyDirectedSurfaceBound(flipped,old,0,{maxDepth:1}).proved,false);
});
test('identical coplanar surfaces may remain inconclusive under different triangulation',()=>{
 const square={positions:[[0,0,0],[1,0,0],[1,1,0],[0,1,0]],triangles:[[0,1,2],[0,2,3]]};
 const flipped={positions:square.positions,triangles:[[0,1,3],[1,2,3]]};
 const proof=certifyDirectedSurfaceBound(square,flipped,0,{maxDepth:2});
 assert.equal(proof.proved,false);assert.equal(proof.reason,'depth-or-candidate-limit');
 assert.deepEqual(proof.cover,[]);
});
test('candidate omission can only be inconclusive; a selected positive cover replays exactly',()=>{
 const target={positions:[...triangle.positions,[1,1,0]],triangles:[[0,1,3],[0,1,2]]};
 const missed=certifyDirectedSurfaceBound(triangle,target,0,{maxDepth:0,candidateCount:1});
 assert.equal(missed.proved,false);assert.deepEqual(missed.cover,[]);
 const found=certifyDirectedSurfaceBound(triangle,target,0,{maxDepth:0,candidateCount:2});
 assert.equal(found.proved,true);replayDirectedSurfaceBound(triangle,target,0,found);
 const reordered={...target,triangles:[...target.triangles].reverse()};
 const reorderedProof=certifyDirectedSurfaceBound(triangle,reordered,0,{maxDepth:0,candidateCount:1});
 assert.equal(reorderedProof.proved,true);replayDirectedSurfaceBound(triangle,reordered,0,reorderedProof);
});
test('subdivision coverage replays and cannot omit, overlap or corrupt leaves',()=>{
 const split={positions:[...triangle.positions,[.5,0,0],[.5,.5,0],[0,.5,0]],triangles:[[0,3,5],[3,1,4],[5,4,2],[3,4,5]]};
 const proof=certifyDirectedSurfaceBound(triangle,split,0,{maxDepth:1});assert.equal(proof.proved,true);
 assert.equal(proof.cover.length,4);assert.equal(proof.visited,5);replayDirectedSurfaceBound(triangle,split,0,proof);
 const missing=structuredClone(proof);missing.cover.pop();assert.throws(()=>replayDirectedSurfaceBound(triangle,split,0,missing));
 const duplicate=structuredClone(proof);duplicate.cover.push(duplicate.cover[0]);assert.throws(()=>replayDirectedSurfaceBound(triangle,split,0,duplicate));
 const wrong=structuredClone(proof);wrong.cover[0].target_face=3;assert.throws(()=>replayDirectedSurfaceBound(triangle,split,0,wrong));
 const overlap=structuredClone(proof);overlap.cover.push({source_face:0,path:'',target_face:0});assert.throws(()=>replayDirectedSurfaceBound(triangle,split,0,overlap));
});
test('exact subnormal and large f32 surfaces certify without floating acceptance',()=>{
 for(const scale of [2**-149,1,2**120])for(const offset of [0,32*scale]) {
  const mesh={...triangle,positions:triangle.positions.map(p=>p.map(x=>Math.fround(x*scale+offset)))};
  const proof=certifyDirectedSurfaceBound(mesh,mesh,-0,{maxDepth:2});assert.equal(proof.proved,true);
  replayDirectedSurfaceBound(mesh,mesh,0,proof);
 }
 const max=3.4028234663852886e38;
 const large={positions:[[max,0,0],[0,max,0],[0,0,max]],triangles:[[0,1,2]]};
 assert.equal(certifyDirectedSurfaceBound(large,large,0,{maxDepth:0}).proved,true);
});
test('bounded work and malformed inputs never become successful certificates',()=>{
 const shifted={...triangle,positions:triangle.positions.map(p=>[p[0],p[1],1])};
 const duplicated={...triangle,triangles:[[0,1,2],[0,1,2]]};
 for(const [target,options] of [[shifted,{maxNodes:1}],[triangle,{maxEvaluations:1}],
  [duplicated,{maxOrderingEvaluations:1}],[duplicated,{maxBoxEvaluations:1}]]) {
  const proof=certifyDirectedSurfaceBound(triangle,target,0,options);
  assert.equal(proof.proved,false);assert.deepEqual(proof.cover,[]);assert.equal(proof.reason,'work-budget');
 }
 assert.throws(()=>certifyDirectedSurfaceBound(triangle,triangle,NaN));
 assert.throws(()=>certifyDirectedSurfaceBound(triangle,triangle,-1));
 assert.throws(()=>certifyDirectedSurfaceBound(triangle,triangle,.1));
 assert.throws(()=>certifyDirectedSurfaceBound(triangle,triangle,0,{maxDepth:9}));
 const bad=structuredClone(triangle);bad.positions[0][0]=Infinity;assert.throws(()=>certifyDirectedSurfaceBound(bad,triangle,0));
});
test('replay binds direction, f32 geometry/tolerance and rejects publication or metadata tampering',()=>{
 const shifted={...triangle,positions:triangle.positions.map(p=>[p[0],p[1],1])};
 const proof=certifyDirectedSurfaceBound(triangle,shifted,1,{maxDepth:0});assert.equal(proof.proved,true);
 for(const [key,value] of [['complete_quality_admitted',true],['timing_permitted',true],['reason','ignored'],
  ['visited',2],['evaluations',-1],['tolerance_bits',0],['target_geometry_sha256','wrong'],['extra','untrusted']]) {
  const bad=structuredClone(proof);bad[key]=value;assert.throws(()=>replayDirectedSurfaceBound(triangle,shifted,1,bad));
 }
 assert.throws(()=>replayDirectedSurfaceBound(shifted,triangle,1,proof));
 const rebound=structuredClone(triangle);rebound.positions[0][0]=.5;
 assert.throws(()=>replayDirectedSurfaceBound(rebound,shifted,1,proof));
 assert.throws(()=>replayDirectedSurfaceBound(triangle,shifted,2,proof));
});
