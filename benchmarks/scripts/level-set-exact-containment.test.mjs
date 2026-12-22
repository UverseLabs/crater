import assert from 'node:assert/strict';
import { test } from 'node:test';
import { auditExactLevelSetContainment } from './level-set-exact-containment.mjs';
const tetra=()=>({positions:[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],triangles:[[0,2,1],[0,1,3],[0,3,2],[1,2,3]]});
const cube=()=>({positions:[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],
  triangles:[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]]});
test('exact generic signed ray finds interior and exterior, not signed volume',()=>{
  const inside=auditExactLevelSetContainment(tetra(),[1/8,1/8,1/8]);
  assert.equal(inside.completed,true);assert.equal(inside.contained,true);assert.equal(inside.winding,1);
  assert.equal(inside.full_quality_admitted,false);assert.equal(inside.timing_permitted,false);
  const outside=auditExactLevelSetContainment(tetra(),[2,2,2]);
  assert.equal(outside.completed,true);assert.equal(outside.contained,false);assert.equal(outside.winding,0);
});
test('face, edge and vertex query locations are rejected exactly',()=>{
  for(const center of [[1/4,1/4,0],[1/2,0,0],[0,0,0]]) {
    const result=auditExactLevelSetContainment(tetra(),center);
    assert.equal(result.reason,'center-on-boundary');assert.equal(result.contained,false);
  }
});
test('inward surface is not accepted as outward containment',()=>{
  const mesh=tetra();mesh.triangles=mesh.triangles.map(t=>[...t].reverse());
  const result=auditExactLevelSetContainment(mesh,[1/8,1/8,1/8]);
  assert.equal(result.completed,true);assert.equal(result.winding,-1);assert.equal(result.contained,false);
});
test('vertex/edge ambiguity retries without perturbing geometry',()=>{
  const result=auditExactLevelSetContainment(cube(),[0,0,0]);
  assert.equal(result.contained,true);assert.ok(result.ambiguous_attempts>0);
  assert.ok(result.attempts>1);
  const exhausted=auditExactLevelSetContainment(cube(),[0,0,0],{maxAttempts:1});
  assert.equal(exhausted.completed,false);assert.equal(exhausted.contained,null);
  assert.equal(exhausted.reason,'ambiguous-directions-exhausted');
});
test('budget exhaustion during boundary or ray pass never implies containment',()=>{
  for(const maxFaceEvaluations of [1,5]) {
    const result=auditExactLevelSetContainment(tetra(),[1/8,1/8,1/8],{maxFaceEvaluations});
    assert.equal(result.completed,false);assert.equal(result.contained,null);
  }
});
test('exact scaled, translated and face-permuted geometry retains signed witness',()=>{
  for(const scale of [2**-140,2**100]) {
    const mesh=tetra();mesh.positions=mesh.positions.map(p=>p.map(x=>x*scale));mesh.triangles.reverse();
    const result=auditExactLevelSetContainment(mesh,[scale/8,scale/8,scale/8]);
    assert.equal(result.winding,1);
  }
  const mesh=tetra();mesh.positions=mesh.positions.map(p=>p.map((x,k)=>x+[8,-4,16][k]));
  assert.equal(auditExactLevelSetContainment(mesh,[8+1/8,-4+1/8,16+1/8]).winding,1);
});
test('multiple shell crossings retain signed count, not first-hit classification',()=>{
  const mesh=cube(), second=cube();
  mesh.positions.push(...second.positions.map(p=>p.map(x=>x/2)));
  mesh.triangles.push(...second.triangles.map(t=>t.map(i=>i+8)));
  const result=auditExactLevelSetContainment(mesh,[0,0,0]);
  assert.equal(result.completed,true);assert.equal(result.winding,2);assert.equal(result.contained,false);
});
test('invalid or non-f32 query cannot yield a proof',()=>{
  assert.throws(()=>auditExactLevelSetContainment(tetra(),[0.1,0,0]));
  assert.throws(()=>auditExactLevelSetContainment(tetra(),[NaN,0,0]));
});
test('coplanar direction outside a face retries; parallel noncoplanar faces do not hit',()=>{
  const mesh={positions:[[0,0,0],[1,1,0],[0,0,1],[0,1,0]],triangles:tetra().triangles};
  const result=auditExactLevelSetContainment(mesh,[2,2,0]);
  assert.equal(result.completed,true);assert.equal(result.winding,0);
  assert.ok(result.ambiguous_attempts>=1);
});
