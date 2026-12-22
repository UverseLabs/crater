import assert from 'node:assert/strict';
import { test } from 'node:test';
import { auditLevelSetExactContacts } from './level-set-exact-contacts.mjs';
import { auditExactTriangleContacts } from './remesh-exact-triangle-contacts.mjs';

function meshCopies(count,overlapping=false) {
  const positions=[],triangles=[];
  for(let i=0;i<count;i++) {
    const start=positions.length,shift=overlapping?0:i*3;
    positions.push([shift,0,0],[shift+1,0,0],[shift,1,0],[shift,0,1]);
    triangles.push(...[[0,2,1],[0,1,3],[0,3,2],[1,2,3]].map(t=>t.map(v=>v+start)));
  }
  return {positions,triangles};
}
test('legal shared simplex contacts and disjoint shells match all-pairs oracle',()=>{
  for (const count of [1,2,3,7,11]) {
    const mesh=meshCopies(count),pairs=[],referencePairs=[];
    const result=auditLevelSetExactContacts(mesh,{tracePairs:(a,b,bad)=>pairs.push(`${a}:${b}:${bad}`)});
    const reference=auditExactTriangleContacts(mesh,{broadPhase:'all-pairs',tracePairs:(a,b,bad)=>referencePairs.push(`${a}:${b}:${bad}`)});
    assert.equal(result.completed,true); assert.equal(result.intersection_free,reference.intersection_free);
    assert.equal(result.exact_pairs,reference.tested_pairs);
    assert.equal(new Set(pairs).size,pairs.length,'duplicate BVH-owned pair');
    assert.deepEqual(pairs.sort(),referencePairs.sort(),'complete candidate and unexpected sets must agree');
    assert.equal(result.intersection_free,true); assert.equal(result.full_quality_admitted,false);
  }
});
test('overlapping unindexed facets are not mistaken for legal adjacency',()=>{
  for(const count of [2,3,7]) {
    const mesh=meshCopies(count,true),pairs=[],referencePairs=[];
    const result=auditLevelSetExactContacts(mesh,{tracePairs:(a,b,bad)=>pairs.push(`${a}:${b}:${bad}`)});
    const reference=auditExactTriangleContacts(mesh,{broadPhase:'all-pairs',tracePairs:(a,b,bad)=>referencePairs.push(`${a}:${b}:${bad}`)});
    assert.deepEqual(pairs.sort(),referencePairs.sort());
    assert.equal(result.intersection_free,false);
    assert.equal(result.unexpected_pair_count,reference.unexpected_pair_count);
    assert.equal(result.exact_pairs,reference.tested_pairs);
  }
});
test('all work-budget exhaustion fails inconclusive, never intersection-free',()=>{
  for(const option of [{maxNodePairs:1},{maxLeafPairs:1},{maxExactPairs:1},{maxBuildComparisons:1}]) {
    const result=auditLevelSetExactContacts(meshCopies(4),option);
    assert.equal(result.completed,false); assert.equal(result.intersection_free,null);
    assert.equal(result.timing_permitted,false);
  }
});
test('large validator never weakens original remeshing face ceiling',()=>{
  const mesh=meshCopies(2050);
  assert.throws(()=>auditExactTriangleContacts(mesh));
  const result=auditLevelSetExactContacts(mesh);
  assert.equal(result.completed,true); assert.equal(result.intersection_free,true);
});
test('complete BVH pair sets match all-pairs for mixed, permuted, extreme exact geometry',()=>{
  let seed=7654321;
  const coordinate=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%7-3;};
  const base={positions:[],triangles:[]};
  for(let face=0;face<48;face++) {
    const a=[coordinate(),coordinate(),coordinate()],first=base.positions.length;
    const b=a.map((x,k)=>x+(k===face%3?1:0));
    const c=a.map((x,k)=>x+(k!==(face%3)?1:0));
    base.positions.push(a,b,c);base.triangles.push([first,first+1,first+2]);
  }
  for(const scale of [1,2**-149,2**100]) for(const reversed of [false,true]) {
    const mesh={positions:base.positions.map(p=>p.map((x,k)=>x===0?-0:x*scale*[1,2,4][k])),
      triangles:reversed?[...base.triangles].reverse().map(t=>[...t].reverse()):base.triangles};
    const actual=[],expected=[];
    const result=auditLevelSetExactContacts(mesh,{tracePairs:(a,b,bad)=>actual.push(`${a}:${b}:${bad}`)});
    const reference=auditExactTriangleContacts(mesh,{broadPhase:'all-pairs',tracePairs:(a,b,bad)=>expected.push(`${a}:${b}:${bad}`)});
    assert.equal(result.completed,true);assert.equal(reference.completed,true);
    assert.deepEqual(actual.sort(),expected.sort());assert.equal(new Set(actual).size,actual.length);
  }
});
