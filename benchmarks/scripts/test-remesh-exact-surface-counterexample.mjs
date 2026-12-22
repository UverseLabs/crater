import assert from 'node:assert/strict';
import {test} from 'node:test';
import {certifySurfacePointOutside,replaySurfaceCounterexample,findDirectedSurfaceCounterexample} from './remesh-exact-surface-counterexample.mjs';
const face=z=>({positions:[[0,0,z],[1,0,z],[0,1,z]],triangles:[[0,1,2]]});
const spec={source_face:0,path:'',corner:0};
test('exact equality is near; the next f32 below distance gives a replayable violation',()=>{
 const a=face(1),b=face(0),near=certifySurfacePointOutside(a,b,1,spec);
 assert.equal(near.proved_outside,false);assert.equal(near.near_target_face,0);
 const proof=certifySurfacePointOutside(a,b,Math.fround(1-2**-24),spec);
 assert.equal(proof.proved_outside,true);assert.equal(proof.target_faces_checked,1);
 assert.equal(replaySurfaceCounterexample(a,b,Math.fround(1-2**-24),proof),true);
 assert.equal(proof.full_quality_admitted,false);assert.equal(proof.timing_permitted,false);
 assert.throws(()=>replaySurfaceCounterexample(a,b,1,near));
});
test('every target facet is checked; an early far facet cannot create a negative witness',()=>{
 const a=face(0),b={positions:face(2).positions.concat(face(0).positions),triangles:[[0,1,2],[3,4,5]]};
 const p=certifySurfacePointOutside(a,b,0,spec);assert.equal(p.proved_outside,false);assert.equal(p.target_faces_checked,2);assert.equal(p.near_target_face,1);
 const far=certifySurfacePointOutside(face(3),b,.5,spec);assert.equal(far.proved_outside,true);assert.equal(far.target_faces_checked,2);
});
test('dyadic point witnesses belong to source facets, even when all vertices are close',()=>{
 const a=face(0),b={positions:[[0,0,0],[1,0,0],[0,1,0]],triangles:[[0,0,0],[1,1,1],[2,2,2]]};
 const midpoint=certifySurfacePointOutside(a,b,.25,{source_face:0,path:'0',corner:1});
 assert.equal(midpoint.proved_outside,true);replaySurfaceCounterexample(a,b,.25,midpoint);
 const d=findDirectedSurfaceCounterexample(a,b,.25);assert.equal(d.proved_violation,true);
});
test('identity, shape, tolerance, counters, flags and witness paths are bound by exact replay',()=>{
 const a=face(1),b=face(0),p=certifySurfacePointOutside(a,b,.5,spec);
 for(const changed of [{...p,target_faces_checked:0},{...p,timing_permitted:true},{...p,full_quality_admitted:true},
  {...p,tolerance_bits:0},{...p,extra:true},{...p,source_geometry_sha256:'0'.repeat(64)},
  {...p,point_spec:{...spec,path:'4'}}])assert.throws(()=>replaySurfaceCounterexample(a,b,.5,changed));
 assert.throws(()=>replaySurfaceCounterexample(face(.75),b,.5,p));
 assert.throws(()=>certifySurfacePointOutside(a,b,.5,{...spec,source_face:1}));
 assert.throws(()=>certifySurfacePointOutside(a,b,.1,spec));
});
test('subnormal and large scales do not change exact outside decisions',()=>{
 for(const s of [2**-147,2**120]){
  const scale=m=>({positions:m.positions.map(p=>p.map(x=>x*s)),triangles:m.triangles});
  const a=scale(face(1)),b=scale(face(0)),proof=certifySurfacePointOutside(a,b,s/2,spec);
  assert.equal(proof.proved_outside,true);replaySurfaceCounterexample(a,b,s/2,proof);
 }
});
test('missing samples and ordering exhaustion never certify a surface pass',()=>{
 const a=face(0),same=findDirectedSurfaceCounterexample(a,a,0),budget=findDirectedSurfaceCounterexample(a,a,0,{maxOrderingEvaluations:1});
 assert.equal(same.proved_violation,false);assert.equal(same.reason,'no-exact-witness-in-selected-samples');
 assert.equal(budget.proved_violation,false);assert.equal(budget.reason,'diagnostic-ordering-budget');
 assert.equal(same.witness,null);assert.equal(budget.witness,null);
 assert.equal(findDirectedSurfaceCounterexample(face(1),a,.5).proved_violation,true);
});
