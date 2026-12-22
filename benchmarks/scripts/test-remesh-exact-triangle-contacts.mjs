import assert from 'node:assert/strict';
import {test} from 'node:test';
import {auditExactTriangleContacts} from './remesh-exact-triangle-contacts.mjs';
import {remeshCapabilityFixtures} from './remesh-capability-core.mjs';
const base=[[0,0,0],[2,0,0],[0,2,0]];
const pair=other=>({positions:base.concat(other),triangles:[[0,1,2],[3,4,5]]});
const contact=mesh=>{const r=auditExactTriangleContacts(mesh);assert.equal(r.completed,true);return r.unexpected_pair_count;};
test('proper noncoplanar segment and point pierces are exact forbidden contacts',()=>{
 assert.equal(contact(pair([[.5,.5,-1],[.5,.5,1],[1.5,.5,1]])),1);
 assert.equal(contact(pair([[.5,.5,0],[.5,.5,1],[1,.5,1]])),1);
 assert.equal(contact(pair([[0,0,1],[2,0,1],[0,2,1]])),0);
});
test('plane-zero edge clipping requires reverse-direction edge enumeration',()=>{
 assert.equal(contact(pair([[-1,.5,0],[3,.5,0],[1,.5,1]])),1);
});
test('coplanar containment, polygon overlap, edge and point touches are not silently skipped',()=>{
 for(const other of [
  [[.25,.25,0],[.75,.25,0],[.25,.75,0]],
  [[1,-1,0],[1,2,0],[3,1,0]],
  [[1,0,0],[3,0,0],[3,-1,0]],
  [[2,0,0],[3,0,0],[2,1,0]],
 ])assert.equal(contact(pair(other)),1);
 assert.equal(contact(pair([[3,0,0],[4,0,0],[3,1,0]])),0);
});
test('shared indexed vertex/edge is permitted only when the whole contact stays there',()=>{
 const edge={positions:[...base,[0,-2,0]],triangles:[[0,1,2],[1,0,3]]};
 assert.equal(contact(edge),0);
 const folded={positions:[...base,[.5,.5,0]],triangles:[[0,1,2],[1,0,3]]};
 assert.equal(contact(folded),1);
 const crease={positions:[...base,[0,0,2]],triangles:[[0,1,2],[1,0,3]]};
 assert.equal(contact(crease),0);
 const vertex={positions:[...base,[-1,0,1],[0,-1,1]],triangles:[[0,1,2],[0,3,4]]};
 assert.equal(contact(vertex),0);
 const extra={positions:[...base,[1,1,0],[0,0,1]],triangles:[[0,1,2],[0,3,4]]};
 assert.equal(contact(extra),1);
});
test('duplicate facets and unindexed seam/T-junction contacts are explicit',()=>{
 assert.equal(contact({positions:base,triangles:[[0,1,2],[2,1,0]]}),1);
 assert.equal(contact(pair(base)),1);
 assert.equal(contact(pair([[0,0,0],[2,0,0],[0,-2,0]])),1);
});
test('a geometrically valid non-manifold shared edge is not misclassified as intersection',()=>{
 const mesh={positions:[[0,0,0],[1,0,0],[0,1,0],[0,-.5,1],[0,-.5,-1]],triangles:[[0,1,2],[1,0,3],[0,1,4]]};
 assert.equal(contact(mesh),0);
});
test('winding and index permutations do not change contact classification',()=>{
 const mesh=pair([[.5,.5,-1],[.5,.5,1],[1.5,.5,1]]);
 for(const t0 of [[0,1,2],[2,0,1],[2,1,0]])for(const t1 of [[3,4,5],[5,3,4],[5,4,3]]) {
  assert.equal(contact({...mesh,triangles:[t0,t1]}),1);
 }
});
test('exact scaled and translated tests cover signed zero, subnormal and large finite coordinates',()=>{
 const mesh=pair([[.5,.5,-1],[.5,.5,1],[1.5,.5,1]]);
 for(const scale of [2**-147,1,2**120])for(const offset of [0,32*scale]) {
  const transformed={...mesh,positions:mesh.positions.map(p=>p.map(x=>Math.fround(x*scale+offset)))};
  assert.equal(contact(transformed),1);
 }
 const signed={...mesh,positions:mesh.positions.map(p=>p.map(x=>x===0?-0:x))};assert.equal(contact(signed),1);
 const max=3.4028234663852886e38;
 const large={positions:[[0,0,0],[max,0,0],[0,max,0],[max/2,max/2,-max],
  [max/2,max/2,max],[Math.fround(max*.75),max/2,max]],triangles:[[0,1,2],[3,4,5]]};
 assert.equal(contact(large),1);
});
test('exact sweep gives the same complete contact set as brute all-pairs',()=>{
 let state=0x521af701;
 const next=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return (state>>>16)%17-8;};
 const positions=[],triangles=[];
 while(triangles.length<48) {
  const p=Array.from({length:3},()=>[next(),next(),next()]);
  const u=p[1].map((x,k)=>x-p[0][k]),v=p[2].map((x,k)=>x-p[0][k]);
  if([u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]].every(x=>x===0))continue;
  const offset=positions.length;positions.push(...p);triangles.push([offset,offset+1,offset+2]);
 }
 const mesh={positions,triangles},sweep=auditExactTriangleContacts(mesh),brute=auditExactTriangleContacts(mesh,{broadPhase:'all-pairs'});
 assert.equal(sweep.completed,true);assert.equal(brute.completed,true);
 assert.equal(sweep.tested_pairs,brute.tested_pairs);
 assert.equal(sweep.unexpected_pair_count,brute.unexpected_pair_count);assert.deepEqual(sweep.examples,brute.examples);
});
test('frozen source shells have exhaustive clean contact checks independent of topology',()=>{
 for(const f of remeshCapabilityFixtures()) {
  const result=auditExactTriangleContacts(f.mesh);assert.equal(result.completed,true);assert.equal(result.intersection_free,true);
  assert.equal(result.full_quality_admitted,false);assert.equal(result.timing_permitted,false);
 }
});
test('budget exhaustion is inconclusive and degenerate or malformed input never becomes clean',()=>{
 const cube=remeshCapabilityFixtures()[0].mesh;
 const r=auditExactTriangleContacts(cube,{maxPairs:1});assert.equal(r.completed,false);assert.equal(r.intersection_free,null);
 assert.equal(r.reason,'work-budget');
 assert.throws(()=>auditExactTriangleContacts({positions:base,triangles:[[0,0,1]]}));
 assert.throws(()=>auditExactTriangleContacts({positions:[[0,0,0],[1,0,0],[2,0,0]],triangles:[[0,1,2]]}));
 assert.throws(()=>auditExactTriangleContacts(cube,{maxPairs:0}));
});
