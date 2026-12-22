import assert from 'node:assert/strict';
import {test} from 'node:test';
import {auditClosedExpansionQuality} from './remesh-closed-expansion-quality.mjs';
import {closedExpansionHoldouts} from './remesh-closed-expansion-fixtures.mjs';
const mesh={positions:[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],triangles:[[0,1,2],[0,3,1],[0,2,3],[1,3,2]]};
test('all quality gates execute and replay on an exact, well-shaped delivery case',()=>{
 const r=auditClosedExpansionQuality(mesh,mesh,2);
 assert.equal(r.quality_gates_pass,true);assert.equal(r.reason,null);
 assert.equal(r.contacts.intersection_free,true);assert.equal(r.forward.proved,true);assert.equal(r.reverse.proved,true);
 assert.equal(r.full_quality_admitted,false);assert.equal(r.timing_permitted,false);assert.equal(r.matrix_registration,false);
});
test('metric failure cannot label skipped contact/surface work as successful',()=>{
 for(const f of closedExpansionHoldouts()){
  const r=auditClosedExpansionQuality(f.mesh,f.mesh,f.length,{twoShells:f.id.includes('two-shells')});
  assert.equal(r.quality_gates_pass,false);assert.equal(r.contacts,null);assert.equal(r.forward,null);assert.equal(r.reverse,null);
 }
});
test('a closed self-crossing complex passes individual metrics but fails exact contact',()=>{
 // The lower apex crosses the upper pyramid. Keeping source==output isolates
 // the contact gate: component metric equality alone is not geometric validity.
 const crossed={positions:[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[Math.fround(.65),0,.5]],
  triangles:[[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]]};
 const result=auditClosedExpansionQuality(crossed,crossed,Math.fround(1.2));
 assert.equal(result.metrics.metrics_pass,true);assert.equal(result.contacts.completed,true);
 assert.equal(result.contacts.intersection_free,false);assert.equal(result.forward,null);assert.equal(result.reverse,null);
 assert.equal(result.quality_gates_pass,false);
 assert.equal(result.timing_permitted,false);
});
