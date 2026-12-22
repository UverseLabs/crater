import assert from 'node:assert/strict';
import {test} from 'node:test';
import {pointTriangleDistance,bidirectionalSurfaceDiagnostics,directedSurfaceDiagnostics} from './remesh-surface-diagnostics.mjs';
const triangle={positions:[[0,0,0],[1,0,0],[0,1,0]],triangles:[[0,1,2]]};
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-12,`${a} != ${b}`);
test('point/triangle face, edge, corner and degenerate fallbacks',()=>{
 const [a,b,c]=triangle.positions;
 close(pointTriangleDistance([.25,.25,2],a,b,c),2);
 close(pointTriangleDistance([1,1,0],a,b,c),Math.SQRT1_2);
 close(pointTriangleDistance([-1,0,0],a,b,c),1);
 close(pointTriangleDistance([1,1,0],[0,0,0],[1,0,0],[2,0,0]),1);
 close(pointTriangleDistance([0,0,2],a,a,a),2);
});
test('parallel planes give analytic bidirectional distances at every depth',()=>{
 const shifted={...triangle,positions:triangle.positions.map(p=>[p[0],p[1],3])};
 for(let depth=0;depth<=3;depth++) {
  const d=bidirectionalSurfaceDiagnostics(triangle,shifted,depth);
  close(d.sampled_max_distance,3);close(d.forward.cover_radius,Math.SQRT2/2**depth);
  close(d.enclosing_expression,3+Math.SQRT2/2**depth);
  assert.equal(d.forward.witness.source_face,0);assert.equal(d.forward.witness.nearest_target_face,0);
  close(pointTriangleDistance(d.forward.witness.point,...shifted.positions),d.forward.sampled_max_distance);
  assert.equal(d.quality_admitted,false);assert.equal(d.timing_permitted,false);
 }
});
test('same surface with different tessellation has zero sampled distance',()=>{
 const split={positions:[...triangle.positions,[.5,0,0],[.5,.5,0],[0,.5,0]],triangles:[[0,3,5],[3,1,4],[5,4,2],[3,4,5]]};
 const d=bidirectionalSurfaceDiagnostics(triangle,split,2);close(d.sampled_max_distance,0);
 assert.equal(d.forward.numerically_certified,false);
});
test('interior sampling detects a tent missed by source vertex-only distance',()=>{
 const tent={positions:[...triangle.positions,[.25,.25,1]],triangles:[[0,1,3],[1,2,3],[2,0,3]]};
 close(directedSurfaceDiagnostics(triangle,tent,0).sampled_max_distance,0);
 assert.ok(directedSurfaceDiagnostics(triangle,tent,2).sampled_max_distance>.1);
 close(directedSurfaceDiagnostics(tent,triangle,0).sampled_max_distance,1);
});
test('noncoplanar diagonal flip changes the surface without moving any vertex',()=>{
 const old={positions:[[0,0,0],[1,0,0],[1,1,1],[0,1,0]],triangles:[[0,1,2],[0,2,3]]};
 const flipped={positions:old.positions,triangles:[[0,1,3],[1,2,3]]};
 close(bidirectionalSurfaceDiagnostics(old,flipped,0).sampled_max_distance,0);
 assert.ok(bidirectionalSurfaceDiagnostics(old,flipped,2).sampled_max_distance>.25);
});
test('bounded diagnostics reject malformed inputs and excess exhaustive work',()=>{
 assert.throws(()=>directedSurfaceDiagnostics(triangle,triangle,6));
 assert.throws(()=>directedSurfaceDiagnostics({...triangle,positions:[[NaN,0,0],...triangle.positions.slice(1)]},triangle));
 assert.throws(()=>directedSurfaceDiagnostics({...triangle,triangles:[[0,1,9]]},triangle));
 const large={...triangle,triangles:Array(1000).fill([0,1,2])};
 assert.throws(()=>directedSurfaceDiagnostics(large,large,2),/work budget/);
});
