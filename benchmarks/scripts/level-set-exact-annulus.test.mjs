import assert from 'node:assert/strict';
import { test } from 'node:test';
import { auditExactLevelSetAnnulus } from './level-set-exact-annulus.mjs';
const center = [1/16,-1/32,3/64];
function facet(x, radius=5/8, reversed=false) {
  const p = [[x,-1/16,-1/16],[x,1/16,-1/16],[x,0,1/16]];
  return { positions:p.map(q=>q.map((v,k)=>center[k]+radius*v)), triangles:[reversed ? [0,2,1] : [0,1,2]] };
}
test('exact full-triangle annulus admits a valid facet but never full quality', () => {
  const result = auditExactLevelSetAnnulus(facet(1), 'offset-sphere');
  assert.equal(result.proved,true); assert.equal(result.triangles_checked,1);
  assert.equal(result.full_quality_admitted,false); assert.equal(result.timing_permitted,false);
});
test('vertices near unit radius cannot conceal a triangle crossing the interior', () => {
  const mesh = { positions:[[1,0,0],[-1,0,0],[0,1,0]].map(p=>p.map((x,k)=>center[k]+5*x/8)), triangles:[[0,1,2]] };
  assert.equal(auditExactLevelSetAnnulus(mesh,'offset-sphere').proved,false);
});
test('exact boundary is included, immediately smaller f32 radius is rejected', () => {
  assert.equal(auditExactLevelSetAnnulus(facet(31/32),'offset-sphere').proved,true);
  assert.equal(auditExactLevelSetAnnulus(facet(31/32-1/1048576),'offset-sphere').proved,false);
});
test('projection outside triangle uses nearest edge instead of a false plane violation', () => {
  const points=[[29/32,7/16,0],[29/32,15/32,0],[29/32,7/16,1/32]];
  const mesh={positions:points.map(p=>p.map((x,k)=>center[k]+5*x/8)),triangles:[[0,1,2]]};
  assert.equal(auditExactLevelSetAnnulus(mesh,'offset-sphere').proved,true);
});
test('upper radius and winding errors are rejected', () => {
  assert.equal(auditExactLevelSetAnnulus(facet(2),'offset-sphere').proved,false);
  assert.equal(auditExactLevelSetAnnulus(facet(1,5/8,true),'offset-sphere').proved,false);
});
test('ellipsoid rational normalization preserves exact output evidence', () => {
  const sphere=facet(1); const mesh={positions:sphere.positions.map(p=>p.map((v,k)=>Math.fround(center[k]+(v-center[k])*[4/5,3/5,12/25][k]))),triangles:sphere.triangles};
  assert.equal(auditExactLevelSetAnnulus(mesh,'offset-ellipsoid').proved,true);
});
test('invalid and non-f32 geometry does not get an acceptance record', () => {
  const mesh=facet(1); mesh.positions[0][0]=Infinity;
  assert.throws(()=>auditExactLevelSetAnnulus(mesh,'offset-sphere'));
  assert.throws(()=>auditExactLevelSetAnnulus({positions:[[0.1,0,0],[1,0,0],[0,1,0]],triangles:[[0,1,2]]},'offset-sphere'));
  assert.throws(()=>auditExactLevelSetAnnulus({positions:[[0,0,0],[0,0,0],[1,0,0]],triangles:[[0,1,2]]},'offset-sphere'));
});
