import assert from 'node:assert/strict';
import { test } from 'node:test';
import { auditLevelSetIndexedTopology } from './level-set-indexed-topology.mjs';
const tetra=()=>({positions:[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],triangles:[[0,2,1],[0,1,3],[0,3,2],[1,2,3]]});
test('closed coherent tetrahedron has one circular link per vertex',()=>{
  const result=auditLevelSetIndexedTopology(tetra()); assert.equal(result.proved,true);
  assert.equal(result.euler_characteristic,2); assert.equal(result.embedding_certified,false);
  assert.equal(result.timing_permitted,false);
});
test('missing or reversed facets cannot pass',()=>{
  const open=tetra(); open.triangles.pop(); assert.equal(auditLevelSetIndexedTopology(open).proved,false);
  const reversed=tetra(); reversed.triangles[0].reverse(); assert.equal(auditLevelSetIndexedTopology(reversed).proved,false);
});
test('pinched vertex fails link connectedness even with two uses per edge',()=>{
  const mesh=tetra(); mesh.positions.push([-1,0,0],[0,-1,0],[0,0,-1]);
  mesh.triangles.push(...tetra().triangles.map(t=>t.map(i=>i===0?0:i+3)));
  const result=auditLevelSetIndexedTopology(mesh);
  assert.equal(result.invalid_edge_incidence,0); assert.equal(result.direction_conflicts,0);
  assert.equal(result.invalid_vertex_links,1); assert.equal(result.proved,false);
});
test('disconnected shells, duplicate facets and unreferenced slots fail',()=>{
  const mesh=tetra(); mesh.positions.push(...tetra().positions.map(p=>p.map(x=>x+4)));
  mesh.triangles.push(...tetra().triangles.map(t=>t.map(i=>i+4)));
  assert.equal(auditLevelSetIndexedTopology(mesh).components,2);
  assert.equal(auditLevelSetIndexedTopology(mesh).proved,false);
  const duplicate=tetra(); duplicate.triangles.push([...duplicate.triangles[0]]);
  assert.equal(auditLevelSetIndexedTopology(duplicate).duplicate_facets,1);
  const orphan=tetra(); orphan.positions.push([9,9,9]);
  assert.equal(auditLevelSetIndexedTopology(orphan).unreferenced_vertices,1);
});
test('a geometrically overlapping immersion is NOT certified embedded',()=>{
  const mesh=tetra(); mesh.positions[3]=[1,1,0];
  const result=auditLevelSetIndexedTopology(mesh);
  assert.equal(result.proved,true); assert.equal(result.embedding_certified,false);
  assert.equal(result.full_quality_admitted,false);
});
test('malformed coordinate or index is rejected',()=>{
  const mesh=tetra(); mesh.triangles[0][0]=99;
  assert.throws(()=>auditLevelSetIndexedTopology(mesh));
});
