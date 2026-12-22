// Independent indexed manifold component; embedding is a SEPARATE requirement.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';

export function auditLevelSetIndexedTopology(mesh) {
  assert.ok(Array.isArray(mesh.positions) && mesh.positions.length >= 4 && mesh.positions.length <= 200000);
  assert.ok(Array.isArray(mesh.triangles) && mesh.triangles.length > 0 && mesh.triangles.length <= 400000);
  const hash=createHash('sha256'); hash.update(`level-set-indexed-topology-1:${mesh.positions.length}:${mesh.triangles.length}:`);
  for (const point of mesh.positions) {
    assert.ok(Array.isArray(point) && point.length === 3);
    for (const value of point) {
      assert.ok(Number.isFinite(value) && Math.fround(value) === value);
      const bytes=Buffer.alloc(4); bytes.writeFloatLE(value); hash.update(bytes);
    }
  }
  const edges=new Map(), facets=new Set(), links=Array.from({length:mesh.positions.length},()=>new Map());
  let duplicates=0;
  function addLink(vertex,a,b) {
    const map=links[vertex];
    if (!map.has(a)) map.set(a,[]);
    if (!map.has(b)) map.set(b,[]);
    map.get(a).push(b); map.get(b).push(a);
  }
  for (const triangle of mesh.triangles) {
    assert.ok(Array.isArray(triangle) && triangle.length === 3 && new Set(triangle).size === 3);
    for (const index of triangle) {
      assert.ok(Number.isSafeInteger(index) && index >= 0 && index < mesh.positions.length);
      const bytes=Buffer.alloc(4); bytes.writeUInt32LE(index); hash.update(bytes);
    }
    const key=[...triangle].sort((a,b)=>a-b).join(':');
    duplicates+=Number(facets.has(key)); facets.add(key);
    for (let i=0;i<3;++i) {
      const a=triangle[i], b=triangle[(i+1)%3], c=triangle[(i+2)%3];
      addLink(a,b,c);
      const key=a<b?`${a}:${b}`:`${b}:${a}`;
      const entry=edges.get(key)||{count:0,direction:0};
      entry.count++; entry.direction+=a<b?1:-1; edges.set(key,entry);
    }
  }
  let badEdges=0, directionConflicts=0, badLinks=0, unreferenced=0;
  for (const entry of edges.values()) {
    badEdges+=Number(entry.count!==2); directionConflicts+=Number(entry.direction!==0);
  }
  const visitedVertices=new Set(); let components=0;
  for (const [vertex,link] of links.entries()) {
    if (link.size===0) {unreferenced++; continue;}
    // Degree two alone permits pinched vertices with multiple disjoint cycles.
    const seen=new Set(), pending=[link.keys().next().value];
    while (pending.length) {
      const node=pending.pop(); if (seen.has(node)) continue; seen.add(node);
      pending.push(...link.get(node));
    }
    badLinks+=Number(link.size<3 || [...link.values()].some(neighbors=>neighbors.length!==2) || seen.size!==link.size);
    if (!visitedVertices.has(vertex)) {
      components++; const stack=[vertex];
      while (stack.length) {
        const node=stack.pop(); if (visitedVertices.has(node)) continue; visitedVertices.add(node);
        stack.push(...links[node].keys());
      }
    }
  }
  const euler=mesh.positions.length-edges.size+mesh.triangles.length;
  const proved=duplicates===0 && badEdges===0 && directionConflicts===0 && badLinks===0 && unreferenced===0 && components===1 && euler===2;
  return {schema:'photonmesh-level-set-indexed-topology-1',geometry_sha256:hash.digest('hex'),
    vertices:mesh.positions.length,edges:edges.size,faces:mesh.triangles.length,
    duplicate_facets:duplicates,invalid_edge_incidence:badEdges,direction_conflicts:directionConflicts,
    invalid_vertex_links:badLinks,unreferenced_vertices:unreferenced,components,euler_characteristic:euler,
    proved,embedding_certified:false,full_quality_admitted:false,timing_permitted:false};
}
