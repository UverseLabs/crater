import assert from 'node:assert/strict';
import {test} from 'node:test';
import {analyzeAxisSegmentation,axisCubeFixture,verifyAxisPartition,encodeAxisFixture,decodeAxisFixture} from './segmentation-axis-oracle.mjs';
const clone = value => structuredClone(value);
for (const [n,copies,permuted] of [[1,1,false],[4,1,false],[8,1,false],[4,2,true]]) {
  test(`independent full partition cube-${n}-copies-${copies}-permuted-${permuted}`,()=>{
    const mesh=axisCubeFixture(n,copies,permuted), result=analyzeAxisSegmentation(mesh);
    assert.equal(result.region_count,6*copies);
    assert.equal(result.topology_components,copies);
    assert.equal(result.face_count,12*n*n*copies);
    assert.equal(result.crease_edges.length,12*n*copies);
    assert.deepEqual(decodeAxisFixture(encodeAxisFixture(mesh)),mesh);
    assert.deepEqual(verifyAxisPartition(mesh,result),result);
    const relabeled={...result,face_regions:result.face_regions.map(id=>result.region_count-1-id)};
    assert.deepEqual(verifyAxisPartition(mesh,relabeled),result);
  });
}
test('missing, repeated, merged and split region assignments are rejected',()=>{
  const mesh=axisCubeFixture(1), expected=analyzeAxisSegmentation(mesh);
  const truncated=clone(expected);truncated.face_regions.pop();
  assert.throws(()=>verifyAxisPartition(mesh,truncated),/complete face map/);
  const merged=clone(expected);merged.face_regions.fill(0);merged.region_count=1;
  assert.throws(()=>verifyAxisPartition(mesh,merged),/partition mismatch/);
  const split=clone(expected);split.face_regions[1]=6;split.region_count=7;
  assert.throws(()=>verifyAxisPartition(mesh,split),/partition mismatch/);
  const unused=clone(expected);unused.region_count++;
  assert.throws(()=>verifyAxisPartition(mesh,unused),/unused native region/);
  const invalid=clone(expected);invalid.face_regions[0]=-1;
  assert.throws(()=>verifyAxisPartition(mesh,invalid),/invalid native region/);
});
test('missing, duplicated and reordered canonical crease sets are rejected',()=>{
  const mesh=axisCubeFixture(1), expected=analyzeAxisSegmentation(mesh);
  for(const mutate of [edges=>edges.pop(),edges=>edges.push(edges[0]),edges=>edges.reverse()]) {
    const actual=clone(expected);mutate(actual.crease_edges);
    assert.throws(()=>verifyAxisPartition(mesh,actual),/crease set mismatch/);
  }
});
test('open, non-manifold, duplicate and inconsistently oriented inputs are refused',()=>{
  const source=axisCubeFixture(1);
  const open=clone(source);open.triangles.pop();
  assert.throws(()=>analyzeAxisSegmentation(open),/two-incident/);
  const duplicate=clone(source);duplicate.triangles.push(duplicate.triangles[0]);
  assert.throws(()=>analyzeAxisSegmentation(duplicate),/duplicate indexed facet/);
  const reversed=clone(source);reversed.triangles[0].reverse();
  assert.throws(()=>analyzeAxisSegmentation(reversed),/orientation conflict/);
  const unreferenced=clone(source);unreferenced.vertices.push([3,3,3]);
  assert.throws(()=>analyzeAxisSegmentation(unreferenced),/unreferenced/);
});
test('non-axis, zero-area, non-finite and non-f32 geometry is refused',()=>{
  const source=axisCubeFixture(1);
  const tilted=clone(source);tilted.vertices[0][0]=0.25;
  assert.throws(()=>analyzeAxisSegmentation(tilted),/axis-aligned/);
  const collapsed=clone(source);collapsed.vertices[0]=collapsed.vertices[1];
  assert.throws(()=>analyzeAxisSegmentation(collapsed),/axis-aligned/);
  for(const value of [NaN,Infinity,0.1]) {
    const malformed=clone(source);malformed.vertices[0][0]=value;
    assert.throws(()=>analyzeAxisSegmentation(malformed),/finite f32/);
  }
});
test('a pinched shared vertex is rejected despite valid closed edge counts',()=>{
  // Coincident independently indexed shells keep all faces axis-aligned;
  // identifying only one vertex exercises the fan guard itself.
  const coincident=axisCubeFixture(1,2);
  for(let i=8;i<16;i++) coincident.vertices[i][0]-=3;
  coincident.triangles=coincident.triangles.map(t=>t.map(v=>v===8?0:v));
  coincident.vertices.splice(8,1);
  coincident.triangles=coincident.triangles.map(t=>t.map(v=>v>8?v-1:v));
  assert.throws(()=>analyzeAxisSegmentation(coincident),/disconnected vertex fan/);
});
test('four-incident shared edge is rejected without duplicated indexed facets',()=>{
  const mesh=axisCubeFixture(1,2);
  for(let i=8;i<16;i++) mesh.vertices[i][0]-=3;
  mesh.triangles=mesh.triangles.map(t=>t.map(v=>v===8?0:v===9?1:v));
  mesh.vertices.splice(8,2);
  mesh.triangles=mesh.triangles.map(t=>t.map(v=>v>9?v-2:v));
  assert.throws(()=>analyzeAxisSegmentation(mesh),/two-incident/);
});
test('exact predicates retain partitions at finite extremes, signed zero and reversed winding',()=>{
  const source=axisCubeFixture(4), expected=analyzeAxisSegmentation(source);
  for(const scale of [2**-140,1,2**100]) {
    const mesh=clone(source);
    mesh.vertices=mesh.vertices.map(p=>p.map(v=>v===0?-0:v*scale));
    mesh.triangles=mesh.triangles.map(t=>[t[0],t[2],t[1]]);
    const actual=analyzeAxisSegmentation(mesh);
    assert.deepEqual(actual.face_regions,expected.face_regions);
    assert.deepEqual(actual.crease_edges,expected.crease_edges);
    assert.deepEqual(decodeAxisFixture(encodeAxisFixture(mesh)),mesh);
  }
});
test('SGP1 malformed tags, version, counts, indices and trailing bytes are rejected',()=>{
  const raw=encodeAxisFixture(axisCubeFixture(1));
  for(const mutate of [b=>b.write('BAD1'),b=>b.writeUInt32LE(2,4),b=>b.writeUInt32LE(0,8),
    b=>b.writeUInt32LE(0xffffffff,16+8*12),b=>b.write('BAD1',b.length-4)]) {
    const malformed=Buffer.from(raw);mutate(malformed);assert.throws(()=>decodeAxisFixture(malformed));
  }
  assert.throws(()=>decodeAxisFixture(Buffer.concat([raw,Buffer.from([0])])),/byte count/);
  assert.throws(()=>decodeAxisFixture(raw.subarray(0,raw.length-1)),/byte count/);
});
test('high-bit aliases of every header/footer tag byte are rejected',()=>{
  const raw=encodeAxisFixture(axisCubeFixture(1));
  for(const offset of [0,1,2,3,raw.length-4,raw.length-3,raw.length-2,raw.length-1]) {
    const malformed=Buffer.from(raw);malformed[offset]|=0x80;
    assert.throws(()=>decodeAxisFixture(malformed),/exact .* tag required/);
  }
});
