// Untimed admission oracle. No library predicates, component IDs or timings
// are used to derive the expected complete source-face partition.
import assert from 'node:assert/strict';

export const SEGMENTATION_AXIS_CONTRACT = 'closed-axis-dihedral-partition-fresh-owned-v1';
const MAX_VERTICES = 16_384, MAX_FACES = 32_768;
const comparePair = (a,b) => a[0]-b[0] || a[1]-b[1];
function units(value) {
  assert.ok(Number.isFinite(value) && Math.fround(value) === value, 'finite f32 coordinate required');
  const raw = Buffer.alloc(4); raw.writeFloatLE(value);
  const bits = raw.readUInt32LE(), exponent = (bits >>> 23) & 255;
  const mantissa = BigInt(bits & 0x7fffff);
  const magnitude = exponent === 0 ? mantissa : (mantissa + 0x800000n) << BigInt(exponent - 1);
  return bits >>> 31 ? -magnitude : magnitude; // exact units of 2^-149
}
function connected(adjacency) {
  const labels = Array(adjacency.length).fill(-1); let count = 0;
  for (let start=0; start<labels.length; start++) if (labels[start] === -1) {
    const queue=[start]; labels[start]=count;
    for (let i=0; i<queue.length; i++) for (const next of adjacency[queue[i]])
      if (labels[next] === -1) { labels[next]=count; queue.push(next); }
    count++;
  }
  return {labels,count};
}
export function analyzeAxisSegmentation(mesh) {
  assert.ok(Array.isArray(mesh.vertices) && mesh.vertices.length > 0 && mesh.vertices.length <= MAX_VERTICES);
  assert.ok(Array.isArray(mesh.triangles) && mesh.triangles.length > 0 && mesh.triangles.length <= MAX_FACES);
  const points=mesh.vertices.map(p=>{assert.ok(Array.isArray(p)&&p.length===3);return p.map(units);});
  const normals=[], edges=new Map(), facets=new Set(), vertexFaces=points.map(()=>[]);
  mesh.triangles.forEach((face,f)=>{
    assert.ok(Array.isArray(face)&&face.length===3 && face.every(v=>Number.isSafeInteger(v)&&v>=0&&v<points.length));
    assert.equal(new Set(face).size,3,'repeated triangle index');
    const facet=[...face].sort((a,b)=>a-b).join(',');
    assert.ok(!facets.has(facet),'duplicate indexed facet'); facets.add(facet);
    const [a,b,c]=face.map(v=>points[v]), u=b.map((x,i)=>x-a[i]), v=c.map((x,i)=>x-a[i]);
    const cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
    const axes=cross.flatMap((x,i)=>x===0n?[]:[i]);
    assert.equal(axes.length,1,'nondegenerate axis-aligned face required');
    normals.push([axes[0],cross[axes[0]]>0n?1:-1]);
    for (const vertex of face) vertexFaces[vertex].push(f);
    for (let i=0;i<3;i++) {
      const from=face[i],to=face[(i+1)%3],pair=[Math.min(from,to),Math.max(from,to)],key=pair.join(',');
      if (!edges.has(key)) edges.set(key,{pair,incidents:[]});
      edges.get(key).incidents.push({face:f,from,to});
    }
  });
  const topology=normals.map(()=>[]), patches=normals.map(()=>[]), creases=[];
  for (const {pair,incidents} of edges.values()) {
    assert.equal(incidents.length,2,'closed two-incident edges required');
    const [a,b]=incidents;
    assert.ok(a.from===b.to&&a.to===b.from,'orientation conflict');
    topology[a.face].push(b.face); topology[b.face].push(a.face);
    const na=normals[a.face],nb=normals[b.face];
    if (na[0]===nb[0]) {
      assert.equal(na[1],nb[1],'adjacent opposing normals outside domain');
      patches[a.face].push(b.face); patches[b.face].push(a.face);
    } else creases.push(pair);
  }
  // Closed edges alone do not reject pinched/bow-tie vertices.
  vertexFaces.forEach((faces,vertex)=>{
    assert.ok(faces.length>0,'unreferenced vertex');
    const wanted=new Set(faces), seen=new Set([faces[0]]), queue=[faces[0]];
    for (let i=0;i<queue.length;i++) for (const next of topology[queue[i]])
      if (wanted.has(next) && mesh.triangles[next].includes(vertex) && !seen.has(next)) {
        seen.add(next); queue.push(next);
      }
    assert.equal(seen.size,wanted.size,'disconnected vertex fan');
  });
  const partition=connected(patches), components=connected(topology);
  return {contract:SEGMENTATION_AXIS_CONTRACT,face_regions:partition.labels,region_count:partition.count,
    topology_components:components.count,crease_edges:creases.sort(comparePair),
    vertex_count:points.length,face_count:normals.length,edge_count:edges.size,
    adjacent_angles:'geometrically exactly 0 or pi/2; native numerical admission is separate'};
}
export function verifyAxisPartition(mesh, actual) {
  const expected=analyzeAxisSegmentation(mesh);
  assert.ok(Array.isArray(actual.face_regions));
  assert.equal(actual.face_regions.length,expected.face_count,'complete face map required');
  assert.ok(Number.isSafeInteger(actual.region_count)&&actual.region_count>0);
  const ids=new Map(), canonical=actual.face_regions.map(id=>{
    assert.ok(Number.isSafeInteger(id)&&id>=0&&id<actual.region_count,'invalid native region ID');
    if (!ids.has(id)) ids.set(id,ids.size);
    return ids.get(id);
  });
  assert.equal(ids.size,actual.region_count,'unused native region ID');
  assert.deepEqual(canonical,expected.face_regions,'complete region partition mismatch');
  assert.deepEqual(actual.crease_edges,expected.crease_edges,'complete canonical crease set mismatch');
  return expected;
}
export function axisCubeFixture(subdivisions, copies=1, permuted=false) {
  assert.ok([1,4,8].includes(subdivisions) && [1,2].includes(copies));
  const vertices=[],triangles=[];
  for (let copy=0;copy<copies;copy++) {
    const ids=new Map();
    const vertex=p=>{const key=p.join(','); if(!ids.has(key)){ids.set(key,vertices.length);vertices.push(p);}return ids.get(key);};
    // u cross v points outward on every face; shared coordinates share indices.
    const faces=[[[0,0,0],[0,1,0],[1,0,0]],[[0,0,1],[1,0,0],[0,1,0]],
      [[0,0,0],[1,0,0],[0,0,1]],[[1,0,0],[0,1,0],[0,0,1]],
      [[1,1,0],[-1,0,0],[0,0,1]],[[0,1,0],[0,-1,0],[0,0,1]]];
    for (const [origin,u,v] of faces) for(let y=0;y<subdivisions;y++) for(let x=0;x<subdivisions;x++) {
      const point=(i,j)=>vertex(origin.map((a,k)=>a+u[k]*i/subdivisions+v[k]*j/subdivisions+(k===0?copy*3:0)));
      const a=point(x,y),b=point(x+1,y),c=point(x+1,y+1),d=point(x,y+1);
      triangles.push([a,b,c],[a,c,d]);
    }
  }
  if(permuted) {triangles.reverse(); for(let i=0;i<triangles.length;i++) if(i%2) triangles[i].push(triangles[i].shift());}
  return {vertices,triangles};
}
export function encodeAxisFixture(mesh) {
  analyzeAxisSegmentation(mesh);
  const raw=Buffer.alloc(20+12*(mesh.vertices.length+mesh.triangles.length));
  raw.write('SGP1');raw.writeUInt32LE(1,4);raw.writeUInt32LE(mesh.vertices.length,8);raw.writeUInt32LE(mesh.triangles.length,12);
  let cursor=16;
  for(const p of mesh.vertices) for(const x of p){raw.writeFloatLE(x,cursor);cursor+=4;}
  for(const t of mesh.triangles) for(const v of t){raw.writeUInt32LE(v,cursor);cursor+=4;}
  raw.write('END1',cursor);return raw;
}
export function decodeAxisFixture(raw) {
  assert.ok(Buffer.isBuffer(raw)&&raw.length>=20&&raw.length<=20+12*(MAX_VERTICES+MAX_FACES));
  assert.ok(raw.subarray(0,4).equals(Buffer.from('SGP1')),'exact SGP1 tag required');assert.equal(raw.readUInt32LE(4),1);
  const nv=raw.readUInt32LE(8),nt=raw.readUInt32LE(12);
  assert.ok(nv>0&&nv<=MAX_VERTICES&&nt>0&&nt<=MAX_FACES);
  assert.equal(raw.length,20+12*(nv+nt),'exact SGP1 byte count required');
  let cursor=16;
  const vertices=Array.from({length:nv},()=>Array.from({length:3},()=>{const v=raw.readFloatLE(cursor);cursor+=4;return v;}));
  const triangles=Array.from({length:nt},()=>Array.from({length:3},()=>{const v=raw.readUInt32LE(cursor);cursor+=4;return v;}));
  assert.ok(raw.subarray(cursor).equals(Buffer.from('END1')),'exact END1 tag required');
  const mesh={vertices,triangles};analyzeAxisSegmentation(mesh);return mesh;
}
