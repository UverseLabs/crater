import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {auditSmoothingSource} from './smoothing-source-binding.mjs';

const cubePoints=[
  [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
  [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1],
];
const cubeFaces=[
  [0,2,1],[0,3,2],[4,5,6],[4,6,7],
  [0,1,5],[0,5,4],[1,2,6],[1,6,5],
  [2,3,7],[2,7,6],[3,0,4],[3,4,7],
];
const cubeCreases=[
  [0,1],[0,3],[0,4],[1,2],[1,5],[2,3],
  [2,6],[3,7],[4,5],[4,7],[5,6],[6,7],
];

export function expectedFixture(cubes) {
  const vertices=[],triangles=[],creases=[];
  for(let cube=0;cube<cubes;cube++) {
    const base=cube*8;
    vertices.push(...cubePoints.map(([x,y,z])=>[x+cube*4,y,z]));
    triangles.push(...cubeFaces.map(face=>face.map(index=>index+base)));
    creases.push(...cubeCreases.map(edge=>edge.map(index=>index+base)));
  }
  return {vertices,triangles,creases};
}

function normal(vertices,[a,b,c]) {
  const p=vertices[a],q=vertices[b],r=vertices[c];
  const u=q.map((value,index)=>value-p[index]);
  const v=r.map((value,index)=>value-p[index]);
  const cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
  const length=Math.hypot(...cross);
  assert.ok(length>0,'oracle input has a degenerate triangle');
  return cross.map(value=>value/length);
}

function deriveCreases(vertices,triangles,threshold) {
  const events=new Map();
  for(const face of triangles) {
    const n=normal(vertices,face);
    for(const [from,to] of [[face[0],face[1]],[face[1],face[2]],[face[2],face[0]]]) {
      const a=Math.min(from,to),b=Math.max(from,to),key=`${a},${b}`;
      if(!events.has(key)) events.set(key,[]);
      events.get(key).push({from,n,a,b});
    }
  }
  const creases=[];
  for(const uses of events.values()) {
    assert.equal(uses.length,2,'oracle fixture must be closed and edge-manifold');
    const [left,right]=uses;
    assert.notEqual(left.from===left.a,right.from===right.a,'oracle fixture has a winding conflict');
    const dot=left.n.reduce((sum,value,index)=>sum+value*right.n[index],0);
    if(Math.acos(Math.max(-1,Math.min(1,dot)))>threshold)
      creases.push([left.a,left.b]);
  }
  creases.sort(([a,b],[c,d])=>a-c||b-d);
  return creases;
}

function sha256Indexed(vertices,triangles) {
  const bytes=Buffer.alloc(16+vertices.length*12+triangles.length*12);
  let offset=0;
  bytes.writeBigUInt64LE(BigInt(vertices.length),offset);offset+=8;
  bytes.writeBigUInt64LE(BigInt(triangles.length),offset);offset+=8;
  for(const vertex of vertices) for(const value of vertex) {bytes.writeFloatLE(value,offset);offset+=4;}
  for(const face of triangles) for(const index of face) {bytes.writeUInt32LE(index,offset);offset+=4;}
  return createHash('sha256').update(bytes).digest('hex');
}

function edgeBytes(edges) {
  const bytes=Buffer.alloc(8+edges.length*8);
  bytes.writeBigUInt64LE(BigInt(edges.length));
  let offset=8;
  for(const edge of edges) for(const index of edge) {bytes.writeUInt32LE(index,offset);offset+=4;}
  return bytes;
}

function fnv64(bytes) {
  let state=0xcbf29ce484222325n;
  for(const byte of bytes) state=((state^BigInt(byte))*0x100000001b3n)&0xffffffffffffffffn;
  return state.toString(16).padStart(16,'0');
}

function sourceObj(vertices,triangles) {
  const lines=vertices.map(point=>`v ${point.join(' ')}`);
  lines.push(...triangles.map(face=>`f ${face.map(index=>index+1).join(' ')}`));
  return Buffer.from(`${lines.join('\n')}\n`);
}

export function validateCreaseCapture(report,cubes) {
  assert.ok([1,64,1024].includes(cubes));
  const expected=expectedFixture(cubes);
  assert.deepEqual(report.captured_input_vertices,expected.vertices,'vertex source differs from declared fixture');
  assert.deepEqual(report.captured_input_triangles,expected.triangles,'triangle source differs from declared fixture');
  const derived=deriveCreases(report.captured_input_vertices,report.captured_input_triangles,Math.PI/6);
  assert.deepEqual(derived,expected.creases,'independent normal/incidence oracle differs from fixed edge list');
  assert.deepEqual(report.captured_output_edges,derived,'captured native crease output differs from oracle');
  const source=auditSmoothingSource(sourceObj(report.captured_input_vertices,report.captured_input_triangles));
  assert.equal(source.input_exact_hash,sha256Indexed(report.captured_input_vertices,report.captured_input_triangles));
  const output=edgeBytes(report.captured_output_edges);
  return {
    input_exact_hash_algorithm:'sha256-indexed-f32le-u32le-v1',
    input_exact_hash:source.input_exact_hash,
    input_canonical_exact_hash_algorithm:'sha256-oriented-face-soup-exact-f32-v1',
    input_canonical_exact_hash:source.input_canonical_exact_hash,
    input_hash_algorithm:'fnv1a64-oriented-face-soup-q1e-6-le-v1',
    input_hash:source.input_hash,
    input_scale_algorithm:'aabb-diagonal-f64-v1',
    input_scale:source.input_scale,
    input_scale_bits:source.input_validation.scale_bits,
    output_hash_algorithm:'fnv1a64-canonical-source-edge-pairs-le-v1',
    output_hash:fnv64(output),
    output_exact_hash_algorithm:'sha256-canonical-source-edge-pairs-le-v1',
    output_exact_hash:createHash('sha256').update(output).digest('hex'),
    output_count:derived.length,
  };
}
