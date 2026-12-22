// Frozen correctness-only harmonic-displacement corpus. No timing adapter.
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';

const storage = new DataView(new ArrayBuffer(4));
export function f32Bits(value) { storage.setFloat32(0, value, true); return storage.getUint32(0, true); }
export function bitsF32(bits) { storage.setUint32(0, bits, true); return storage.getFloat32(0, true); }
const pointBits = point => point.map(f32Bits);
const emptyAttributes = () => ({normals:null, tangents:null, tex_coords_0:null, colors_0:null});
function addPayload(fixture) {
  fixture.attributes = {
    normals: fixture.vertices.map((_,i)=>pointBits([(i%7)/16,-0,1])),
    tangents: fixture.vertices.map((_,i)=>pointBits([1,0,-0,i%2 ? -1 : 1])),
    tex_coords_0: fixture.vertices.map((_,i)=>pointBits([(i%33)/32,(i%17)/16])),
    colors_0: fixture.vertices.map((_,i)=>pointBits([(i%16)/16,0.25,0.5,1])),
  };
  fixture.materials = fixture.triangles.map((_,i)=>i%7);
}
export function gridFixture(cells, {attributed=false, fixedRow=false}={}) {
  assert.ok([8,32].includes(cells));
  const fixture={cells,vertices:[],triangles:[],handles:[],free_vertices:null,
    attributes:emptyAttributes(),materials:null};
  const side=cells+1;
  for (let j=0;j<=cells;j++) for (let i=0;i<=cells;i++) {
    const x=-1+2*i/cells,y=-1+2*j/cells;
    const source=[x,y,x*y/8];
    fixture.vertices.push(pointBits(source));
    if(i===0||j===0||i===cells||j===cells) {
      const delta=[x*y/32,(x*x-y*y)/64,(x-y)/16+x*y/16];
      fixture.handles.push({vertex:j*side+i,target:pointBits(source.map((p,k)=>p+delta[k]))});
    }
  }
  for(let j=0;j<cells;j++) for(let i=0;i<cells;i++) {
    const a=j*side+i,b=a+1,c=a+side,d=c+1;
    fixture.triangles.push([a,b,c],[b,d,c]);
  }
  for(const [i,j,delta] of [
    [cells/4,cells/4,[1/32,-1/64,1/8]],
    [cells/2,cells/2,[-1/32,1/32,-1/8]],
    [3*cells/4,3*cells/4,[1/64,-1/32,3/32]],
  ]) {
    const vertex=j*side+i,source=fixture.vertices[vertex].map(bitsF32);
    fixture.handles.push({vertex,target:pointBits(source.map((p,k)=>p+delta[k]))});
  }
  if(fixedRow) {
    const handles=new Set(fixture.handles.map(h=>h.vertex));
    fixture.free_vertices=[];
    for(let j=1;j<cells;j++) for(let i=1;i<cells;i++) {
      const vertex=j*side+i;
      if(j!==cells/2&&!handles.has(vertex)) fixture.free_vertices.push(vertex);
    }
  }
  if(attributed) addPayload(fixture);
  return fixture;
}
function translatedUnanchored(fixture) {
  const first=fixture.vertices.length;
  const points=fixture.vertices.map(point=>point.map(bitsF32));
  fixture.vertices.push(...points.map(p=>pointBits([p[0]+4,p[1],p[2]+1])));
  fixture.triangles.push(...fixture.triangles.map(f=>f.map(v=>v+first)));
  addPayload(fixture);
  return fixture;
}
function irregular(vertices,triangles) {
  const fixture={cells:0, vertices:vertices.map(pointBits), triangles,
    handles:[{vertex:0,target:pointBits(vertices[0].map((p,k)=>p+[1/32,1/16,1/8][k]))}],
    free_vertices:null,attributes:emptyAttributes(),materials:null};
  addPayload(fixture);
  return fixture;
}
export function deformationCorpus() {
  const corpus=[];
  const add=(id,fixture,kind='grid')=>corpus.push({id,fixture,kind});
  for(const cells of [8,32]) for(const attributed of [false,true]) for(const fixedRow of [false,true])
    add(`grid-${cells}-${attributed?'payload':'plain'}-${fixedRow?'fixed-row':'interior'}`,
      gridFixture(cells,{attributed,fixedRow}));
  const zero=gridFixture(8,{attributed:true});
  zero.handles[0].target=pointBits([-0,0,-0]); add('grid-8-signed-zero-handle',zero);
  add('grid-8-unanchored-copy',translatedUnanchored(gridFixture(8,{attributed:true})));
  const noFree=gridFixture(8,{attributed:true}); noFree.free_vertices=[];
  add('grid-8-no-free',noFree);
  const allHandles=gridFixture(8,{attributed:true});
  const current=new Map(allHandles.handles.map(h=>[h.vertex,h.target]));
  allHandles.handles=allHandles.vertices.map((p,vertex)=>({vertex,target:current.get(vertex)??pointBits(p.map(bitsF32).map((v,k)=>v+[1/32,1/16,1/8][k]))}));
  add('grid-8-all-handles',allHandles);
  const isolated=gridFixture(8,{attributed:true}); isolated.vertices.push(pointBits([9,9,9])); addPayload(isolated);
  add('grid-8-isolated-vertex',isolated);
  const isolatedHandle=structuredClone(isolated);
  isolatedHandle.handles.push({vertex:isolatedHandle.vertices.length-1,target:pointBits([9+1/32,9+1/16,9+1/8])});
  add('grid-8-isolated-handle',isolatedHandle);
  add('nonmanifold-edge',irregular([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,-1,0]],[[0,1,2],[1,0,3],[0,1,4]]),'translation');
  add('orientation-conflict',irregular([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[0,3,2]]),'translation');
  add('duplicate-facet',irregular([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2],[0,1,2]]),'translation');
  add('repeated-index-facet',irregular([[0,0,0],[1,0,0]],[[0,0,1]]),'translation');
  add('collinear-facet',irregular([[0,0,0],[1,0,0],[2,0,0]],[[0,1,2]]),'translation');
  add('disconnected-vertex-fans',irregular([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],[[0,1,2],[0,3,4]]),'translation');
  const invalid=(id,edit)=>{const f=gridFixture(8,{attributed:true}); edit(f); add(id,f,'invalid');};
  invalid('invalid-duplicate-handle',f=>f.handles.push({...f.handles[0]}));
  invalid('invalid-handle-id',f=>{f.handles[0].vertex=f.vertices.length;});
  invalid('invalid-overlapping-free',f=>{f.free_vertices=[f.handles[0].vertex];});
  invalid('invalid-duplicate-free',f=>{f.free_vertices=[10,10];});
  invalid('invalid-nonfinite-source',f=>{f.vertices[0][0]=0x7f800000;});
  invalid('invalid-nonfinite-target',f=>{f.handles[0].target[0]=0x7fc00001;});
  invalid('invalid-nonfinite-payload',f=>{f.attributes.normals[0][0]=0xff800000;});
  invalid('invalid-no-handles',f=>{f.handles=[];});
  return corpus;
}
export function encodeHdf(fixture) {
  let mask=0;
  for(const [key,flag] of [['normals',1],['tangents',2],['tex_coords_0',4],['colors_0',8]]) if(fixture.attributes[key]!==null) mask|=flag;
  if(fixture.materials!==null) mask|=16;
  const words=[0x31464448,fixture.vertices.length,fixture.triangles.length,fixture.handles.length,
    fixture.free_vertices===null?0xffffffff:fixture.free_vertices.length,mask,fixture.cells];
  for(const p of fixture.vertices) words.push(...p);
  for(const f of fixture.triangles) words.push(...f);
  for(const h of fixture.handles) words.push(h.vertex,...h.target);
  if(fixture.free_vertices!==null) words.push(...fixture.free_vertices);
  for(const key of ['normals','tangents','tex_coords_0','colors_0'])
    if(fixture.attributes[key]!==null) for(const channel of fixture.attributes[key]) words.push(...channel);
  if(fixture.materials!==null) words.push(...fixture.materials);
  const bytes=Buffer.alloc(words.length*4);
  words.forEach((value,i)=>{assert.ok(Number.isSafeInteger(value)&&value>=0&&value<=0xffffffff);bytes.writeUInt32LE(value,i*4);});
  return bytes;
}
// Separate bounded decoder binds the oracle's input to actual producer bytes.
export function decodeHdf(bytes) {
  assert.ok(Buffer.isBuffer(bytes)&&bytes.length>=28&&bytes.length<=4*1024*1024,'HDF1 size bounds');
  let offset=0;
  const word=()=>{assert.ok(offset+4<=bytes.length,'truncated HDF1');const v=bytes.readUInt32LE(offset);offset+=4;return v;};
  assert.equal(word(),0x31464448,'HDF1 magic');
  const vertices=word(),triangles=word(),handles=word(),free=word(),mask=word(),cells=word();
  assert.ok(vertices<=10000&&triangles<=20000&&handles<=vertices&&mask<=31&&[0,8,32].includes(cells),'HDF1 header bounds');
  assert.ok(free===0xffffffff||free<=vertices,'HDF1 free count bounds');
  const rows=(count,width)=>Array.from({length:count},()=>Array.from({length:width},word));
  const fixture={cells,vertices:rows(vertices,3),triangles:rows(triangles,3),handles:[],free_vertices:null,
    attributes:emptyAttributes(),materials:null};
  for(let i=0;i<handles;i++) fixture.handles.push({vertex:word(),target:rows(1,3)[0]});
  if(free!==0xffffffff) fixture.free_vertices=rows(free,1).map(row=>row[0]);
  for(const [key,flag,width] of [['normals',1,3],['tangents',2,4],['tex_coords_0',4,2],['colors_0',8,4]])
    if(mask&flag) fixture.attributes[key]=rows(vertices,width);
  if(mask&16) fixture.materials=rows(triangles,1).map(row=>row[0]);
  assert.equal(offset,bytes.length,'trailing HDF1 bytes');
  return fixture;
}
export function writeDeformationCorpus(directory) {
  assert.ok(!existsSync(directory),'refusing to overwrite corpus');
  mkdirSync(directory,{recursive:true});
  const entries=deformationCorpus().map(entry=>{
    const bytes=encodeHdf(entry.fixture);
    writeFileSync(join(directory,`${entry.id}.hdf`),bytes,{flag:'wx'});
    writeFileSync(join(directory,`${entry.id}.json`),JSON.stringify(entry.fixture)+'\n',{flag:'wx'});
    return {id:entry.id,kind:entry.kind,hdf_sha256:createHash('sha256').update(bytes).digest('hex')};
  });
  writeFileSync(join(directory,'manifest.json'),JSON.stringify({schema:'photonmesh-harmonic-corpus-1',timing:false,entries},null,2)+'\n',{flag:'wx'});
  return entries;
}
if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href) {
  assert.equal(process.argv.length,3,'usage: node deformation-fixtures.mjs NEW_OUTPUT_DIR');
  console.log(`Wrote ${writeDeformationCorpus(resolve(process.argv[2])).length} correctness-only HDF1 fixtures.`);
}
