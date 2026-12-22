// Source preparation only. Fixed tiny analytic cases are NOT five-scale rows.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdirSync, writeFileSync, existsSync} from 'node:fs';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';

const word = new DataView(new ArrayBuffer(4));
const bits = x => { word.setFloat32(0, x, true); return word.getUint32(0, true); };
const sub = (a,b) => a.map((x,i)=>x-b[i]);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot = (a,b) => a.reduce((s,x,i)=>s+x*b[i],0);
const sha = b => createHash('sha256').update(b).digest('hex');

function tetraFaces(vertices, ids, reverse=false) {
  return [[0,1,2],[0,3,1],[0,2,3],[1,3,2]].map(local => {
    const face=local.map(i=>ids[i]), opposite=ids.find(i=>!face.includes(i));
    const [a,b,c]=face.map(i=>vertices[i]);
    if(dot(cross(sub(b,a),sub(c,a)),sub(vertices[opposite],a))>0) [face[1],face[2]]=[face[2],face[1]];
    if(reverse) [face[1],face[2]]=[face[2],face[1]];
    return face;
  });
}
function fixture(caseId, vertices, cells, reversed=[]) {
  const triangles=cells.flatMap((cell,i)=>tetraFaces(vertices,cell,reversed.includes(i)));
  return {schema:'domain-analytic-input-v1',case_id:caseId,contract_id:'domains-per-side-analytic-labels-v1',
    scale:'analytic-development-only',vertices:vertices.map(row=>row.map(bits)),triangles};
}
export function domainAnalyticFixtures() {
  const fan=[[0,0,-1],[0,0,1],[3,0,0],[2,1,0],[-1,3,0],[-2,2,0],[-2,-2,0],[0,-3,0]];
  const fanCells=[[0,1,2,3],[0,1,4,5],[0,1,6,7]];
  const corners=[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]];
  const nested=[1,4,8].flatMap(size=>corners.map(p=>p.map(x=>x*size)));
  const separate=[[-8,0,0],[8,0,0]].flatMap(offset=>corners.map(p=>p.map((x,i)=>x+offset[i])));
  return [fixture('radial-three-tetra-v1',fan,fanCells),
    fixture('radial-three-tetra-one-reversed-v1',fan,fanCells,[1]),
    fixture('nested-tetra-deepest-first-v1',nested,[[0,1,2,3],[4,5,6,7],[8,9,10,11]]),
    fixture('disconnected-two-tetra-v1',separate,[[0,1,2,3],[4,5,6,7]])];
}
// DFI1 geometry-only transport: magic, vertex count, triangle count, then f32
// coordinate bits and u32 indices, little endian. No expected labels in input.
export function encodeDfi(fixture) {
  const words=[0x31494644,fixture.vertices.length,fixture.triangles.length,
    ...fixture.vertices.flat(),...fixture.triangles.flat()];
  const out=Buffer.alloc(words.length*4);
  words.forEach((x,i)=>{assert.ok(Number.isInteger(x)&&x>=0&&x<=0xffffffff);out.writeUInt32LE(x,i*4);});
  return out;
}
export function writeDomainAnalyticFixtures(directory) {
  assert.ok(!existsSync(directory),'refusing to reuse fixture directory');
  mkdirSync(directory,{recursive:true});
  const rows=domainAnalyticFixtures().map(f=>{
    const json=Buffer.from(JSON.stringify(f,null,2)+'\n'), binary=encodeDfi(f);
    writeFileSync(join(directory,f.case_id+'.json'),json,{flag:'wx'});
    writeFileSync(join(directory,f.case_id+'.dfi'),binary,{flag:'wx'});
    return {case_id:f.case_id,json_sha256:sha(json),dfi_sha256:sha(binary),vertices:f.vertices.length,triangles:f.triangles.length};
  });
  writeFileSync(join(directory,'manifest.json'),JSON.stringify({status:'development-only',cases:rows},null,2)+'\n',{flag:'wx'});
}
if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href) {
  assert.equal(process.argv.length,3,'usage: node domains-per-side-analytic-fixtures-v1.mjs NEW_DIRECTORY');
  writeDomainAnalyticFixtures(resolve(process.argv[2]));
}
