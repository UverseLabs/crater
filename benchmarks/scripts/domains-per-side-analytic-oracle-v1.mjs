// Independent analytic admission/output oracle. No fixture generator or library
// imports. Never derives domains from the producer's labels or connected parts.
import assert from 'node:assert/strict';
const need=(ok,msg)=>assert.ok(ok,msg);
const keys=(v,k)=>{need(v&&typeof v==='object'&&!Array.isArray(v),'object required');assert.deepEqual(Object.keys(v).sort(),k.sort());};
const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0n);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const view=new DataView(new ArrayBuffer(4));
function integerCoordinate(bits) {
  need(Number.isInteger(bits)&&bits>=0&&bits<=0xffffffff,'f32 word');
  view.setUint32(0,bits,true);const value=view.getFloat32(0,true);
  need(Number.isSafeInteger(value)&&Math.abs(value)<=64,'analytic integer coordinate bound');
  return BigInt(value);
}
function shape(caseId) {
  const tetra=[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]];
  switch(caseId) {
    case 'radial-three-tetra-v1':
    case 'radial-three-tetra-one-reversed-v1':
      return {vertices:[[0,0,-1],[0,0,1],[3,0,0],[2,1,0],[-1,3,0],[-2,2,0],[-2,-2,0],[0,-3,0]],
        cells:[[0,1,2,3],[0,1,4,5],[0,1,6,7]],outside:[0,0,0],reverse:[false,caseId.includes('one-reversed'),false]};
    case 'nested-tetra-deepest-first-v1':
      return {vertices:[1,4,8].flatMap(s=>tetra.map(p=>p.map(x=>x*s))),
        cells:[[0,1,2,3],[4,5,6,7],[8,9,10,11]],outside:[2,3,0],reverse:[false,false,false]};
    case 'disconnected-two-tetra-v1':
      return {vertices:[-8,8].flatMap(s=>tetra.map(p=>[p[0]+s,p[1],p[2]])),
        cells:[[0,1,2,3],[4,5,6,7]],outside:[0,0],reverse:[false,false]};
    default:throw new Error('unrecognized analytic case; arbitrary meshes not admitted');
  }
}
export function admitDomainAnalyticInput(input) {
  keys(input,['schema','case_id','contract_id','scale','vertices','triangles']);
  assert.equal(input.schema,'domain-analytic-input-v1');assert.equal(input.contract_id,'domains-per-side-analytic-labels-v1');
  assert.equal(input.scale,'analytic-development-only');
  const spec=shape(input.case_id),vertices=input.vertices.map(row=>{need(Array.isArray(row)&&row.length===3,'vertex width');return row.map(integerCoordinate);});
  assert.deepEqual(vertices,spec.vertices.map(p=>p.map(BigInt)),'fixed analytic embedding required');
  need(Array.isArray(input.triangles)&&input.triangles.length===spec.cells.length*4,'full tetra boundaries required');
  const expected=[],seen=spec.cells.map(()=>new Set());
  for(const face of input.triangles) {
    need(Array.isArray(face)&&face.length===3&&new Set(face).size===3,'nondegenerate triangle');
    need(face.every(v=>Number.isInteger(v)&&v>=0&&v<vertices.length),'source index bounds');
    const matches=spec.cells.map((c,i)=>c.includes(face[0])&&c.includes(face[1])&&c.includes(face[2])?i:-1).filter(i=>i>=0);
    need(matches.length===1,'one analytic source cell per triangle');const cell=matches[0];
    const omitted=spec.cells[cell].find(v=>!face.includes(v));need(!seen[cell].has(omitted),'duplicate cell facet');seen[cell].add(omitted);
    const [a,b,c]=face.map(v=>vertices[v]);
    const side=dot(cross(sub(b,a),sub(c,a)),sub(vertices[omitted],a));need(side!==0n,'zero-volume cell');
    const outward=side<0n;assert.equal(outward,!spec.reverse[cell],'declared consistent winding');
    const inside=cell+1,outside=spec.outside[cell];expected.push(outward?[outside,inside]:[inside,outside]);
  }
  need(seen.every(s=>s.size===4),'all tetra facets covered');
  return {expected_labels:expected,domain_count:spec.cells.length+1,universe:0};
}
export function auditDomainAnalyticResult(input,result) {
  const expected=admitDomainAnalyticInput(input);
  keys(result,['schema','role','case_id','contract_id','source','labels','domain_count','universe']);
  assert.equal(result.schema,'domain-analytic-result-v1');need(['photonmesh','trueform'].includes(result.role),'native role');
  assert.equal(result.case_id,input.case_id);assert.equal(result.contract_id,input.contract_id);
  keys(result.source,['vertices','triangles']);assert.deepEqual(result.source.vertices,input.vertices,'source f32 words unchanged');
  assert.deepEqual(result.source.triangles,input.triangles,'source face IDs unchanged');
  assert.equal(result.domain_count,expected.domain_count);need(Number.isInteger(result.universe)&&result.universe>=0&&result.universe<result.domain_count,'real universe label');
  need(Array.isArray(result.labels)&&result.labels.length===input.triangles.length,'two-side source face labels');
  const forward=new Map(),reverse=new Map();
  const bind=(actual,wanted)=>{
    need(Number.isInteger(actual)&&actual>=0&&actual<result.domain_count,'real label; no sentinel');
    if(forward.has(actual)) assert.equal(forward.get(actual),wanted,'split/mixed analytic domain');
    if(reverse.has(wanted)) assert.equal(reverse.get(wanted),actual,'merged analytic domains');
    forward.set(actual,wanted);reverse.set(wanted,actual);
  };
  bind(result.universe,0);
  result.labels.forEach((row,f)=>{need(Array.isArray(row)&&row.length===2,'label width');row.forEach((x,s)=>bind(x,expected.expected_labels[f][s]));});
  assert.equal(forward.size,expected.domain_count,'all domains observed');
  return {quality_gate:'passed',canonical_labels:expected.expected_labels,canonical_universe:0,domain_count:expected.domain_count,
    scope:'analytic-development-only; no scale/custom or shell-materialization certificate'};
}
