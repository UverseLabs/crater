// Exact signed-ray component, conditional on independent closed embedding.
import assert from 'node:assert/strict';
import { auditLevelSetIndexedTopology } from './level-set-indexed-topology.mjs';

const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const dot=(a,b)=>a.reduce((sum,x,i)=>sum+x*b[i],0n);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function units(value) {
  assert.ok(Number.isFinite(value)&&Math.fround(value)===value,'finite exact f32 required');
  const bytes=Buffer.alloc(4);bytes.writeFloatLE(value);const bits=bytes.readUInt32LE();
  const exponent=(bits>>>23)&255,mantissa=BigInt(bits&0x7fffff);
  const magnitude=exponent===0?mantissa:(mantissa+0x800000n)<<BigInt(exponent-1);
  return bits>>>31?-magnitude:magnitude;
}

export function auditExactLevelSetContainment(mesh,center,{maxAttempts=128,maxFaceEvaluations=64000000}={}) {
  assert.ok(Array.isArray(center)&&center.length===3);
  assert.ok(Number.isSafeInteger(maxAttempts)&&maxAttempts>0&&maxAttempts<=128);
  assert.ok(Number.isSafeInteger(maxFaceEvaluations)&&maxFaceEvaluations>0&&maxFaceEvaluations<=64000000);
  const query=center.map(units),geometryHash=auditLevelSetIndexedTopology(mesh).geometry_sha256;
  const positions=mesh.positions.map(p=>p.map(units));
  const faces=mesh.triangles.map(indices=>{
    const p=indices.map(i=>sub(positions[i],query)),normal=cross(sub(p[1],p[0]),sub(p[2],p[0]));
    assert.ok(normal.some(x=>x!==0n),'nondegenerate triangles required');
    return {p,normal,signed:dot(p[0],normal)};
  });
  let evaluations=0,attempts=0,ambiguousAttempts=0;
  const result=(values)=>({schema:'photonmesh-exact-level-set-containment-1',geometry_sha256:geometryHash,
    center:[...center],max_attempts:maxAttempts,max_face_evaluations:maxFaceEvaluations,
    attempts,ambiguous_attempts:ambiguousAttempts,face_evaluations:evaluations,
    full_quality_admitted:false,timing_permitted:false,...values});
  for(const face of faces) {
    if(++evaluations>maxFaceEvaluations) return result({completed:false,contained:null,reason:'face-evaluation-budget',winding:null,direction:null});
    if(face.signed===0n && face.p.every((start,i)=>dot(cross(sub(face.p[(i+1)%3],start),start.map(x=>-x)),face.normal)>=0n))
      return result({completed:true,contained:false,reason:'center-on-boundary',winding:null,direction:null});
  }
  for(let k=1;k<=maxAttempts;k++) {
    attempts++; const d=[1n,BigInt(k),BigInt(k*k)];
    let ambiguous=false,winding=0,exits=0,entries=0;
    for(const face of faces) {
      if(++evaluations>maxFaceEvaluations) return result({completed:false,contained:null,reason:'face-evaluation-budget',winding:null,direction:null});
      const nd=dot(face.normal,d);
      if(nd===0n) {if(face.signed===0n){ambiguous=true;break;}continue;}
      if(face.signed===0n || (face.signed>0n)!==(nd>0n)) continue; // Only t>0.
      let denominator=nd,point=d.map(x=>x*face.signed);
      if(denominator<0n){denominator=-denominator;point=point.map(x=>-x);}
      const signs=face.p.map((start,i)=>dot(cross(sub(face.p[(i+1)%3],start),point.map((x,j)=>x-start[j]*denominator)),face.normal));
      if(signs.some(x=>x<0n)) continue;
      if(signs.some(x=>x===0n)){ambiguous=true;break;}
      if(nd>0n){winding++;exits++;}else{winding--;entries++;}
    }
    if(ambiguous){ambiguousAttempts++;continue;}
    return result({completed:true,contained:winding===1,reason:null,winding,exits,entries,direction:d.map(String)});
  }
  return result({completed:false,contained:null,reason:'ambiguous-directions-exhausted',winding:null,direction:null});
}
