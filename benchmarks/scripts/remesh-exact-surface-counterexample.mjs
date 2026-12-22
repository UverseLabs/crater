import assert from 'node:assert/strict';
import {orderedF32GeometryHash,exactPointWithinTriangle} from './remesh-exact-surface-bound.mjs';
import {pointTriangleDistance} from './remesh-surface-diagnostics.mjs';

function units(x) {
 const b=Buffer.alloc(4);b.writeFloatLE(x);const bits=b.readUInt32LE(),e=(bits>>>23)&255,m=BigInt(bits&0x7fffff);
 const n=e===0?m:(m+0x800000n)<<BigInt(e-1);return bits>>>31?-n:n;
}
function toleranceBits(tolerance) {
 assert.ok(Number.isFinite(tolerance)&&tolerance>=0&&Math.fround(tolerance)===tolerance,'finite nonnegative f32 tolerance required');
 const b=Buffer.alloc(4);b.writeFloatLE(tolerance===0?0:tolerance);return b.readUInt32LE();
}
function split([a,b,c]) {
 const midpoint=(a,b)=>a.map((x,k)=>{assert.equal((x+b[k])%2n,0n);return (x+b[k])/2n;});
 const ab=midpoint(a,b),bc=midpoint(b,c),ca=midpoint(c,a);
 return [[a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]];
}
function pointAt(source,spec) {
 assert.deepEqual(Object.keys(spec).sort(),['corner','path','source_face']);
 assert.ok(Number.isInteger(spec.source_face)&&spec.source_face>=0&&spec.source_face<source.triangles.length);
 assert.ok(typeof spec.path==='string'&&/^[0-3]{0,8}$/.test(spec.path));
 assert.ok(Number.isInteger(spec.corner)&&spec.corner>=0&&spec.corner<=2);
 const shift=BigInt(spec.path.length);
 let triangle=source.triangles[spec.source_face].map(i=>source.positions[i].map(x=>units(x)<<shift));
 for(const c of spec.path)triangle=split(triangle)[Number(c)];
 return {point:triangle[spec.corner],shift};
}
// A negative witness requires exclusion from EVERY target facet. A floating
// sample, missing candidate, incomplete loop or near facet cannot prove failure.
export function certifySurfacePointOutside(source,target,tolerance,spec) {
 const sourceHash=orderedF32GeometryHash(source),targetHash=orderedF32GeometryHash(target),bits=toleranceBits(tolerance);
 const {point,shift}=pointAt(source,spec),radius=units(tolerance)<<shift;
 const targetPositions=target.positions.map(p=>p.map(x=>units(x)<<shift));
 let checked=0,nearFace=null;
 for(const [i,t]of target.triangles.entries()) {
  checked++;
  if(exactPointWithinTriangle(point,t.map(v=>targetPositions[v]),radius*radius)){nearFace=i;break;}
 }
 return {schema:'exact-surface-point-counterexample-1',source_geometry_sha256:sourceHash,target_geometry_sha256:targetHash,
  tolerance_bits:bits,point_spec:{...spec},proved_outside:nearFace===null,target_faces_checked:checked,near_target_face:nearFace,
  full_quality_admitted:false,timing_permitted:false};
}
export function replaySurfaceCounterexample(source,target,tolerance,proof) {
 assert.equal(proof.proved_outside,true,'a non-counterexample cannot be replayed as a violation');
 const actual=certifySurfacePointOutside(source,target,tolerance,proof.point_spec);
 assert.deepEqual(proof,actual,'negative witness or geometry/tolerance identity changed');
 assert.equal(actual.target_faces_checked,target.triangles.length);
 return true;
}
export function findDirectedSurfaceCounterexample(source,target,tolerance,{sampleDepth=1,maxOrderingEvaluations=8000000,maxWitnesses=32}={}) {
 orderedF32GeometryHash(source);orderedF32GeometryHash(target);toleranceBits(tolerance);
 assert.ok(Number.isInteger(sampleDepth)&&sampleDepth>=0&&sampleDepth<=2);
 assert.ok(Number.isInteger(maxOrderingEvaluations)&&maxOrderingEvaluations>0&&maxOrderingEvaluations<=8000000);
 assert.ok(Number.isInteger(maxWitnesses)&&maxWitnesses>0&&maxWitnesses<=32);
 const points=new Map();
 function visit(triangle,face,path) {
  if(path.length<sampleDepth){for(const [i,t]of split(triangle).entries())visit(t,face,path+i);return;}
  for(let corner=0;corner<3;corner++){
   const p=triangle[corner],key=p.join(':');
   if(!points.has(key))points.set(key,{point:p,spec:{source_face:face,path,corner}});
  }
 }
 const shift=BigInt(sampleDepth),scale=Number(1n<<BigInt(149+sampleDepth));
 for(const [i,t]of source.triangles.entries())visit(t.map(v=>source.positions[v].map(x=>units(x)<<shift)),i,'');
 const orderingWork=points.size*target.triangles.length;
 if(orderingWork>maxOrderingEvaluations)return {proved_violation:false,reason:'diagnostic-ordering-budget',sampled_points:points.size,ordering_evaluations:0,witness:null,timing_permitted:false};
 const targetFloat=target.triangles.map(t=>t.map(v=>target.positions[v]));
 const ranked=[...points.values()].map(({point,spec})=>{
  const p=point.map(x=>Number(x)/scale);let distance=Infinity;
  for(const t of targetFloat)distance=Math.min(distance,pointTriangleDistance(p,...t));
  return {spec,distance};
 }).sort((a,b)=>b.distance-a.distance||a.spec.source_face-b.spec.source_face||a.spec.path.localeCompare(b.spec.path)||a.spec.corner-b.spec.corner);
 for(const candidate of ranked.slice(0,maxWitnesses)) {
  const proof=certifySurfacePointOutside(source,target,tolerance,candidate.spec);
  if(proof.proved_outside){replaySurfaceCounterexample(source,target,tolerance,proof);return {proved_violation:true,reason:null,sampled_points:points.size,
   ordering_evaluations:orderingWork,witness:proof,approximate_witness_distance:candidate.distance,timing_permitted:false};}
 }
 return {proved_violation:false,reason:'no-exact-witness-in-selected-samples',sampled_points:points.size,
  ordering_evaluations:orderingWork,witness:null,timing_permitted:false};
}
