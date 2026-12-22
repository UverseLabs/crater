import assert from 'node:assert/strict';
import {orderedF32GeometryHash} from './remesh-exact-surface-bound.mjs';

const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0n);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const zero=a=>a.every(x=>x===0n);
const delta=(point,a)=>point.n.map((x,i)=>x-a[i]*point.d);
const point=p=>({n:p,d:1n});
function units(x) {
 const b=Buffer.alloc(4);b.writeFloatLE(x);const bits=b.readUInt32LE(),e=(bits>>>23)&255,m=BigInt(bits&0x7fffff);
 const n=e===0?m:(m+0x800000n)<<BigInt(e-1);return bits>>>31?-n:n;
}
function rational(n,d) {assert.notEqual(d,0n);return d<0n?{n:n.map(x=>-x),d:-d}:{n,d};}
function inside(p,face) {
 if(dot(delta(p,face.p[0]),face.normal)!==0n)return false;
 return face.p.every((a,i)=>dot(cross(sub(face.p[(i+1)%3],a),delta(p,a)),face.normal)>=0n);
}
function edgePlanePoints(from,to,emit) {
 for(let i=0;i<3;i++) {
  const a=from.p[i],b=from.p[(i+1)%3],da=dot(sub(a,to.p[0]),to.normal),db=dot(sub(b,to.p[0]),to.normal);
  if(da===0n&&inside(point(a),to))emit(point(a));
  if(db===0n&&inside(point(b),to))emit(point(b));
  if((da<0n&&db>0n)||(da>0n&&db<0n)) {
   const p=rational(a.map((x,k)=>b[k]*da-x*db),da-db);
   if(inside(p,to))emit(p);
  }
 }
}
function coplanarPoints(a,b,emit) {
 for(const p of a.p)if(inside(point(p),b))emit(point(p));
 for(const p of b.p)if(inside(point(p),a))emit(point(p));
 const drop=a.normal.findIndex(x=>x!==0n),axes=[0,1,2].filter(i=>i!==drop);
 const cross2=(u,v)=>u[axes[0]]*v[axes[1]]-u[axes[1]]*v[axes[0]];
 for(let i=0;i<3;i++)for(let j=0;j<3;j++) {
  const p=a.p[i],q=b.p[j],r=sub(a.p[(i+1)%3],p),s=sub(b.p[(j+1)%3],q),qp=sub(q,p);
  let d=cross2(r,s),t=cross2(qp,s),u=cross2(qp,r);
  if(d===0n)continue; // Collinear-overlap extremes are vertices contained above.
  if(d<0n){d=-d;t=-t;u=-u;}
  if(t>=0n&&t<=d&&u>=0n&&u<=d)emit(rational(p.map((x,k)=>x*d+r[k]*t),d));
 }
}
function allowed(p,shared,positions) {
 if(shared.length===0)return false;
 const a=positions[shared[0]],r=delta(p,a);
 if(shared.length===1)return zero(r);
 const edge=sub(positions[shared[1]],a),projection=dot(r,edge);
 return zero(cross(r,edge))&&projection>=0n&&projection<=dot(edge,edge)*p.d;
}
function unexpected(a,b,positions) {
 const shared=a.indices.filter(i=>b.indices.includes(i));
 if(shared.length===3)return true; // Duplicate facet, not a legal adjacency.
 let bad=false;
 const emit=p=>{if(!allowed(p,shared,positions))bad=true;};
 const signs=a.p.map(p=>dot(sub(p,b.p[0]),b.normal));
 if(signs.every(x=>x>0n)||signs.every(x=>x<0n))return false;
 const reverse=b.p.map(p=>dot(sub(p,a.p[0]),a.normal));
 if(reverse.every(x=>x>0n)||reverse.every(x=>x<0n))return false;
 if(signs.every(x=>x===0n))coplanarPoints(a,b,emit);
 else {edgePlanePoints(a,b,emit);edgePlanePoints(b,a,emit);}
 return bad;
}

// Shared exact narrowphase for independently validated large-mesh audits.
// Inputs are integer-coordinate faces with indices/p/normal, all in one scale.
// This does not change the remeshing validator, budgets or broadphase below.
export function exactIndexedPairUnexpected(a,b,positions) {
 return unexpected(a,b,positions);
}

// Strict indexed-triangle-complex check: every pair may intersect only in its
// common indexed vertex/edge. Unindexed seam/tangent contacts are reported too;
// callers must not treat this as a generic ban on intentionally aliased seams.
export function auditExactTriangleContacts(mesh,{maxPairs=2000000,broadPhase='sweep',tracePairs=null}={}) {
 const geometryHash=orderedF32GeometryHash(mesh);
 assert.ok(Number.isInteger(maxPairs)&&maxPairs>0&&maxPairs<=4000000);
 assert.ok(broadPhase==='sweep'||broadPhase==='all-pairs');
 assert.ok(tracePairs===null||typeof tracePairs==='function');
 let positions=mesh.positions.map(p=>p.map(units));
 // Remove a common exact power of two to keep typical f32 determinants small.
 let shift=277;
 for(const p of positions)for(const x of p)if(x!==0n) {
  const binary=(x<0n?-x:x).toString(2);shift=Math.min(shift,binary.length-1-binary.lastIndexOf('1'));
 }
 const divisor=1n<<BigInt(shift);positions=positions.map(p=>p.map(x=>x/divisor));
 const faces=mesh.triangles.map((indices,id)=>{
  assert.equal(new Set(indices).size,3,'distinct triangle indices required');
  const p=indices.map(i=>positions[i]),normal=cross(sub(p[1],p[0]),sub(p[2],p[0]));
  assert.ok(!zero(normal),'nondegenerate triangles required');
  const box=[0,1,2].map(k=>({min:p.reduce((s,q)=>q[k]<s?q[k]:s,p[0][k]),max:p.reduce((s,q)=>q[k]>s?q[k]:s,p[0][k])}));
  return {id,indices,p,normal,box};
 }).sort((a,b)=>a.box[0].min<b.box[0].min?-1:a.box[0].min>b.box[0].min?1:a.id-b.id);
 let broadPairs=0,tested=0,contactCount=0;const examples=[];
 for(let i=0;i<faces.length;i++)for(let j=i+1;j<faces.length;j++) {
  const a=faces[i],b=faces[j];if(broadPhase==='sweep'&&b.box[0].min>a.box[0].max)break;
  if(++broadPairs>maxPairs)return {schema:'exact-indexed-triangle-contacts-1',geometry_sha256:geometryHash,
   completed:false,intersection_free:null,reason:'work-budget',broad_phase:broadPhase,broad_pairs:broadPairs,tested_pairs:tested,
   unexpected_pair_count:contactCount,examples,full_quality_admitted:false,timing_permitted:false};
  if(a.box.some((box,k)=>box.max<b.box[k].min||b.box[k].max<box.min))continue;
  tested++;
  const bad=unexpected(a,b,positions);
  if(tracePairs)tracePairs(Math.min(a.id,b.id),Math.max(a.id,b.id),bad);
  if(bad){contactCount++;if(examples.length<32)examples.push([a.id,b.id]);}
 }
 return {schema:'exact-indexed-triangle-contacts-1',geometry_sha256:geometryHash,
  completed:true,intersection_free:contactCount===0,reason:null,broad_phase:broadPhase,broad_pairs:broadPairs,tested_pairs:tested,
  unexpected_pair_count:contactCount,examples,full_quality_admitted:false,timing_permitted:false};
}
