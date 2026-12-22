import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {pointTriangleDistance} from './remesh-surface-diagnostics.mjs';

const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0n);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function units(x) {
 const b=Buffer.alloc(4);b.writeFloatLE(x);const bits=b.readUInt32LE();
 const e=(bits>>>23)&255,m=BigInt(bits&0x7fffff);
 const magnitude=e===0?m:(m+0x800000n)<<BigInt(e-1);
 return bits>>>31?-magnitude:magnitude;
}
function validate(mesh) {
 assert.ok(mesh&&Array.isArray(mesh.positions)&&Array.isArray(mesh.triangles));
 assert.ok(mesh.positions.length>=3&&mesh.positions.length<=32768&&mesh.triangles.length>=1&&mesh.triangles.length<=8192);
 for(const p of mesh.positions) assert.ok(p.length===3&&p.every(x=>Number.isFinite(x)&&Math.fround(x)===x),'exact f32 positions required');
 for(const t of mesh.triangles) assert.ok(t.length===3&&t.every(i=>Number.isInteger(i)&&i>=0&&i<mesh.positions.length));
}
function geometryHash(mesh) {
 const bytes=Buffer.alloc(8+12*(mesh.positions.length+mesh.triangles.length));
 bytes.writeUInt32LE(mesh.positions.length);bytes.writeUInt32LE(mesh.triangles.length,4);
 let offset=8;
 for(const p of mesh.positions)for(const x of p){bytes.writeFloatLE(x,offset);offset+=4;}
 for(const t of mesh.triangles)for(const i of t){bytes.writeUInt32LE(i,offset);offset+=4;}
 return createHash('sha256').update(bytes).digest('hex');
}
export function orderedF32GeometryHash(mesh) {validate(mesh);return geometryHash(mesh);}
function toleranceBits(tolerance) {
 const bytes=Buffer.alloc(4);bytes.writeFloatLE(tolerance===0?0:tolerance);return bytes.readUInt32LE();
}
function context(source,target,tolerance,maxDepth) {
 validate(source);validate(target);
 assert.ok(Number.isInteger(maxDepth)&&maxDepth>=0&&maxDepth<=8);
 assert.ok(Number.isFinite(tolerance)&&tolerance>=0&&Math.fround(tolerance)===tolerance,'exact nonnegative f32 tolerance required');
 const shift=BigInt(maxDepth),scale=Number(1n<<BigInt(149+maxDepth));
 const convert=m=>m.positions.map(p=>p.map(x=>units(x)<<shift));
 const a=convert(source),b=convert(target),radius=units(tolerance)<<shift;
 return {sourceFaces:source.triangles.map(t=>t.map(i=>a[i])),targetFaces:target.triangles.map(t=>t.map(i=>b[i])),
  squaredRadius:radius*radius,scale};
}
function children([a,b,c]) {
 const mid=(a,b)=>a.map((x,i)=>{const sum=x+b[i];assert.equal(sum%2n,0n);return sum/2n;});
 const ab=mid(a,b),bc=mid(b,c),ca=mid(c,a);
 return [[a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]];
}
// All operations and comparisons below are exact integer/rational arithmetic.
export function exactPointWithinTriangle(p,[a,b,c],squaredRadius) {
 assert.ok(typeof squaredRadius==='bigint'&&squaredRadius>=0n);
 const u=sub(b,a),v=sub(c,a),w=sub(p,a);
 const uu=dot(u,u),vv=dot(v,v),uv=dot(u,v),wu=dot(w,u),wv=dot(w,v);
 const denominator=uu*vv-uv*uv;
 if(denominator>0n) {
  const s=wu*vv-wv*uv,t=wv*uu-wu*uv;
  if(s>=0n&&t>=0n&&s+t<=denominator) {
   const n=cross(u,v),signed=dot(w,n);
   return signed*signed<=squaredRadius*dot(n,n);
  }
 }
 for(const [x,y] of [[a,b],[b,c],[c,a]]) {
  const edge=sub(y,x),delta=sub(p,x),dd=dot(edge,edge),wd=dot(delta,edge),ww=dot(delta,delta);
  if(dd===0n||wd<=0n) {if(ww<=squaredRadius)return true;}
  else if(wd>=dd) {const end=sub(p,y);if(dot(end,end)<=squaredRadius)return true;}
  else if(ww*dd-wd*wd<=squaredRadius*dd)return true;
 }
 return false;
}

// Convexity of distance to ONE convex target triangle supplies a whole-leaf
// bound from its three corners. Using different nearest facets per corner
// would be unsound. Approximate candidate ordering can only cause inconclusive
// results; acceptance is exclusively the exact common-facet predicate.
export function certifyDirectedSurfaceBound(source,target,tolerance,options={}) {
 const {maxDepth=5,maxNodes=50000,maxEvaluations=1000000,maxOrderingEvaluations=2000000,maxBoxEvaluations=2000000,candidateCount=8}=options;
 assert.ok(Number.isInteger(maxNodes)&&maxNodes>0&&maxNodes<=200000);
 assert.ok(Number.isInteger(maxEvaluations)&&maxEvaluations>0&&maxEvaluations<=4000000);
 assert.ok(Number.isInteger(candidateCount)&&candidateCount>0&&candidateCount<=32);
 assert.ok(Number.isInteger(maxOrderingEvaluations)&&maxOrderingEvaluations>0&&maxOrderingEvaluations<=8000000);
 assert.ok(Number.isInteger(maxBoxEvaluations)&&maxBoxEvaluations>0&&maxBoxEvaluations<=8000000);
 const ctx=context(source,target,tolerance,maxDepth),cover=[];
 const targetFloat=target.triangles.map(t=>t.map(i=>target.positions[i]));
 const bounds=t=>[0,1,2].map(k=>({min:t.reduce((s,p)=>p[k]<s?p[k]:s,t[0][k]),max:t.reduce((s,p)=>p[k]>s?p[k]:s,t[0][k])}));
 const targetBounds=ctx.targetFaces.map(bounds),radius=units(tolerance)<<BigInt(maxDepth);
 let evaluations=0,visited=0,orderingEvaluations=0,boxEvaluations=0,reason=null;
 function visit(triangle,sourceFace,path,pool) {
  if(++visited>maxNodes) {reason='work-budget';return false;}
  const box=bounds(triangle),loose=[];
  for(const i of pool) {
   if(++boxEvaluations>maxBoxEvaluations){reason='work-budget';return false;}
   // Exact necessary overlap for any point of this leaf near a target facet.
   // This looser pool can safely be inherited by every child; a common-facet
   // pool requiring ALL parent corners cannot safely be inherited.
   if(targetBounds[i].every((b,k)=>b.max>=box[k].min-radius&&b.min<=box[k].max+radius))loose.push(i);
  }
  const common=loose.filter(i=>targetBounds[i].every((b,k)=>b.max>=box[k].max-radius&&b.min<=box[k].min+radius));
  orderingEvaluations+=common.length;
  if(orderingEvaluations>maxOrderingEvaluations){reason='work-budget';return false;}
  const centroid=triangle[0].map((_,i)=>triangle.reduce((s,p)=>s+Number(p[i])/ctx.scale,0)/3);
  const candidates=common.map(i=>({i,distance:pointTriangleDistance(centroid,...targetFloat[i])}))
   .sort((a,b)=>a.distance-b.distance||a.i-b.i).slice(0,candidateCount);
  for(const {i} of candidates) {
   let within=true;
   for(const point of triangle) {
    if(++evaluations>maxEvaluations){reason='work-budget';return false;}
    if(!exactPointWithinTriangle(point,ctx.targetFaces[i],ctx.squaredRadius)){within=false;break;}
   }
   if(within){cover.push({source_face:sourceFace,path,target_face:i});return true;}
  }
  if(path.length===maxDepth){reason='depth-or-candidate-limit';return false;}
  return children(triangle).every((child,i)=>visit(child,sourceFace,path+i,loose));
 }
 const all=ctx.targetFaces.map((_,i)=>i);
 const proved=ctx.sourceFaces.every((t,i)=>visit(t,i,'',all));
 return {schema:'exact-common-facet-surface-bound-2',proved,tolerance:tolerance===0?0:tolerance,tolerance_bits:toleranceBits(tolerance),
  source_geometry_sha256:geometryHash(source),target_geometry_sha256:geometryHash(target),max_depth:maxDepth,
  cover:proved?cover:[],evaluations,visited,ordering_evaluations:orderingEvaluations,box_evaluations:boxEvaluations,reason,
  complete_quality_admitted:false,timing_permitted:false};
}

export function replayDirectedSurfaceBound(source,target,tolerance,proof) {
 assert.deepEqual(Object.keys(proof).sort(),['schema','proved','tolerance','tolerance_bits','source_geometry_sha256','target_geometry_sha256',
  'max_depth','cover','evaluations','visited','ordering_evaluations','box_evaluations','reason','complete_quality_admitted','timing_permitted'].sort());
 assert.equal(proof.schema,'exact-common-facet-surface-bound-2');assert.equal(proof.proved,true);
 assert.equal(proof.complete_quality_admitted,false);assert.equal(proof.timing_permitted,false);assert.equal(proof.reason,null);
 assert.equal(proof.tolerance,tolerance===0?0:tolerance);assert.ok(Array.isArray(proof.cover)&&proof.cover.length<=200000);
 const ctx=context(source,target,tolerance,proof.max_depth),leaves=new Map(),prefixes=new Set();
 assert.equal(proof.tolerance_bits,toleranceBits(tolerance));
 assert.equal(proof.source_geometry_sha256,geometryHash(source));assert.equal(proof.target_geometry_sha256,geometryHash(target));
 for(const [key,limit] of [['evaluations',4000000],['visited',200000],['ordering_evaluations',8000000],['box_evaluations',8000000]])
  assert.ok(Number.isInteger(proof[key])&&proof[key]>=0&&proof[key]<=limit);
 assert.ok(proof.evaluations>=3*proof.cover.length);
 assert.equal(proof.visited,(4*proof.cover.length-ctx.sourceFaces.length)/3,'coverage forest node count changed');
 for(const leaf of proof.cover) {
  assert.deepEqual(Object.keys(leaf).sort(),['source_face','path','target_face'].sort());
  assert.ok(Number.isInteger(leaf.source_face)&&leaf.source_face>=0&&leaf.source_face<ctx.sourceFaces.length);
  assert.ok(Number.isInteger(leaf.target_face)&&leaf.target_face>=0&&leaf.target_face<ctx.targetFaces.length);
  assert.ok(typeof leaf.path==='string'&&/^[0-3]*$/.test(leaf.path)&&leaf.path.length<=proof.max_depth);
  const key=leaf.source_face+':'+leaf.path;assert.ok(!leaves.has(key),'duplicate coverage leaf');leaves.set(key,leaf);
  for(let n=0;n<=leaf.path.length;n++)prefixes.add(leaf.source_face+':'+leaf.path.slice(0,n));
 }
 let consumed=0;
 function visit(triangle,sourceFace,path) {
  const key=sourceFace+':'+path,leaf=leaves.get(key);
  if(leaf){consumed++;for(const point of triangle)assert.ok(exactPointWithinTriangle(point,ctx.targetFaces[leaf.target_face],ctx.squaredRadius),'invalid exact corner bound');return;}
  assert.ok(prefixes.has(key)&&path.length<proof.max_depth,'incomplete triangle coverage');
  children(triangle).forEach((child,i)=>visit(child,sourceFace,path+i));
 }
 ctx.sourceFaces.forEach((t,i)=>visit(t,i,''));
 assert.equal(consumed,proof.cover.length,'overlapping or unreachable coverage leaves');
 return true;
}
