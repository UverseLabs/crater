import assert from 'node:assert/strict';

const sub = (a,b) => a.map((x,i)=>x-b[i]);
const dot = (a,b) => a.reduce((s,x,i)=>s+x*b[i],0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm = a => Math.hypot(...a);
const midpoint = (a,b) => a.map((x,i)=>(x+b[i])/2);

function segmentDistance(p,a,b) {
  const v=sub(b,a),w=sub(p,a),den=dot(v,v);
  const t=den===0?0:Math.max(0,Math.min(1,dot(w,v)/den));
  return norm(w.map((x,i)=>x-t*v[i]));
}
export function pointTriangleDistance(p,a,b,c) {
  const u=sub(b,a),v=sub(c,a),w=sub(p,a),n=cross(u,v),nn=dot(n,n);
  if(nn>0) {
    // Oriented area coordinates avoid the cancellation of a Gram determinant.
    const s=dot(cross(w,v),n)/nn,t=dot(cross(u,w),n)/nn;
    if(s>=0&&t>=0&&s+t<=1) return Math.abs(dot(w,n))/Math.sqrt(nn);
  }
  return Math.min(segmentDistance(p,a,b),segmentDistance(p,b,c),segmentDistance(p,c,a));
}
function validate(mesh) {
  assert.ok(mesh&&Array.isArray(mesh.positions)&&Array.isArray(mesh.triangles));
  assert.ok(mesh.positions.length>=3&&mesh.triangles.length>0);
  for(const p of mesh.positions) assert.ok(p.length===3&&p.every(x=>Number.isFinite(x)&&Math.abs(x)<=1e6));
  for(const t of mesh.triangles) assert.ok(t.length===3&&new Set(t).size===3&&t.every(i=>Number.isInteger(i)&&i>=0&&i<mesh.positions.length));
}
export function directedSurfaceDiagnostics(source,target,depth=2) {
  validate(source);validate(target);
  assert.ok(Number.isInteger(depth)&&depth>=0&&depth<=5);
  // Fail before allocating/subdividing if this deliberately exhaustive oracle is too costly.
  const evaluations=source.triangles.length*4**depth*3*target.triangles.length;
  assert.ok(Number.isSafeInteger(evaluations)&&evaluations<=20_000_000,'surface diagnostic work budget exceeded');
  const targetFaces=target.triangles.map(t=>t.map(i=>target.positions[i]));
  let sampledMax=0,maxCoverRadius=0,leafCount=0,witness=null;
  function visit(a,b,c,level,sourceFace) {
    if(level>0) {
      const ab=midpoint(a,b),bc=midpoint(b,c),ca=midpoint(c,a);
      visit(a,ab,ca,level-1,sourceFace);visit(ab,b,bc,level-1,sourceFace);
      visit(ca,bc,c,level-1,sourceFace);visit(ab,bc,ca,level-1,sourceFace);return;
    }
    leafCount++;
    const radius=Math.max(norm(sub(a,b)),norm(sub(b,c)),norm(sub(c,a)));
    maxCoverRadius=Math.max(maxCoverRadius,radius);
    for(const p of [a,b,c]) {
      let nearest=Infinity,nearestFace=-1;
      for(const [i,[x,y,z]] of targetFaces.entries()) {
        const distance=pointTriangleDistance(p,x,y,z);
        if(distance<nearest) {nearest=distance;nearestFace=i;}
      }
      if(witness===null||nearest>sampledMax) {
        sampledMax=nearest;witness={source_face:sourceFace,point:[...p],nearest_target_face:nearestFace};
      }
    }
  }
  for(const [i,t] of source.triangles.entries()) visit(...t.map(i=>source.positions[i]),depth,i);
  // Distance to a set is 1-Lipschitz. Every leaf point is within its diameter
  // of a sampled corner. This enclosing expression is valid in real arithmetic;
  // JS floating-point evaluation is NOT an outward-rounded certification.
  return {sampled_max_distance:sampledMax,cover_radius:maxCoverRadius,
    enclosing_expression:sampledMax+maxCoverRadius,leaf_count:leafCount,
    point_triangle_evaluations:evaluations,depth,witness,numerically_certified:false};
}
export function bidirectionalSurfaceDiagnostics(a,b,depth=2) {
  const forward=directedSurfaceDiagnostics(a,b,depth),reverse=directedSurfaceDiagnostics(b,a,depth);
  return {forward,reverse,sampled_max_distance:Math.max(forward.sampled_max_distance,reverse.sampled_max_distance),
    enclosing_expression:Math.max(forward.enclosing_expression,reverse.enclosing_expression),
    quality_admitted:false,timing_permitted:false};
}
