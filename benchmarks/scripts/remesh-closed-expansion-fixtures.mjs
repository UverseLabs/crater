import assert from 'node:assert/strict';

// Prospective fixtures from REMESH_CLOSED_EXPANSION_CONTRACT.md. Do not tune
// these buffers or L in response to either library's output.
export function closedExpansionHoldouts() {
 let positions=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
 let triangles=[[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]];
 for(let level=0;level<3;level++) {
  const mids=new Map(),next=[];
  function mid(a,b) {
   const key=Math.min(a,b)+':'+Math.max(a,b);if(mids.has(key))return mids.get(key);
   const p=positions[a].map((x,k)=>(x+positions[b][k])/2),length=Math.hypot(...p),id=positions.length;
   positions.push(p.map(x=>Math.fround(x/length)));mids.set(key,id);return id;
  }
  for(const [a,b,c] of triangles){const ab=mid(a,b),bc=mid(b,c),ca=mid(c,a);next.push([a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]);}
  triangles=next;
 }
 assert.equal(triangles.length,512);
 const transform=(axes,center)=>positions.map(p=>p.map((x,k)=>Math.fround(Math.fround(x*axes[k])+center[k])));
 const round=transform([1,1,1],[.25,-.125,.5]);
 const triaxial=transform([1.125,.875,1],[-.3125,.1875,-.125]);
 const second=triaxial.map(p=>[Math.fround(p[0]+3.75),p[1],p[2]]);
 const length=Math.fround(.12);
 return [{id:'rmp-holdout-round-512',mesh:{positions:round,triangles},length},
  {id:'rmp-holdout-triaxial-512',mesh:{positions:triaxial,triangles},length},
  {id:'rmp-holdout-two-shells-1024',mesh:{positions:triaxial.concat(second),triangles:triangles.concat(triangles.map(t=>t.map(i=>i+triaxial.length)))},length}];
}
