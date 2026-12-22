import assert from 'node:assert/strict';
import {auditRemeshStructure} from './remesh-capability-core.mjs';
import {orderedF32GeometryHash} from './remesh-exact-surface-bound.mjs';

const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0n);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function units(x) {
 const bytes=Buffer.alloc(4);bytes.writeFloatLE(x);const b=bytes.readUInt32LE(),e=(b>>>23)&255,m=BigInt(b&0x7fffff);
 const n=e===0?m:(m+0x800000n)<<BigInt(e-1);return b>>>31?-n:n;
}
export function integerSquareRoot(n) {
 assert.ok(typeof n==='bigint'&&n>=0n);
 if(n<2n)return n;
 let x=1n<<BigInt(Math.ceil(n.toString(2).length/2));
 for(;;){const next=(x+n/x)/2n;if(next>=x)return x;x=next;}
}
// Encloses twice area in units 2^-298, with 64 additional fractional bits.
export function exactAreaEnclosure(squaredCrossLengths) {
 let lower=0n,upper=0n;
 for(const n of squaredCrossLengths){const scaled=n<<128n,r=integerSquareRoot(scaled);lower+=r;upper+=r+(r*r===scaled?0n:1n);}
 return {lower,upper};
}
export function compareAreaEnclosures(source,output) {
 assert.ok(source.lower>0n&&source.upper>=source.lower&&output.lower>=0n&&output.upper>=output.lower);
 if(100n*output.lower>=99n*source.upper&&100n*output.upper<=101n*source.lower)return 'pass';
 if(100n*output.upper<99n*source.lower||100n*output.lower>101n*source.upper)return 'fail';
 return 'inconclusive';
}
export function exactVolumeWithinOnePercent(source,output) {
 assert.ok(typeof source==='bigint'&&source>0n&&typeof output==='bigint');
 return output>0n&&100n*(output>source?output-source:source-output)<=source;
}
export function exactTriangleShape(sides,crossSquared) {
 assert.ok(sides.length===3&&sides.every(x=>typeof x==='bigint'&&x>0n)&&typeof crossSquared==='bigint'&&crossSquared>0n);
 const anglePass=128n*crossSquared>=sides[0]*sides[1]&&128n*crossSquared>=sides[0]*sides[2]&&128n*crossSquared>=sides[1]*sides[2];
 const longest=sides.reduce((a,b)=>a>b?a:b);
 return {anglePass,aspectPass:longest*longest<=144n*crossSquared};
}
export function exactEdgeDelivery(sorted,L2) {
 assert.ok(sorted.length>0&&sorted.every(x=>typeof x==='bigint'&&x>0n)&&typeof L2==='bigint'&&L2>0n);
 for(let i=1;i<sorted.length;i++)assert.ok(sorted[i]>=sorted[i-1]);
 const N=sorted.length,edgeSquared={min:sorted[0],p05:sorted[Math.floor((5*N-1)/100)],median:sorted[Math.floor((N-1)/2)],
  p95:sorted[Math.floor((95*N-1)/100)],max:sorted[N-1]};
 const e=edgeSquared;
 return {edgeSquared,pass:4n*e.p05>=L2&&4n*e.median>=L2&&4n*e.median<=9n*L2&&4n*e.p95<=9n*L2&&e.max<=4n*L2};
}
function components(mesh,twoShells) {
 const p=mesh.positions.map(v=>v.map(units)),adj=mesh.triangles.map(()=>[]),edgeFaces=new Map();
 for(const [i,t]of mesh.triangles.entries())for(let k=0;k<3;k++){
  const a=t[k],b=t[(k+1)%3],key=Math.min(a,b)+':'+Math.max(a,b);
  if(edgeFaces.has(key)){const j=edgeFaces.get(key);adj[i].push(j);adj[j].push(i);}else edgeFaces.set(key,i);
 }
 const seen=new Set(),result=new Map(),separator=units(1.5);
 for(let start=0;start<adj.length;start++)if(!seen.has(start)){
  const faces=[start];seen.add(start);
  for(let i=0;i<faces.length;i++)for(const j of adj[faces[i]])if(!seen.has(j)){seen.add(j);faces.push(j);}
  const vertices=new Set(faces.flatMap(i=>mesh.triangles[i]));
  let id='single';
  if(twoShells){
   if([...vertices].every(i=>p[i][0]<separator))id='left';
   else if([...vertices].every(i=>p[i][0]>separator))id='right';
   else return {error:'component spans or touches the matching separator'};
  }
  if(result.has(id))return {error:'multiple components in one matching region'};
  const lengths=new Map(),crossSquares=[];let volume6=0n,angleFailures=0,aspectFailures=0;
  for(const i of faces){const t=mesh.triangles[i],[a,b,c]=t.map(v=>p[v]);
   const ab=sub(b,a),ac=sub(c,a),bc=sub(c,b),n=cross(ab,ac),n2=dot(n,n);
   const sides=[dot(ab,ab),dot(ac,ac),dot(bc,bc)];crossSquares.push(n2);volume6+=dot(a,cross(b,c));
   const shape=exactTriangleShape(sides,n2);if(!shape.anglePass)angleFailures++;if(!shape.aspectPass)aspectFailures++;
   for(let k=0;k<3;k++){const x=t[k],y=t[(k+1)%3],d=sub(p[x],p[y]);lengths.set(Math.min(x,y)+':'+Math.max(x,y),dot(d,d));}
  }
  const sorted=[...lengths.values()].sort((a,b)=>a<b?-1:a>b?1:0),N=sorted.length;
  result.set(id,{vertices:vertices.size,faces:faces.length,edges:N,euler:vertices.size-N+faces.length,
   volume6,area:exactAreaEnclosure(crossSquares),angleFailures,aspectFailures,
   sortedEdges:sorted});
 }
 const ids=[...result.keys()].sort();
 if(JSON.stringify(ids)!==JSON.stringify(twoShells?['left','right']:['single']))return {error:'component count or matching mismatch'};
 return {result};
}
export function auditClosedExpansionMetrics(source,output,length,{twoShells=false}={}) {
 assert.equal(typeof twoShells,'boolean');
 assert.ok(Number.isFinite(length)&&Math.fround(length)===length&&length>0);
 const sourceHash=orderedF32GeometryHash(source),outputHash=orderedF32GeometryHash(output);
 const sourceTopology=auditRemeshStructure(source),outputTopology=auditRemeshStructure(output);
 const base={schema:'exact-closed-expansion-metrics-1',source_geometry_sha256:sourceHash,output_geometry_sha256:outputHash,
  target_length_bits:(()=>{const b=Buffer.alloc(4);b.writeFloatLE(length);return b.readUInt32LE();})(),two_shells:twoShells,
  area_fractional_bits:64,completed:true,metrics_pass:false,full_quality_admitted:false,timing_permitted:false};
 assert.ok(sourceTopology.closedOriented&&sourceTopology.unreferenced===0,'source must be a closed indexed manifold without orphan vertices');
 if(!outputTopology.closedOriented||outputTopology.unreferenced!==0)return {...base,reason:'output topology invalid',components:[]};
 const a=components(source,twoShells),b=components(output,twoShells);assert.ok(!a.error,a.error);
 if(b.error)return {...base,reason:b.error,components:[]};
 const L=units(length),L2=L*L,rows=[];
 for(const [id,s]of a.result){const o=b.result.get(id);
  assert.ok(s.euler===2&&s.volume6>0n,'source components must be genus-zero and outward');
  const volumePass=exactVolumeWithinOnePercent(s.volume6,o.volume6);
  const areaStatus=compareAreaEnclosures(s.area,o.area),delivery=exactEdgeDelivery(o.sortedEdges,L2),e=delivery.edgeSquared;
  const deliveryPass=delivery.pass;
  const shapePass=o.angleFailures===0&&o.aspectFailures===0;
  rows.push({id,vertices:o.vertices,faces:o.faces,edges:o.edges,euler:o.euler,volume_pass:volumePass,area_status:areaStatus,
   delivery_pass:deliveryPass,shape_pass:shapePass,angle_failures:o.angleFailures,aspect_failures:o.aspectFailures,
   source_volume6_units:s.volume6.toString(),output_volume6_units:o.volume6.toString(),
   source_area_bounds:{lower:s.area.lower.toString(),upper:s.area.upper.toString()},
   output_area_bounds:{lower:o.area.lower.toString(),upper:o.area.upper.toString()},
   edge_squared_units:Object.fromEntries(Object.entries(e).map(([k,v])=>[k,v.toString()])),
   component_pass:o.euler===2&&volumePass&&areaStatus==='pass'&&deliveryPass&&shapePass});
 }
 return {...base,reason:rows.every(r=>r.component_pass)?null:'one or more exact metric gates failed or are inconclusive',
  metrics_pass:rows.every(r=>r.component_pass),components:rows};
}
