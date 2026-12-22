import assert from 'node:assert/strict';
import {test} from 'node:test';
import {integerSquareRoot,exactAreaEnclosure,compareAreaEnclosures,exactVolumeWithinOnePercent,
 exactTriangleShape,exactEdgeDelivery,auditClosedExpansionMetrics} from './remesh-closed-expansion-metrics.mjs';
import {closedExpansionHoldouts} from './remesh-closed-expansion-fixtures.mjs';

const tetra=()=>({positions:[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],triangles:[[0,1,2],[0,3,1],[0,2,3],[1,3,2]]});
function transform(mesh,scale=1,offset=[0,0,0]) {
 return {positions:mesh.positions.map(p=>p.map((x,k)=>Math.fround(x*scale+offset[k]))),triangles:mesh.triangles.map(t=>[...t])};
}
function join(a,b) {return {positions:a.positions.concat(b.positions),triangles:a.triangles.concat(b.triangles.map(t=>t.map(i=>i+a.positions.length)))};}

test('integer square roots and exact area intervals never round up lower bounds',()=>{
 for(const n of [0n,1n,2n,3n,4n,9n,10n,(1n<<900n)-1n,(1n<<900n)+1n]){
  const r=integerSquareRoot(n);assert.ok(r*r<=n&&(r+1n)*(r+1n)>n);
 }
 assert.deepEqual(exactAreaEnclosure([0n,4n,9n]),{lower:5n<<64n,upper:5n<<64n});
 const e=exactAreaEnclosure([2n,2n,2n]);assert.equal(e.upper-e.lower,3n);
 const scale=1n<<128n;assert.ok(e.lower*e.lower<=18n*scale&&e.upper*e.upper>=18n*scale);
 assert.throws(()=>integerSquareRoot(-1n));
});
test('one-percent exact boundaries pass; outside and straddling area enclosures do not',()=>{
 for(const value of [99n,100n,101n])assert.equal(compareAreaEnclosures({lower:100n,upper:100n},{lower:value,upper:value}),'pass');
 for(const value of [98n,102n])assert.equal(compareAreaEnclosures({lower:100n,upper:100n},{lower:value,upper:value}),'fail');
 assert.equal(compareAreaEnclosures({lower:100n,upper:100n},{lower:100n,upper:102n}),'inconclusive');
 assert.equal(compareAreaEnclosures({lower:100n,upper:101n},{lower:99n,upper:100n}),'inconclusive');
 for(const value of [99n,100n,101n])assert.equal(exactVolumeWithinOnePercent(100n,value),true);
 for(const value of [-100n,0n,98n,102n])assert.equal(exactVolumeWithinOnePercent(100n,value),false);
 assert.equal(exactVolumeWithinOnePercent(10000n,10101n),false);assert.equal(exactVolumeWithinOnePercent(10000n,9899n),false);
 // Equal/opposite shell damage preserves aggregate volume but must fail both.
 assert.equal(10200n+9800n,2n*10000n);
 assert.equal(exactVolumeWithinOnePercent(10000n,10200n),false);assert.equal(exactVolumeWithinOnePercent(10000n,9800n),false);
 assert.throws(()=>exactVolumeWithinOnePercent(0n,0n));
});
test('edge quantiles use lower nearest ranks and each threshold is exact',()=>{
 for(const [N,expected]of [[1,[1,1,1]],[20,[1,10,19]],[21,[2,11,20]]]){
  const d=exactEdgeDelivery(Array.from({length:N},(_,i)=>BigInt(i+1)),4n).edgeSquared;
  assert.deepEqual([d.p05,d.median,d.p95],expected.map(BigInt));
 }
 assert.equal(exactEdgeDelivery([25n,100n,225n],100n).pass,true);
 assert.equal(exactEdgeDelivery([24n,100n,225n],100n).pass,false);
 assert.equal(exactEdgeDelivery([25n,100n,226n],100n).pass,false);
 const edges=Array(100).fill(100n);edges[99]=400n;assert.equal(exactEdgeDelivery(edges,100n).pass,true);
 edges[99]=401n;assert.equal(exactEdgeDelivery(edges,100n).pass,false);
 assert.throws(()=>exactEdgeDelivery([2n,1n],1n));
});
test('shape predicates check all angles and exact aspect equality',()=>{
 assert.equal(exactTriangleShape([128n,128n,128n],128n).anglePass,true);
 assert.equal(exactTriangleShape([128n,128n,128n],127n).anglePass,false);
 assert.equal(exactTriangleShape([1n,1n,129n],1n).anglePass,false);
 assert.equal(exactTriangleShape([12n,12n,12n],1n).aspectPass,true);
 assert.equal(exactTriangleShape([12n,12n,13n],1n).aspectPass,false);
 assert.throws(()=>exactTriangleShape([1n,1n,1n],0n));
});
test('complete metrics accept unchanged quality only when edge delivery also passes',()=>{
 const mesh=tetra(),r=auditClosedExpansionMetrics(mesh,mesh,2);
 assert.equal(r.metrics_pass,true);assert.equal(r.components[0].euler,2);assert.equal(r.components[0].edges,6);
 assert.equal(r.components[0].source_volume6_units,r.components[0].output_volume6_units);
 assert.equal(r.full_quality_admitted,false);assert.equal(r.timing_permitted,false);
 for(const f of closedExpansionHoldouts()){
  const m=auditClosedExpansionMetrics(f.mesh,f.mesh,f.length,{twoShells:f.id.includes('two-shells')});
  assert.equal(m.metrics_pass,false);assert.ok(m.components.every(c=>c.volume_pass&&c.area_status==='pass'&&!c.delivery_pass));
 }
});
test('exact volume survives large translation and f32 subnormal scaling',()=>{
 for(const [scale,offset,L]of [[2**-147,[0,0,0],2**-146],[1,[2**20,-(2**20),2**20],2],[2**120,[0,0,0],2**121]]){
  const m=transform(tetra(),scale,offset),r=auditClosedExpansionMetrics(m,m,L);
  assert.equal(r.metrics_pass,true);assert.ok(BigInt(r.components[0].output_volume6_units)>0n);
 }
});
test('component matching rejects ambiguous sides and per-shell compensating damage',()=>{
 const a=transform(tetra(),.25,[-1,0,0]),b=transform(tetra(),.25,[4,0,0]),source=join(a,b);
 const clean=auditClosedExpansionMetrics(source,join(b,a),.5,{twoShells:true});assert.equal(clean.metrics_pass,true);
 assert.deepEqual(clean.components.map(c=>c.id),['left','right']);
 const damaged=join(transform(tetra(),.26,[-1,0,0]),transform(tetra(),.24,[4,0,0]));
 const r=auditClosedExpansionMetrics(source,damaged,.5,{twoShells:true});assert.equal(r.metrics_pass,false);assert.ok(r.components.every(c=>!c.volume_pass));
 for(const bad of [join(a,a),a,join(a,transform(tetra(),.25,[1.5,0,0])),join(a,transform(tetra(),.25,[1.25,0,0]))]){
  assert.equal(auditClosedExpansionMetrics(source,bad,.5,{twoShells:true}).metrics_pass,false);
 }
});
test('orientation, orphan vertices, open or malformed outputs cannot pass',()=>{
 const source=tetra(),reverse={...source,triangles:source.triangles.map(([a,b,c])=>[a,c,b])};
 assert.equal(auditClosedExpansionMetrics(source,reverse,2).metrics_pass,false);
 assert.equal(auditClosedExpansionMetrics(source,{...source,positions:source.positions.concat([[0,0,0]])},2).metrics_pass,false);
 assert.equal(auditClosedExpansionMetrics(source,{...source,triangles:source.triangles.slice(1)},2).metrics_pass,false);
 assert.throws(()=>auditClosedExpansionMetrics(source,{...source,positions:[[NaN,1,1],...source.positions.slice(1)]},2));
 assert.throws(()=>auditClosedExpansionMetrics(source,source,.1));
 assert.throws(()=>auditClosedExpansionMetrics(source,{...source,triangles:source.triangles.concat([source.triangles[0]])},2));
 assert.equal(auditClosedExpansionMetrics(source,{...source,positions:source.positions.map((p,i)=>i===1?source.positions[0]:p)},2).metrics_pass,false);
 assert.throws(()=>auditClosedExpansionMetrics(source,{...source,triangles:Array(8193).fill(source.triangles[0])},2));
});
