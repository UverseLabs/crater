import assert from 'node:assert/strict';
import { exactIndexedPairUnexpected } from './remesh-exact-triangle-contacts.mjs';
import { auditLevelSetIndexedTopology } from './level-set-indexed-topology.mjs';

const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function units(value) {
  const bytes=Buffer.alloc(4);bytes.writeFloatLE(value);const bits=bytes.readUInt32LE();
  const exponent=(bits>>>23)&255, fraction=BigInt(bits&0x7fffff);
  const magnitude=exponent===0?fraction:(fraction+0x800000n)<<BigInt(exponent-1);
  return bits>>>31?-magnitude:magnitude;
}
const overlap=(a,b)=>a.every((axis,k)=>axis.min<=b[k].max && b[k].min<=axis.max);
const merge=(a,b)=>a.map((axis,k)=>({min:axis.min<b[k].min?axis.min:b[k].min,max:axis.max>b[k].max?axis.max:b[k].max}));

export function auditLevelSetExactContacts(mesh,{maxNodePairs=8000000,maxLeafPairs=8000000,maxExactPairs=2000000,maxBuildComparisons=16000000,tracePairs=null}={}) {
  for (const budget of [maxNodePairs,maxLeafPairs,maxExactPairs]) assert.ok(Number.isSafeInteger(budget)&&budget>0&&budget<=8000000);
  assert.ok(Number.isSafeInteger(maxBuildComparisons)&&maxBuildComparisons>0&&maxBuildComparisons<=16000000);
  assert.ok(tracePairs===null || typeof tracePairs==='function');
  // Separate explicitly bounded large-mesh validation/hash path. The existing
  // remeshing audit's 8192-face admission limit is intentionally unchanged.
  const geometryHash=auditLevelSetIndexedTopology(mesh).geometry_sha256;
  let positions=mesh.positions.map(p=>p.map(units));
  let shift=277;
  for (const p of positions) for (const value of p) if (value!==0n) {
    const bits=(value<0n?-value:value).toString(2);
    shift=Math.min(shift,bits.length-1-bits.lastIndexOf('1'));
  }
  const divisor=1n<<BigInt(shift); positions=positions.map(p=>p.map(value=>value/divisor));
  const faces=mesh.triangles.map((indices,id)=>{
    const p=indices.map(i=>positions[i]), normal=cross(sub(p[1],p[0]),sub(p[2],p[0]));
    assert.ok(normal.some(value=>value!==0n),'nondegenerate triangles required');
    const box=[0,1,2].map(k=>({min:p.reduce((v,q)=>q[k]<v?q[k]:v,p[0][k]),max:p.reduce((v,q)=>q[k]>v?q[k]:v,p[0][k])}));
    return {id,indices,p,normal,box};
  });
  let buildComparisons=0,treeNodes=0;
  const buildExhausted=Symbol('build-comparison-budget');
  const budgets={maxNodePairs,maxLeafPairs,maxExactPairs,maxBuildComparisons};
  function build(items) {
    treeNodes++;
    const box=items.reduce((box,face)=>merge(box,face.box),items[0].box);
    if (items.length<=8) return {box,count:items.length,items};
    let axis=0;
    for (let k=1;k<3;k++) if (box[k].max-box[k].min>box[axis].max-box[axis].min) axis=k;
    items.sort((a,b)=>{
      if (++buildComparisons>maxBuildComparisons) throw buildExhausted;
      const x=a.box[axis].min+a.box[axis].max,y=b.box[axis].min+b.box[axis].max;
      return x<y?-1:x>y?1:a.id-b.id;
    });
    const middle=Math.floor(items.length/2);
    return {box,count:items.length,left:build(items.slice(0,middle)),right:build(items.slice(middle))};
  }
  let tree;
  try {tree=build([...faces]);} catch(error) {
    if (error!==buildExhausted) throw error;
    return {schema:'photonmesh-level-set-exact-contacts-1',geometry_sha256:geometryHash,
      completed:false,intersection_free:null,reason:'build-comparison-budget',budgets,
      tree_nodes:treeNodes,build_comparisons:buildComparisons,node_pairs:0,leaf_pairs:0,exact_pairs:0,
      unexpected_pair_count:0,examples:[],full_quality_admitted:false,timing_permitted:false};
  }
  const pending=[[tree,tree]], examples=[];
  let nodePairs=0,leafPairs=0,exactPairs=0,unexpectedPairs=0,reason=null;
  while (pending.length && reason===null) {
    const [a,b]=pending.pop();
    if (++nodePairs>maxNodePairs) {reason='node-pair-budget';break;}
    if (!overlap(a.box,b.box)) continue;
    if (a.items && b.items) {
      for (let i=0;i<a.items.length && reason===null;i++) for (let j=a===b?i+1:0;j<b.items.length;j++) {
        if (++leafPairs>maxLeafPairs) {reason='leaf-pair-budget';break;}
        const x=a.items[i],y=b.items[j];
        if (!overlap(x.box,y.box)) continue;
        if (++exactPairs>maxExactPairs) {reason='exact-pair-budget';break;}
        const bad=exactIndexedPairUnexpected(x,y,positions);
        if (tracePairs) tracePairs(Math.min(x.id,y.id),Math.max(x.id,y.id),bad);
        if (bad) {
          unexpectedPairs++; if (examples.length<32) examples.push([x.id,y.id]);
        }
      }
    } else if (a===b) {
      // Disjoint pair partition: LL, LR, RR. LR is never also visited as RL.
      pending.push([a.left,a.left],[a.left,a.right],[a.right,a.right]);
    } else if (!a.items && (b.items || a.count>=b.count)) {
      pending.push([a.left,b],[a.right,b]);
    } else {
      pending.push([a,b.left],[a,b.right]);
    }
  }
  return {schema:'photonmesh-level-set-exact-contacts-1',geometry_sha256:geometryHash,
    completed:reason===null,intersection_free:reason===null?unexpectedPairs===0:null,reason,
    budgets,tree_nodes:treeNodes,build_comparisons:buildComparisons,
    node_pairs:nodePairs,leaf_pairs:leafPairs,exact_pairs:exactPairs,
    unexpected_pair_count:unexpectedPairs,examples,full_quality_admitted:false,timing_permitted:false};
}
