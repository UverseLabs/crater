import assert from 'node:assert/strict';
import {test} from 'node:test';
import {remeshCapabilityFixtures,encodeRemeshFixture,decodeRemeshFixture,auditRemeshStructure,assertRetainedOrientedSource,normalizeRemeshGeometry} from './remesh-capability-core.mjs';
test('all frozen inputs are exactly framed closed oriented surfaces',()=>{
 for(const f of remeshCapabilityFixtures()){assert.deepEqual(decodeRemeshFixture(encodeRemeshFixture(f.mesh,f.length)),{mesh:f.mesh,length:f.length});
 const a=auditRemeshStructure(f.mesh);assert.equal(a.closedOriented,true);assert.equal(a.unreferenced,0);assert.ok(a.volume>0);
 assert.equal(a.components,f.id.includes('two-shells')?2:1);assert.equal(a.euler,2*a.components);}
});
test('source retention accepts only directed cyclic/reindex equivalents',()=>{
 const m=remeshCapabilityFixtures()[0].mesh,actual={positions:[...m.positions].reverse(),triangles:m.triangles.map(t=>[t[1],t[2],t[0]].map(v=>m.positions.length-1-v))};
 assertRetainedOrientedSource(m,actual);
 const bad=structuredClone(actual);bad.triangles[0].reverse();assert.throws(()=>assertRetainedOrientedSource(m,bad));
 bad.triangles.pop();assert.throws(()=>assertRetainedOrientedSource(m,bad));
});
test('independent structure catches open/conflicted/duplicate/invalid/degenerate outputs',()=>{
 const m=remeshCapabilityFixtures()[0].mesh;
 const open=structuredClone(m);open.triangles.pop();assert.equal(auditRemeshStructure(open).closedOriented,false);
 const conflict=structuredClone(m);conflict.triangles[0].reverse();assert.ok(auditRemeshStructure(conflict).orientation>0);
 const duplicate=structuredClone(m);duplicate.triangles.push(duplicate.triangles[0]);assert.throws(()=>auditRemeshStructure(duplicate));
 const invalid=structuredClone(m);invalid.triangles[0][0]=-1;assert.throws(()=>auditRemeshStructure(invalid));
 const flat=structuredClone(m);flat.positions=flat.positions.map(p=>[p[0],0,0]);assert.ok(auditRemeshStructure(flat).degenerate>0);
});
test('decoder refuses nonfinite/trailing/version/count/index mutations',()=>{
 const f=remeshCapabilityFixtures()[0],b=encodeRemeshFixture(f.mesh,f.length);
 for(const [offset,value]of [[4,2],[8,0],[12,32769],[16,0],[20,0x7f800000],[20+12*f.mesh.positions.length,0xffffffff]]){
 const bad=Buffer.from(b);bad.writeUInt32LE(value,offset);assert.throws(()=>decodeRemeshFixture(bad));}
 assert.throws(()=>decodeRemeshFixture(Buffer.concat([b,Buffer.alloc(4)])));assert.throws(()=>decodeRemeshFixture(b.subarray(0,b.length-1)));
});
test('decimal f32 capture normalization and outward shell checks are explicit',()=>{
 const f=remeshCapabilityFixtures()[0],serialized=JSON.parse(JSON.stringify(f.mesh));
 assertRetainedOrientedSource(f.mesh,normalizeRemeshGeometry(serialized));
 const inward=structuredClone(f.mesh);inward.triangles=inward.triangles.map(t=>[t[0],t[2],t[1]]);
 const a=auditRemeshStructure(inward);assert.equal(a.closedOriented,true);assert.ok(a.componentVolumes.every(v=>v<0));
 assert.throws(()=>normalizeRemeshGeometry({positions:[[NaN,0,0]],triangles:[]}));
});
