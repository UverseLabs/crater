import assert from 'node:assert/strict';

export function encodeRemeshFixture(mesh, length) {
  const {positions,triangles}=mesh;
  assert.ok(positions.length>=3&&positions.length<=16384&&triangles.length>=1&&triangles.length<=32768);
  assert.ok(Number.isFinite(length)&&Math.fround(length)>=1/1024&&Math.fround(length)<=1024);
  const bytes=Buffer.alloc(20+12*(positions.length+triangles.length));bytes.write('RMP1');
  bytes.writeUInt32LE(1,4);bytes.writeUInt32LE(positions.length,8);bytes.writeUInt32LE(triangles.length,12);bytes.writeFloatLE(length,16);
  let offset=20;
  for(const p of positions){assert.equal(p.length,3);for(const x of p){assert.ok(Number.isFinite(x)&&Math.fround(x)===x);bytes.writeFloatLE(x,offset);offset+=4;}}
  for(const t of triangles){assert.equal(t.length,3);for(const x of t){assert.ok(Number.isInteger(x)&&x>=0&&x<positions.length);bytes.writeUInt32LE(x,offset);offset+=4;}}
  return bytes;
}
export function decodeRemeshFixture(bytes) {
  assert.ok(bytes.length>=20&&bytes.toString('ascii',0,4)==='RMP1');assert.equal(bytes.readUInt32LE(4),1);
  const nv=bytes.readUInt32LE(8),nf=bytes.readUInt32LE(12),length=bytes.readFloatLE(16);
  assert.ok(nv>=3&&nv<=16384&&nf>=1&&nf<=32768);assert.equal(bytes.length,20+12*(nv+nf));
  assert.ok(Number.isFinite(length)&&length>=1/1024&&length<=1024);
  let offset=20;const positions=[],triangles=[];
  for(let i=0;i<nv;i++)positions.push(Array.from({length:3},()=>{const x=bytes.readFloatLE(offset);offset+=4;assert.ok(Number.isFinite(x));return x;}));
  for(let i=0;i<nf;i++)triangles.push(Array.from({length:3},()=>{const x=bytes.readUInt32LE(offset);offset+=4;assert.ok(x<nv);return x;}));
  return {mesh:{positions,triangles},length};
}
const bits=x=>{const b=Buffer.alloc(4);b.writeFloatLE(x);return b.readUInt32LE();};
function units(x){const b=bits(x),e=(b>>>23)&255,m=BigInt(b&0x7fffff);const n=e===0?m:(m+0x800000n)<<BigInt(e-1);return b>>>31?-n:n;}
function canonicalFace(t,positions){const k=t.map(i=>positions[i].map(bits).join(':'));return [k,k.slice(1).concat(k[0]),k.slice(2).concat(k.slice(0,2))].map(x=>x.join('/')).sort()[0];}
export function assertRetainedOrientedSource(expected,actual){
  const vertices=m=>m.positions.map(p=>p.map(bits).join(':')).sort();
  assert.deepEqual(vertices(actual),vertices(expected),'all source position bits must be retained');
  assert.deepEqual(actual.triangles.map(t=>canonicalFace(t,actual.positions)).sort(),expected.triangles.map(t=>canonicalFace(t,expected.positions)).sort(),
    'source oriented face multiset changed');
}
export function auditRemeshStructure(mesh) {
  const {positions,triangles}=mesh;assert.ok(positions.length>=3&&positions.length<=65536&&triangles.length>=1&&triangles.length<=65536);
  for(const p of positions)assert.ok(p.length===3&&p.every(x=>Number.isFinite(x)&&Math.fround(x)===x),'finite f32 triples required');
  const exact=positions.map(p=>p.map(units)),edges=new Map(),incident=positions.map(()=>[]),faceKeys=new Set();
  let area=0,volume=0,degenerate=0;const faceVolumes=[];
  for(const [i,t]of triangles.entries()){
    assert.ok(t.length===3&&t.every(x=>Number.isInteger(x)&&x>=0&&x<positions.length)&&new Set(t).size===3,'distinct in-range indices required');
    const key=[...t].sort((a,b)=>a-b).join(':');assert.ok(!faceKeys.has(key),'indexed duplicate facet');faceKeys.add(key);
    const [a,b,c]=t.map(v=>exact[v]),u=b.map((x,k)=>x-a[k]),v=c.map((x,k)=>x-a[k]);
    if(u[1]*v[2]-u[2]*v[1]===0n&&u[2]*v[0]-u[0]*v[2]===0n&&u[0]*v[1]-u[1]*v[0]===0n)degenerate++;
    const [p,q,r]=t.map(v=>positions[v]),d=q.map((x,k)=>x-p[k]),f=r.map((x,k)=>x-p[k]);
    const cross=[d[1]*f[2]-d[2]*f[1],d[2]*f[0]-d[0]*f[2],d[0]*f[1]-d[1]*f[0]];
    area+=Math.hypot(...cross)/2;const term=(p[0]*(q[1]*r[2]-q[2]*r[1])+p[1]*(q[2]*r[0]-q[0]*r[2])+p[2]*(q[0]*r[1]-q[1]*r[0]))/6;
    volume+=term;faceVolumes.push(term);
    for(const x of t)incident[x].push(i);
    for(let k=0;k<3;k++){const x=t[k],y=t[(k+1)%3],key=`${Math.min(x,y)}:${Math.max(x,y)}`,edge=edges.get(key)??{uses:[],direction:0};edge.uses.push(i);edge.direction+=x<y?1:-1;edges.set(key,edge);}
  }
  let boundary=0,nonmanifold=0,orientation=0;const adjacency=triangles.map(()=>[]);
  for(const edge of edges.values()){
    boundary+=Number(edge.uses.length===1);nonmanifold+=Number(edge.uses.length>2);orientation+=Number(edge.uses.length===2&&edge.direction!==0);
    if(edge.uses.length===2){const [a,b]=edge.uses;adjacency[a].push(b);adjacency[b].push(a);}
  }
  function reached(start,allowed){const seen=new Set([start]),queue=[start];for(let i=0;i<queue.length;i++)for(const v of adjacency[queue[i]])if((!allowed||allowed.has(v))&&!seen.has(v)){seen.add(v);queue.push(v);}return seen;}
  const unseen=new Set(triangles.map((_,i)=>i));let components=0;const componentVolumes=[];
  while(unseen.size){const start=unseen.values().next().value,faces=reached(start);let componentVolume=0;
    for(const v of faces){unseen.delete(v);componentVolume+=faceVolumes[v];}componentVolumes.push(componentVolume);components++;}
  let disconnectedFans=0,unreferenced=0;
  for(const faces of incident){if(!faces.length){unreferenced++;continue;}if(reached(faces[0],new Set(faces)).size!==faces.length)disconnectedFans++;}
  return {vertices:positions.length,faces:triangles.length,edges:edges.size,degenerate,boundary,nonmanifold,orientation,disconnectedFans,unreferenced,
    components,componentVolumes,euler:positions.length-unreferenced-edges.size+triangles.length,area,volume,
    closedOriented:degenerate===0&&boundary===0&&nonmanifold===0&&orientation===0&&disconnectedFans===0};
}
export function normalizeRemeshGeometry(mesh){
  assert.ok(mesh&&Array.isArray(mesh.positions)&&Array.isArray(mesh.triangles));
  const positions=mesh.positions.map(p=>{assert.ok(Array.isArray(p)&&p.length===3&&p.every(Number.isFinite));return p.map(Math.fround);});
  return {positions,triangles:mesh.triangles};
}
export function remeshCapabilityFixtures(){
  let positions=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],triangles=[[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]];
  for(let level=0;level<2;level++){
    const mid=new Map(),next=[];function midpoint(a,b){const key=`${Math.min(a,b)}:${Math.max(a,b)}`;if(mid.has(key))return mid.get(key);
      const p=positions[a].map((x,k)=>(x+positions[b][k])/2),n=Math.hypot(...p),id=positions.length;positions.push(p.map(x=>Math.fround(x/n)));mid.set(key,id);return id;}
    for(const [a,b,c]of triangles){const ab=midpoint(a,b),bc=midpoint(b,c),ca=midpoint(c,a);next.push([a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]);}triangles=next;
  }
  const deform=positions.map(p=>p.map((x,k)=>Math.fround(x*[1,1.25,.75][k])));
  const joined={positions:deform.concat(deform.map(p=>[Math.fround(p[0]+4),p[1],p[2]])),triangles:triangles.concat(triangles.map(t=>t.map(v=>v+deform.length)))};
  return [{id:'octasphere-128',mesh:{positions,triangles},length:Math.fround(.35)},
    {id:'ellipsoid-128',mesh:{positions:deform,triangles},length:Math.fround(.35)},
    {id:'ellipsoid-two-shells-256',mesh:joined,length:Math.fround(.35)}];
}
