struct Run { vertices:u32, edges:u32, faces:u32, count:u32 }
struct Record { cost:vec2<u32>, length:vec2<u32>, placed:vec4<u32>, parameter:vec2<u32> }
@group(0) @binding(0) var<uniform> cfg:Run;
@group(0) @binding(1) var<storage, read_write> pos:array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> faces:array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> edges:array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> rec:array<Record>;
@group(0) @binding(5) var<storage, read_write> q:array<u32>;
@group(0) @binding(6) var<storage, read_write> state:array<u32>;
@group(0) @binding(7) var<storage, read_write> marks:array<u32>;
const NIL:u32=0xffffffffu;
fn less64(a:vec2<u32>,b:vec2<u32>)->bool {return a.x<b.x || (a.x==b.x && a.y<b.y);}
fn precedes(i:u32,j:u32)->bool {
 let a=rec[i];let b=rec[j];if(any(a.cost!=b.cost)){return less64(a.cost,b.cost);}
 if(any(a.length!=b.length)){return less64(a.length,b.length);}
 let x=edges[i];let y=edges[j];return x.x<y.x || (x.x==y.x && x.y<y.y);
}
// Invalidated heap entries still affect the public stale-pop counter. A record
// contains the original sort key, including both endpoint versions.
fn key_word(edge:u32,k:u32)->u32 {
 let e=edges[edge];let r=rec[edge];
 switch k {case 0u:{return r.cost.x;}case 1u:{return r.cost.y;}
 case 2u:{return r.length.x;}case 3u:{return r.length.y;}
 case 4u:{return e.x;}case 5u:{return e.y;}case 6u:{return pos[e.x].w;}
 default:{return pos[e.y].w;}}
}

// A retired key counts if a later pop at a greater key would have removed it.
// Keys are stored exactly as in the original heap. Endpoint versions and
// collapse ordinals are bounded by half the 32,768 source-face limit.
fn threshold_key(rank:u32)->u32{return affected_base()+cfg.faces+8u*rank;}
fn note_current(best:u32){
 let rank=state[1];let base=threshold_key(rank);
 var replace=state[13]<=rank;
 if !replace{
   for(var k=0u;k<8u;k++){let value=key_word(best,k);let current=marks[base+k];
     if value!=current{replace=value>current;break;}}
 }
 if replace{for(var k=0u;k<8u;k++){marks[base+k]=key_word(best,k);}}
 state[13]=rank+1u;
}
fn count_retired(){
 let entries=state[10];let n=state[13];
 for(var j=n;j>1u;j--){
   let dst=threshold_key(j-2u);let src=dst+8u;var replace=false;
   for(var k=0u;k<8u;k++){let a=marks[dst+k];let b=marks[src+k];if a!=b{replace=a<b;break;}}
   if replace{for(var k=0u;k<8u;k++){marks[dst+k]=marks[src+k];}}
 }
 let head=16u+8u*cfg.count;var write=0u;
 for(var i=0u;i<entries;i++){
   let base=head+8u*i;let first=state[base+7u]>>16u;var popped=false;
   if first<n{
    let reference=threshold_key(first);
    for(var k=0u;k<8u;k++){var old=state[base+k];if k==7u{old&=65535u;}
     let boundary=marks[reference+k];if old!=boundary{popped=old<boundary;break;}}
   }
   if popped{state[11]++;}
   else{
    if write!=i{for(var k=0u;k<8u;k++){state[head+8u*write+k]=state[base+k];}}
    write++;
   }
 }
 state[10]=write;
}
fn save_stale(edge:u32){
 let start=16u+8u*cfg.count;
 if start+8u*(1u+state[10])>arrayLength(&state){
  count_retired();if start+8u*(1u+state[10])>arrayLength(&state){state[0]=5u;return;}
 }
 let off=start+8u*state[10];for(var k=0u;k<8u;k++){state[off+k]=key_word(edge,k);}
 state[off+7u]|=(state[1]+1u)<<16u;state[10]++;
}
// Scale each face independently. Only well-separated decisions pass this
// filter. 2e-5 bounds component error for angles built from normalized
// f32 edges (32 binary32 roundoffs suffice when edge magnitudes are normal).
fn direction(a:vec3<f32>,b:vec3<f32>,c:vec3<f32>)->vec4<f32>{
 let e=b-a;let f=c-a;let g=c-b;let v=max(max(abs(e),abs(f)),abs(g));
 let m=max(v.x,max(v.y,v.z));if(!(m>1e-9 && m<1e9)){return vec4<f32>(0.);}
 let n=cross(e/m,f/m);return vec4<f32>(n,1.);
}
fn geom(src:vec3<u32>,low:u32,high:u32,p:vec3<f32>)->u32{
 var old:array<vec3<f32>,3>;var dst:array<vec3<f32>,3>;
 for(var j=0u;j<3u;j++){let id=src[j];old[j]=bitcast<vec3<f32>>(pos[id].xyz);dst[j]=select(old[j],p,id==low||id==high);}
 let a=direction(old[0],old[1],old[2]);let b=direction(dst[0],dst[1],dst[2]);
 if(a.w==0.||b.w==0.||max(abs(b.x),max(abs(b.y),abs(b.z)))<1e-4){return 3u;}
 let d=dot(a.xyz,b.xyz);let eps=vec3<f32>(0.00002);
 let err=dot(eps,abs(a.xyz)+abs(b.xyz)+eps)+1e-6*dot(abs(a.xyz),abs(b.xyz))+1e-14;
 if(d>err){return 0u;} if(d < -err){return 1u;}return 3u;
}
fn has(f:vec3<u32>,v:u32)->bool{return any(f==vec3<u32>(v));}

// Immutable incidence rows use original source IDs. A representative's circular
// member list covers every source vertex that has collapsed into it.
fn row_offset_base()->u32{return cfg.vertices+(cfg.edges+63u)/64u;}
fn entries_base()->u32{return row_offset_base()+cfg.vertices+1u;}
fn next_base()->u32{return entries_base()+3u*cfg.faces;}
fn seen_base()->u32{return next_base()+cfg.vertices;}
fn affected_base()->u32{return seen_base()+cfg.faces;}
fn collect_faces(rep:u32,epoch:u32,first:u32)->u32{
 var n=first;var v=rep;
 loop{
  let end=marks[row_offset_base()+v+1u];
  for(var k=marks[row_offset_base()+v];k<end;k++){
   let face=marks[entries_base()+k];if marks[seen_base()+face]==epoch{continue;}
   let current=faces[face].xyz;
   if current.x==NIL||!has(current,rep){continue;}
   marks[seen_base()+face]=epoch;
   // Increasing source order retains the original priority among distinct
   // face violations and among the two removed triangles of a collapse.
   var j=n;let base=affected_base();
   loop{if j==0u||marks[base+j-1u]<=face{break;}marks[base+j]=marks[base+j-1u];j--;}
   marks[base+j]=face;n++;
  }
  v=marks[next_base()+v];if v==rep{break;}
 }
 return n;
}
fn touched_base()->u32{return affected_base()+cfg.faces+8u*(cfg.count+1u);}
fn edge_rows_base()->u32{return touched_base()+cfg.vertices;}
fn incident_edges()->u32{return edge_rows_base()+cfg.vertices+1u;}
fn edge_seen()->u32{return incident_edges()+2u*cfg.edges;}
fn edge_list()->u32{return edge_seen()+cfg.edges;}
// Every surviving edge ID remains incident to the current representative of
// each original endpoint. Its original endpoint rows therefore provide a
// superset of the current incident edges of a representative's source cluster.
fn collect_edges(lo:u32,hi:u32,epoch:u32)->u32{
 var n=0u;
 for(var j=0u;j<state[14];j++){
  let root=marks[touched_base()+j];var member=root;
  loop{
   let end=marks[edge_rows_base()+member+1u];
   for(var i=marks[edge_rows_base()+member];i<end;i++){
    let id=marks[incident_edges()+i];if marks[edge_seen()+id]==epoch{continue;}
    let e=edges[id];if e.z==0u||(e.x!=root&&e.y!=root){continue;}
    // Neighbor-only edges can change only when a past rejection becomes eligible again.
    if root!=lo&&root!=hi&&e.z!=3u{continue;}
    marks[edge_seen()+id]=epoch;marks[edge_list()+n]=id;n++;
   }
   member=marks[next_base()+member];if member==root{break;}
  }
 }
 return n;
}
fn tag_vertex(v:u32,flags:u32,epoch:u32)->bool{
 let prior=marks[v];if (prior>>2u)!=epoch{marks[touched_base()+state[14]]=v;state[14]++;}let bits=select(0u,prior&3u,(prior>>2u)==epoch);
 let combined=bits|flags;marks[v]=(epoch<<2u)|combined;
 return bits!=3u&&combined==3u;
}
@compute @workgroup_size(1)
fn advance() {
 if(state[0]!=0u || state[1]>=cfg.count){return;}
 var best=NIL;
 for(var j=0u;j<(cfg.edges+63u)/64u;j++){
    let candidate=marks[cfg.vertices+j];if candidate==NIL{continue;}
    if best==NIL||precedes(candidate,best){best=candidate;}
 }
 if(best==NIL){state[11]+=state[10];state[10]=0u;state[0]=1u;return;}
 note_current(best);
 let low=edges[best].x;let high=edges[best].y;let placed=rec[best].placed;
 let epoch=state[12]+1u;state[12]=epoch;state[14]=0u;
 let left=collect_faces(low,epoch,0u);let affected=collect_faces(high,epoch,left);
 var sharedNeighbors=0u;
 var opp=vec2<u32>(NIL);var cf=0u;
 for(var j=0u;j<affected;j++){let i=marks[affected_base()+j];
  let f=faces[i].xyz;if(f.x==NIL){continue;}
  let a=has(f,low);let b=has(f,high);if(!a && !b){continue;}
  let flag=select(0u,1u,a)|select(0u,2u,b);
  for(var h=0u;h<3u;h++){let v=f[h];let acquired_both=tag_vertex(v,flag,epoch);if acquired_both&&v!=low&&v!=high{sharedNeighbors++;}}
  if(a && b){if(cf<2u){for(var h=0u;h<3u;h++){if(f[h]!=low && f[h]!=high){opp=select(opp,vec2<u32>(f[h]),vec2<u32>(0u,1u)==vec2<u32>(cf));}}} cf++;}
 }
 if(cf!=2u || opp.x==opp.y){state[0]=2u;return;}

 if(sharedNeighbors!=2u){edges[best].z=3u;state[3]++;return;}
 var duplicate=0u;
 for(var j=0u;j<affected;j++){let i=marks[affected_base()+j];
  let f=faces[i].xyz;if(f.x==NIL){continue;}
  let a=has(f,low);let b=has(f,high);if(a==b){continue;}
  let d=geom(f,low,high,bitcast<vec3<f32>>(placed.xyz));
  if(d==3u){state[0]=3u;state[6]=i;state[7]=best;return;}
  if(d==1u){edges[best].z=3u;state[2]++;return;}
  if(has(f,opp.x)&&has(f,opp.y)){duplicate++;}
 }
 if(duplicate>1u){edges[best].z=3u;state[4]++;return;}
 let dirty_count=collect_edges(low,high,epoch);
 // Each accepted edge of a closed manifold removes two source faces. Keep
 // their original order and never reorder surviving triangles.
 let rank=state[1];let trace=16u+8u*rank;state[trace+4u]=rec[best].parameter.x;state[trace+5u]=rec[best].parameter.y;state[trace+6u]=rec[best].cost.x;state[trace+7u]=rec[best].cost.y;state[trace]=low;state[trace+1u]=high;var killed=0u;
 for(var j=0u;j<affected;j++){let i=marks[affected_base()+j];
   var f=faces[i].xyz;if(f.x==NIL){continue;}
   if(has(f,high)){
    if(has(f,low)){state[trace+2u+killed]=i;killed++;faces[i].x=NIL;}
    else{faces[i]=vec4<u32>(select(f,vec3<u32>(low),f==vec3<u32>(high)),0);}
   }
 }
 for(var j=0u;j<dirty_count;j++){let i=marks[edge_list()+j];
  let e=edges[i];if(i!=best && (e.z==1u||e.z==2u) && (e.x==low||e.y==low||e.x==high||e.y==high)){save_stale(i);}
 }
 if(state[0]!=0u){return;}
 pos[low]=vec4<u32>(placed.xyz,pos[low].w+1u);pos[high].w=NIL;
 for(var j=0u;j<10u;j++){
  let l=20u*low+2u*j;let h=20u*high+2u*j;let t=f64_add(vec2<u32>(q[l],q[l+1u]),vec2<u32>(q[h],q[h+1u]));
  q[l]=t.x;q[l+1u]=t.y;
 }
 for(var j=0u;j<dirty_count;j++){let i=marks[edge_list()+j];
  var e=edges[i];if(e.z==0u){continue;}

  if(e.x==high||e.y==high){
   let other=select(e.x,e.y,e.x==high);
   if(other==low||other==opp.x||other==opp.y){e.z=0u;}
   else{e=vec4<u32>(min(other,low),max(other,low),1u,0u);}
  }else if(e.x==low||e.y==low||(e.z==3u&&((marks[e.x]>>2u)==epoch||(marks[e.y]>>2u)==epoch))){e.z=1u;}
  if e.z==1u{e.w=rank+1u;}edges[i]=e;
 }
 let a=marks[next_base()+low];marks[next_base()+low]=marks[next_base()+high];marks[next_base()+high]=a;
 marks[arrayLength(&marks)-1u]=rank+1u;state[1]=rank+1u;
}
@group(0) @binding(8) var<storage,read_write> packed:array<u32>;
@group(0) @binding(9) var<storage,read_write> indexed:array<u32>;
@compute @workgroup_size(1)
fn compact(){
 if(state[0]!=1u && (state[0]!=0u || state[1]!=cfg.count)){return;}
 if state[0]==0u{count_retired();}
 var n=0u; for(var j=0u;j<cfg.vertices;j++){let a=pos[j];if(a.w==NIL){continue;}
  marks[j]=n;for(var k=0u;k<3u;k++){packed[3u*n+k]=a[k];}n++;
 }
 var t=0u;for(var j=0u;j<cfg.faces;j++){let a=faces[j].xyz;if(a.x==NIL){continue;}
  for(var k=0u;k<3u;k++){indexed[3u*t+k]=marks[a[k]];}t++;
 }
 state[8]=n;state[9]=t;
}

