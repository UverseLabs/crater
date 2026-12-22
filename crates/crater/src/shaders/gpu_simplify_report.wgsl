// Variable-length public report stored in ordinary u32 words. Binary64 values
// are serialized with their high word first. Logical rows are always in source order.
struct ReportConfig { vertices:u32, edges:u32, faces:u32, collapses:u32 }
@group(0) @binding(0) var<uniform> cfg:ReportConfig;
@group(0) @binding(1) var<storage,read> source_xyz:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> source_tri:array<vec4<u32>>;
@group(0) @binding(3) var<storage,read> xyz:array<u32>;
@group(0) @binding(4) var<storage,read> triangles:array<u32>;
@group(0) @binding(5) var<storage,read> history:array<u32>;
@group(0) @binding(6) var<storage,read_write> report:array<u32>;
@group(0) @binding(7) var<storage,read_write> temp:array<u32>;

const EMPTY:u32=0xffffffffu;
const HEADER:u32=64u;
const ONE=vec2<u32>(0x3ff00000u,0u);
const ZERO=vec2<u32>(0u);
fn reps()->u32{return HEADER+cfg.vertices;}
fn members_offsets()->u32{return reps()+cfg.vertices;}
fn members()->u32{return members_offsets()+cfg.vertices+1u;}
fn contribution_offsets()->u32{return members()+cfg.vertices;}
fn contribution_words()->u32{return contribution_offsets()+cfg.vertices+1u;}
fn source_face_map()->u32{return contribution_words()+3u*cfg.vertices;}
fn face_sources()->u32{return source_face_map()+cfg.faces;}
fn removals()->u32{return face_sources()+cfg.faces;}
fn write_double(offset:u32,value:vec2<u32>){report[offset]=value.x;report[offset+1u]=value.y;}
fn scratch_double(offset:u32)->vec2<u32>{return vec2<u32>(temp[offset],temp[offset+1u]);}
fn set_scratch_double(offset:u32,value:vec2<u32>){temp[offset]=value.x;temp[offset+1u]=value.y;}
fn event_double(offset:u32)->vec2<u32>{return vec2<u32>(history[offset],history[offset+1u]);}

@compute @workgroup_size(1)
fn report_maps(){
 if history[9]==0u{return;}
 let v=cfg.vertices;let f=cfg.faces;let n=history[1];
 report[0]=0x31525343u;
 report[1]=v;report[2]=f;report[3]=history[8];report[4]=history[9];
 report[5]=f-2u*cfg.collapses;report[6]=history[0];report[7]=n+history[2]+history[3]+history[4];
 report[8]=n;report[18]=history[11];report[19]=history[3];report[20]=history[2];report[22]=history[4];
 // All other constraint, locus, topological defect and rejection counts are zero
 // on this certified closed manifold. The result buffer is cleared before use.
 let nodes=v;let children=nodes+v;let weights=children+2u*cfg.collapses;
 let cursor=weights+2u*(v+cfg.collapses);
 for(var i=0u;i<v;i++){temp[i]=i;temp[nodes+i]=i;}
 for(var k=0u;k<n;k++){
   let e=16u+8u*k;let low=history[e];let high=history[e+1u];
   temp[high]=low;temp[children+2u*k]=temp[nodes+low];temp[children+2u*k+1u]=temp[nodes+high];
   temp[nodes+low]=v+k;
   for(var j=0u;j<2u;j++){
     let face=history[e+2u+j];let at=removals()+4u*face;
     report[at]=face;report[at+1u]=k+1u;report[at+2u]=low;report[at+3u]=high;
   }
 }
 var number=0u;
 for(var i=0u;i<v;i++){
   let root=temp[temp[i]];temp[i]=root;
   if i==root{
     report[HEADER+i]=number;report[reps()+number]=i;
     set_scratch_double(weights+2u*temp[nodes+i],ONE);number++;
   }else{report[HEADER+i]=report[HEADER+root];}
   report[members_offsets()+1u+report[HEADER+i]]++;
 }
 // Newer nodes are always ancestors. Descending chronological order expands
 // each cluster root outwards and reproduces the CPU's multiplication order.
 for(var k=n;k>0u;k--){
   let i=k-1u;let blend=event_double(16u+8u*i+4u);let weight=scratch_double(weights+2u*(v+i));
   set_scratch_double(weights+2u*temp[children+2u*i],f64_mul(weight,f64_sub(ONE,blend)));
   set_scratch_double(weights+2u*temp[children+2u*i+1u],f64_mul(weight,blend));
 }
 for(var i=0u;i<v;i++){
   let wt=scratch_double(weights+2u*i);
   if !u64_is_zero(f64_magnitude(wt)){report[contribution_offsets()+1u+report[HEADER+i]]++;}
 }
 for(var i=0u;i<number;i++){
   let m=members_offsets()+i;let c=contribution_offsets()+i;
   temp[cursor+i]=report[m];temp[cursor+v+i]=report[c];
   report[m+1u]+=report[m];report[c+1u]+=report[c];
 }
 for(var i=0u;i<v;i++){
   let id=report[HEADER+i];let m=cursor+id;
   report[members()+temp[m]]=i;temp[m]++;
   let wt=scratch_double(weights+2u*i);
   if !u64_is_zero(f64_magnitude(wt)){
     let c=cursor+v+id;let off=contribution_words()+3u*temp[c];
     report[off]=i;write_double(off+1u,wt);temp[c]++;
   }
 }
 var kept=0u;var gone=0u;
 for(var i=0u;i<f;i++){
   let src=removals()+4u*i;
   if report[src+1u]!=0u{
     report[source_face_map()+i]=EMPTY;
     if gone!=i{for(var j=0u;j<4u;j++){report[removals()+4u*gone+j]=report[src+j];}}
     gone++;
   }else{report[source_face_map()+i]=kept;report[face_sources()+kept]=i;kept++;}
 }
 for(var i=gone;i<f;i++){for(var j=0u;j<4u;j++){report[removals()+4u*i+j]=0u;}}
}

struct TermProgram {
    instructions:u32, area:u32, volume:u32, rotated_volume:u32,
    ops:array<vec4<u32>,64>,
}
@group(0) @binding(8) var<uniform> program:TermProgram;
fn position_bits(index:u32,output:bool)->vec3<u32>{
 if output {let j=3u*index;return vec3<u32>(xyz[j],xyz[j+1u],xyz[j+2u]);}
 return source_xyz[index].xyz;
}
fn triangle_ids(face:u32,output:bool)->vec3<u32>{
 if output {let j=3u*face;return vec3<u32>(triangles[j],triangles[j+1u],triangles[j+2u]);}
 return source_tri[face].xyz;
}
fn arithmetic(op:u32,a:vec2<u32>,b:vec2<u32>)->vec2<u32>{
 switch op {case 0u:{return f64_add(a,b);}case 1u:{return f64_sub(a,b);}
 case 2u:{return f64_mul(a,b);}case 3u:{return f64_div(a,b);}default:{return f64_sqrt(a);}}
}
fn terms(face:u32,out_mesh:bool,off:u32){
 let ids=triangle_ids(face,out_mesh);
 var regs:array<vec2<u32>,128>;
 var first=0u;if ids.y<ids.x && ids.y<=ids.z{first=1u;}else if ids.z<ids.x && ids.z<ids.y{first=2u;}
 for(var corner=0u;corner<3u;corner++){
   let p=position_bits(ids[corner],out_mesh);
   for(var j=0u;j<3u;j++){let val=f64_from_f32_bits(p[j]);regs[3u*corner+j]=val;regs[9u+3u*((corner+3u-first)%3u)+j]=val;}
 }
 regs[18]=vec2<u32>(0x3fe00000u,0u);regs[19]=vec2<u32>(0x40180000u,0u);
 for(var pc=0u;pc<program.instructions;pc++){
   let instruction=program.ops[pc/4u][pc%4u];
   regs[(instruction>>8u)&255u]=arithmetic(instruction&255u,regs[(instruction>>16u)&255u],regs[instruction>>24u]);
 }
 set_scratch_double(off,regs[program.area]);set_scratch_double(off+2u,regs[program.volume]);set_scratch_double(off+4u,regs[program.rotated_volume]);
}
@compute @workgroup_size(64)
fn report_terms(@builtin(global_invocation_id)id:vec3<u32>){
 if history[9]==0u{return;}
 let i=id.x;
 if i<cfg.faces{terms(i,false,6u*i);}
 if i<history[9]{terms(i,true,6u*(cfg.faces+i));}
 if i<cfg.vertices{
   let a=position_bits(i,false);let b=position_bits(report[HEADER+i],true);
   var sq=ZERO;
   for(var j=0u;j<3u;j++){
      let d=f64_sub(f64_from_f32_bits(a[j]),f64_from_f32_bits(b[j]));
      let v=f64_mul(d,d);if j==0u{sq=v;}else{sq=f64_add(sq,v);}
   }
   set_scratch_double(12u*cfg.faces+2u*i,f64_sqrt(sq));
 }
}
@compute @workgroup_size(1)
fn report_totals(){
 if history[9]==0u{return;}
 var total:array<vec2<u32>,10>;
 for(var i=0u;i<history[1];i++){
   let cost=event_double(16u+8u*i+6u);
   if u64_lt(total[0],cost){total[0]=cost;} total[1]=f64_add(total[1],cost);
 }
 for(var i=0u;i<cfg.vertices;i++){
   let dist=scratch_double(12u*cfg.faces+2u*i);
   if u64_lt(total[2],dist){total[2]=dist;}
   total[3]=f64_add(total[3],f64_mul(dist,dist));
 }
 total[3]=f64_sqrt(f64_div(total[3],f64_from_u32(cfg.vertices)));
 for(var side=0u;side<2u;side++){
   let faces=select(cfg.faces,history[9],side==1u);
   for(var f=0u;f<faces;f++){
      let off=6u*(side*cfg.faces+f);
      total[4u+side]=f64_add(total[4u+side],scratch_double(off));
      total[6u+side]=f64_add(total[6u+side],scratch_double(off+2u));
      total[8u+side]=f64_add(total[8u+side],scratch_double(off+4u));
   }
 }
 for(var i=0u;i<10u;i++){write_double(34u+2u*i,total[i]);}
}


// XXH3 constants and scalar algorithm follow the project's xxhash-rust dependency. 
// Boost Software License - Version 1.0 - August 17th, 2003
// 
// Permission is hereby granted, free of charge, to any person or organization
// obtaining a copy of the software and accompanying documentation covered by
// this license (the "Software") to use, reproduce, display, distribute,
// execute, and transmit the Software, and to prepare derivative works of the
// Software, and to permit third-parties to whom the Software is furnished to
// do so, all subject to the following:
// 
// The copyright notices in the Software and this entire statement, including
// the above license grant, this restriction and the following disclaimer,
// must be included in all copies of the Software, in whole or in part, and
// all derivative works of the Software, unless such copies or derivative
// works are solely in the form of machine-executable object code generated by
// a source language processor.
// 
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
// SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
// FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.
// XXH3-128 with its standard default secret and zero seed. The input consists
// of two little-endian u64 counts, packed XYZ words and packed triangle IDs.
// Every admitted closed mesh has at least four vertices and four triangles.
const P1=vec2<u32>(0x9e3779b1u,0x85ebca87u);
const P2=vec2<u32>(0xc2b2ae3du,0x27d4eb4fu);
const P3=vec2<u32>(0x165667b1u,0x9e3779f9u);
const P4=vec2<u32>(0x85ebca77u,0xc2b2ae63u);
const P5=vec2<u32>(0x27d4eb2fu,0x165667c5u);
const P32A=0x9e3779b1u;
const P32B=0x85ebca77u;
const P32C=0xc2b2ae3du;
const SECRET=array<u32,48>(0x396cfeb8u,0xbe4ba423u,0x2c81017cu,0x1cad21f7u,0xe96dd4deu,0xdb979083u,0xa4a44072u,0x1f67b3b7u,0x4ee679cbu,0x78e5c0ccu,0x7dd05a82u,0x2172ffccu,0x744608b8u,0x8e2443f7u,0xe69035e0u,0x4c263a81u,0xbb52283cu,0xcb00c391u,0x8b65d088u,0xa32e531bu,0x97486471u,0x4ef90da2u,0x46ef1938u,0xd8acdea9u,0x3f76faa8u,0x3f349ce3u,0xc7bbdcf9u,0x1d4f0bc7u,0x4be0518au,0x3159b4cdu,0xc97e9fc8u,0x647378d9u,0x83acc5eau,0xc3ebd334u,0xffa081c5u,0xeb6313fau,0x51dd0d17u,0x49daf0b7u,0x265516d3u,0x9e68d429u,0x58be162bu,0xfca1477du,0xd1b8f88fu,0xce31d07au,0x8f3acb45u,0x28041695u,0xcafbd7afu,0x7e404bbbu);
fn h_mul32(a:u32,b:u32)->vec2<u32>{
 let a0=a&65535u;let a1=a>>16u;let b0=b&65535u;let b1=b>>16u;
 let low=a0*b0;let t=a1*b0+(low>>16u);let m=(t&65535u)+a0*b1;
 return vec2<u32>(a1*b1+(t>>16u)+(m>>16u),(m<<16u)|(low&65535u));
}
fn h_mul(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{let c=h_mul32(a.y,b.y);return vec2<u32>(c.x+a.x*b.y+a.y*b.x,c.y);}
fn h_fold(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{
 let p=h_mul32(a.y,b.y);let q=h_mul32(a.x,b.y);let r=h_mul32(a.y,b.x);let t=h_mul32(a.x,b.x);
 let m=u64_add(u64_add(vec2<u32>(0u,p.x),vec2<u32>(0u,q.y)),vec2<u32>(0u,r.y));
 let high=u64_add(u64_add(u64_add(t,vec2<u32>(0u,q.x)),vec2<u32>(0u,r.x)),vec2<u32>(0u,m.x));
 return high^vec2<u32>(m.y,p.y);
}
fn h_avalanche(x:vec2<u32>)->vec2<u32>{let a=h_mul(x^u64_shr(x,37u),vec2<u32>(0x16566791u,0x9e3779f9u));return a^u64_shr(a,32u);}
fn secret_word(p:u32)->u32{let word=SECRET[p/4u];let b=8u*(p%4u);if b==0u{return word;}return (word>>b)|(SECRET[p/4u+1u]<<(32u-b));}
fn secret64(p:u32)->vec2<u32>{return vec2<u32>(secret_word(p+4u),secret_word(p));}
fn mesh_word(i:u32)->u32{
 if i==0u{return history[8];}if i==2u{return history[9];}if i<4u{return 0u;}
 let j=i-4u;if j<3u*history[8]{return xyz[j];}return triangles[j-3u*history[8]];
}
fn mesh_u64(p:u32)->vec2<u32>{return vec2<u32>(mesh_word(p/4u+1u),mesh_word(p/4u));}
fn h_mix16(p:u32,k:u32)->vec2<u32>{return h_fold(mesh_u64(p)^secret64(k),mesh_u64(p+8u)^secret64(k+8u));}
fn h_mix32(out:ptr<function,array<vec2<u32>,2>>,i:u32,j:u32,k:u32){
 (*out)[0]=u64_add((*out)[0],h_mix16(i,k))^u64_add(mesh_u64(j),mesh_u64(j+8u));
 (*out)[1]=u64_add((*out)[1],h_mix16(j,k+16u))^u64_add(mesh_u64(i),mesh_u64(i+8u));
}
fn h_short(len:u32)->array<vec2<u32>,2>{
 let size=vec2<u32>(0u,len);var val=array<vec2<u32>,2>(h_mul(size,P1),ZERO);
 if len<=128u{
   if len>96u{h_mix32(&val,48u,len-64u,96u);}
   if len>64u{h_mix32(&val,32u,len-48u,64u);}
   if len>32u{h_mix32(&val,16u,len-32u,32u);}
   h_mix32(&val,0u,len-16u,0u);
 }else{
   for(var n=0u;n<4u;n++){h_mix32(&val,32u*n,32u*n+16u,32u*n);}
   val[0]=h_avalanche(val[0]);val[1]=h_avalanche(val[1]);
   for(var n=4u;n<len/32u;n++){h_mix32(&val,32u*n,32u*n+16u,3u+32u*(n-4u));}
   h_mix32(&val,len-16u,len-32u,103u);
 }
 let lo=h_avalanche(u64_add(val[0],val[1]));let hi=h_avalanche(u64_add(u64_add(h_mul(val[0],P1),h_mul(val[1],P4)),h_mul(size,P2)));
 return array<vec2<u32>,2>(lo,u64_sub(ZERO,hi));
}
fn h_stripe(acc:ptr<function,array<vec2<u32>,8>>,off:u32,key:u32){
 for(var j=0u;j<8u;j++){let d=mesh_u64(off+8u*j);let k=d^secret64(key+8u*j);
 (*acc)[j^1u]=u64_add((*acc)[j^1u],d);(*acc)[j]=u64_add((*acc)[j],h_mul32(k.y,k.x));}
}
fn h_merge(acc:ptr<function,array<vec2<u32>,8>>,key:u32,start:vec2<u32>)->vec2<u32>{
 var x=start;for(var j=0u;j<8u;j+=2u){x=u64_add(x,h_fold((*acc)[j]^secret64(key+8u*j),(*acc)[j+1u]^secret64(key+8u*(j+1u))));}
 return h_avalanche(x);
}
fn h_long(len:u32)->array<vec2<u32>,2>{
 var acc=array<vec2<u32>,8>(vec2<u32>(0u,P32C),P1,P2,P3,P4,vec2<u32>(0u,P32B),P5,vec2<u32>(0u,P32A));
 let stripes=(len-1u)/64u;for(var i=0u;i<stripes;i++){
   h_stripe(&acc,64u*i,8u*(i%16u));
   if i%16u==15u{for(var j=0u;j<8u;j++){let x=acc[j];acc[j]=h_mul((x^u64_shr(x,47u))^secret64(128u+j*8u),vec2<u32>(0u,P32A));}}
 }
 h_stripe(&acc,len-64u,121u);
 let size=vec2<u32>(0u,len);let lo=h_merge(&acc,11u,h_mul(size,P1));let hi=h_merge(&acc,117u,~h_mul(size,P2));
 return array<vec2<u32>,2>(lo,hi);
}
@compute @workgroup_size(1)
fn report_fingerprint(){
 if history[9]==0u{return;}
 let len=16u+12u*(history[8]+history[9]);var hash:array<vec2<u32>,2>;
 if len<=240u{hash=h_short(len);}else{hash=h_long(len);}
 report[60]=hash[1].x;report[61]=hash[1].y;report[62]=hash[0].x;report[63]=hash[0].y;
}


