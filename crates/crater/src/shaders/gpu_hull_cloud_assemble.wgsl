struct Params {n:u32,f:u32,pad_f:u32,cap:u32,groups:u32,stage_k:u32,stage_j:u32,face_scan:u32}
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> points:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> lex:array<u32>;
@group(0) @binding(3) var<storage,read> rings:array<u32>;
@group(0) @binding(4) var<storage,read_write> rank:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> blocks:array<u32>;
@group(0) @binding(6) var<storage,read_write> output:array<u32>;
@group(0) @binding(7) var<storage,read_write> keys:array<vec4<u32>>;
@group(0) @binding(8) var<storage,read_write> offsets:array<u32>;
fn vcap()->u32{return min(params.n,2u*params.cap);}
fn dispositions()->u32{return 8u+4u*vcap();}
fn triangles()->u32{return dispositions()+params.n;}
fn facets()->u32{return triangles()+16u*params.cap;}
fn perimeters()->u32{return facets()+4u*params.cap;}
@compute @workgroup_size(64)
fn mark(@builtin(global_invocation_id) id:vec3<u32>){
    if id.x>=params.f{return;}
    let start=id.x*32u;let n=rings[start];
    for(var k=0u;k<n;k++){atomicStore(&rank[rings[start+1u+k]],1u);}
}
@compute @workgroup_size(64)
fn vertices_local(@builtin(global_invocation_id) id:vec3<u32>){
    let group=id.x;let begin=256u*group;
    if begin>=params.n {return;}
    var used=0u;
    for(var i=begin;i<min(begin+256u,params.n);i++){
        let s=lex[i];
        if atomicLoad(&rank[s])!=0u {used++;atomicStore(&rank[s],used);}
    }
    blocks[group]=used;
}
@compute @workgroup_size(1)
fn prefix(){
    var next=0u;
    for(var i=0u;i<params.groups;i++){
        let len=blocks[i];blocks[i]=next;next+=len;
    }
    if params.face_scan==0u {output[1]=next;}
    else {output[4]=next;}
}
@compute @workgroup_size(64)
fn emit_vertices(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if i>=params.n{return;}
    let source=lex[i];let local=atomicLoad(&rank[source]);
    var value=params.n;
    if local!=0u {
        value=blocks[i/256u]+local-1u;
        if value>=vcap(){return;}
        atomicStore(&rank[source],value+1u);
        let p=points[source];
        let bits=select(p.xyz,vec3<u32>(0u),p.xyz==vec3<u32>(0x80000000u));
        for(var j=0u;j<3u;j++){output[8u+4u*value+j]=bits[j];}
        output[8u+4u*value+3u]=source;
    }
    output[dispositions()+source]=value;
}
@compute @workgroup_size(64)
fn make_keys(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if i>=params.pad_f{return;}
    var key=vec4<u32>(0xffffffffu);
    if i<params.f {
        let start=32u*i;
        key=vec4<u32>(atomicLoad(&rank[rings[start+1u]]),atomicLoad(&rank[rings[start+2u]]),i,0u);
    }
    keys[i]=key;
}
fn greater(a:vec4<u32>,b:vec4<u32>)->bool {
    if a.x!=b.x{return a.x>b.x;}
    if a.y!=b.y{return a.y>b.y;}
    return a.z>b.z;
}
@compute @workgroup_size(64)
fn sort_step(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;let j=i^params.stage_j;
    if i>=params.pad_f || j<=i {return;}
    let a=keys[i];let b=keys[j];
    let upward=(i&params.stage_k)==0u;
    if (upward && greater(a,b)) || (!upward && greater(b,a)) {keys[i]=b;keys[j]=a;}
}
@compute @workgroup_size(64)
fn faces_local(@builtin(global_invocation_id) id:vec3<u32>){
    let group=id.x;let begin=group*256u;if begin>=params.f{return;}
    var count=0u;
    for(var i=begin;i<min(params.f,begin+256u);i++){
        offsets[i]=count;count+=rings[32u*keys[i].z];
    }
    blocks[group]=count;
}
@compute @workgroup_size(64)
fn emit_faces(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if i>=params.f{return;}
    let start=32u*keys[i].z;let n=rings[start];
    let perimeter=blocks[i/256u]+offsets[i];let tri=perimeter-2u*i;
    if perimeter+n>6u*params.cap || n<3u {return;}
    let slot=facets()+4u*i;
    output[slot]=perimeter;output[slot+1u]=perimeter+n;output[slot+2u]=tri;output[slot+3u]=tri+n-2u;
    let a=atomicLoad(&rank[rings[start+1u]])-1u;
    var b=a;
    for(var k=0u;k<n;k++){
        let c=atomicLoad(&rank[rings[start+1u+k]])-1u;output[perimeters()+perimeter+k]=c;
        if k>=2u {
            let at=triangles()+4u*(tri+k-2u);
            output[at]=a;output[at+1u]=b;output[at+2u]=c;output[at+3u]=i;
        }
        b=c;
    }
}
@compute @workgroup_size(1)
fn finish(){
    let v=output[1];let f=params.f;let r=output[4];let t=r-2u*f;
    if v<4u || v>vcap() || f<4u || r%2u!=0u || v+f!=r/2u+2u || t!=2u*v-4u || r>6u*params.cap || t>4u*params.cap {return;}
    output[2]=t;output[3]=f;output[5]=r;output[0]=1u;
}
