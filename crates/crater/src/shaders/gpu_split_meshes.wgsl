// Values use the two-word binary64 operations from gpu_softf64.wgsl.
// A side's keyed corners are source vertices or unique source edges.
struct Constants {
    nx: vec2<u32>, ny: vec2<u32>, nz: vec2<u32>, offset: vec2<u32>,
    tolerance: vec2<u32>, side: u32, axis: u32,
}
struct Distance { value: vec2<u32>, sign: u32, padding: u32 }
@group(0) @binding(0) var<storage,read> positions: array<vec4<u32>>;
@group(0) @binding(1) var<storage,read> triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> edge_ids: array<vec4<u32>>;
@group(0) @binding(3) var<storage,read_write> distances: array<Distance>;
@group(0) @binding(4) var<storage,read_write> polygons: array<vec4<u32>>;
@group(0) @binding(5) var<storage,read_write> slots: array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> cut_positions: array<vec4<u32>>;
@group(0) @binding(7) var<storage,read_write> records: array<vec4<u32>>;
@group(0) @binding(8) var<storage,read_write> groups: array<vec2<u32>>;
@group(0) @binding(9) var<storage,read_write> out_vertices: array<vec4<u32>>;
@group(0) @binding(10) var<storage,read_write> out_faces: array<vec4<u32>>;
@group(0) @binding(11) var<uniform> k: Constants;
const NONE=0xffffffffu;
fn group_index(w:vec3<u32>,width:u32)->u32 {return w.x+w.y*width;}
@compute @workgroup_size(128)
fn vertex_distance(@builtin(workgroup_id) w:vec3<u32>, @builtin(num_workgroups) nw:vec3<u32>, @builtin(local_invocation_index) l:u32){
    let i=128u*group_index(w,nw.x)+l;
    if i>=arrayLength(&positions){return;}
    let p=positions[i];
    var value:vec2<u32>;
    if k.axis<3u {
        value=f64_add(f64_from_f32_bits(p[k.axis]),k.offset);
    }else{
        let x=f64_mul(f64_from_f32_bits(p.x),k.nx);
        let y=f64_mul(f64_from_f32_bits(p.y),k.ny);
        let z=f64_mul(f64_from_f32_bits(p.z),k.nz);
        value=f64_add(f64_add(f64_add(x,y),z),k.offset);
    }
    let outside=u64_lt(k.tolerance,f64_magnitude(value));
    distances[i]=Distance(value,select(2u,value.x>>31u,outside),0u);
}
struct Polygon {keys:vec4<u32>, n:u32}
// `keys[at]=key`, which DirectX does not take in a loop.
fn with_key(keys:vec4<u32>,at:u32,key:u32)->vec4<u32> {
    return select(keys,vec4<u32>(key),vec4<u32>(0u,1u,2u,3u)==vec4<u32>(at));
}
fn append(p:ptr<function,Polygon>,key:u32) {
    if (*p).n==0u || (*p).keys[(*p).n-1u]!=key {
        if (*p).n<4u {(*p).keys=with_key((*p).keys,(*p).n,key);(*p).n++;}
    }
}
@compute @workgroup_size(128)
fn clip(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let t=128u*group_index(w,nw.x)+l;if t>=arrayLength(&triangles){return;}
    let tri=triangles[t];let signs=vec3<u32>(distances[tri.x].sign,distances[tri.y].sign,distances[tri.z].sign);
    var p=Polygon(vec4<u32>(NONE),0u);
    for(var e=0u;e<3u;e++){
        let n=(e+1u)%3u;let a=signs[e];let b=signs[n];
        let inside=(a==k.side || a==2u);let next=(b==k.side || b==2u);
        if inside {append(&p,tri[e]);}
        if inside!=next {
            var key=arrayLength(&distances)+edge_ids[t][e];
            if a==2u {key=tri[e];}else if b==2u {key=tri[n];}
            append(&p,key);
        }
    }
    if p.n>1u && p.keys[p.n-1u]==p.keys.x {p.n--;p.keys=with_key(p.keys,p.n,NONE);}
    if p.n<3u {polygons[t]=vec4<u32>(NONE);return;}
    polygons[t]=p.keys;
    for(var j=0u;j<p.n;j++) {atomicMax(&slots[p.keys[j]],~(4u*t+j));}
}
fn between(from_bits:u32,to_bits:u32,ratio:vec2<u32>)->u32 {
    let x=f64_from_f32_bits(from_bits);let y=f64_from_f32_bits(to_bits);
    return f32_bits_from_f64(f64_add(x,f64_mul(f64_sub(y,x),ratio)));
}
fn interpolate(a:u32,b:u32)->vec4<u32>{
    let av=f64_magnitude(distances[a].value);let bv=f64_magnitude(distances[b].value);
    let scale=select(av,bv,u64_lt(av,bv));
    let first=f64_div(av,scale);let second=f64_div(bv,scale);
    var ratio=f64_div(first,f64_add(first,second));
    if a>b {ratio=f64_sub(vec2<u32>(0x3ff00000u,0u),ratio);}
    let v=positions[min(a,b)];let u=positions[max(a,b)];
    return vec4<u32>(between(v.x,u.x,ratio),between(v.y,u.y,ratio),between(v.z,u.z,ratio),0u);
}
@compute @workgroup_size(128)
fn crossings(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let t=128u*group_index(w,nw.x)+l;if t>=arrayLength(&triangles){return;}
    let p=polygons[t];let nv=arrayLength(&positions);
    for(var j=0u;j<4u;j++){
        let key=p[j];if key==NONE{break;}
        if key>=nv && atomicLoad(&slots[key])==~(4u*t+j){
            for(var e=0u;e<3u;e++){
                if edge_ids[t][e]==key-nv {
                    cut_positions[key-nv]=interpolate(triangles[t][e],triangles[t][(e+1u)%3u]);break;
                }
            }
        }
    }
}
fn position(key:u32)->vec3<u32>{
    if key<arrayLength(&positions){return positions[key].xyz;}
    return cut_positions[key-arrayLength(&positions)].xyz;
}
fn nondegenerate(a:vec3<u32>,b:vec3<u32>,c:vec3<u32>)->bool {
    let d1=bitcast<vec3<f32>>(b)-bitcast<vec3<f32>>(a);
    let d2=bitcast<vec3<f32>>(c)-bitcast<vec3<f32>>(a);
    let pos=d1.yzx*d2.zxy;let neg=d1.zxy*d2.yzx;
    let size=dot(abs(d1)+abs(d2),vec3<f32>(1.0));
    if any(abs(pos-neg)>(abs(pos)+abs(neg))*9.5367431640625e-7+vec3<f32>(size*7.52316384526264e-37+7.888609052210118e-31)){return true;}
    for(var i=0u;i<3u;i++){
        let j=(i+1u)%3u;let k2=(i+2u)%3u;
        let u=f64_from_f32_bits(a[j]);let v=f64_from_f32_bits(a[k2]);
        let x=f64_mul(f64_sub(f64_from_f32_bits(b[j]),u),f64_sub(f64_from_f32_bits(c[k2]),v));
        let y=f64_mul(f64_sub(f64_from_f32_bits(b[k2]),v),f64_sub(f64_from_f32_bits(c[j]),u));
        if !u64_is_zero(f64_magnitude(f64_sub(x,y))){return true;}
    }
    return false;
}
var<workgroup> prefix:array<vec2<u32>,128>;
@compute @workgroup_size(128)
fn count(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let g=group_index(w,nw.x);let t=128u*g+l;var mask=0u;
    if t<arrayLength(&polygons){
        let p=polygons[t];
        for(var j=0u;j<4u;j++){if p[j]==NONE {break;}if atomicLoad(&slots[p[j]])==~(4u*t+j){mask|=1u<<j;}}
        if p.x!=NONE {
            let a=position(p.x);let c=position(p.z);
            if nondegenerate(a,position(p.y),c){mask|=16u;}
            if p.w!=NONE && nondegenerate(a,c,position(p.w)){mask|=32u;}
        }
    }
    let own=vec2<u32>(countOneBits(mask&15u),countOneBits(mask>>4u));prefix[l]=own;
    for(var step=1u;step<128u;step*=2u){
        workgroupBarrier();var prior=vec2<u32>(0u);
        if l>=step{prior=prefix[l-step];}workgroupBarrier();prefix[l]+=prior;
    }
    if t<arrayLength(&polygons){records[t]=vec4<u32>(prefix[l]-own,mask,0u);}
    if l==127u && g+1u<arrayLength(&groups){groups[g]=prefix[l];}
}
@compute @workgroup_size(1)
fn group_scan(){var sum=vec2<u32>(0u);let n=arrayLength(&groups)-1u;
    for(var i=0u;i<n;i++){let v=groups[i];groups[i]=sum;sum+=v;}
    groups[n]=select(sum,vec2<u32>(0u),sum.y==0u);
}
@compute @workgroup_size(128)
fn scatter_vertices(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let g=group_index(w,nw.x);let t=128u*g+l;if t>=arrayLength(&polygons){return;}
    let rec=records[t];var next=groups[g].x+rec.x;
    for(var j=0u;j<4u;j++){if (rec.z&(1u<<j))!=0u{
        let key=polygons[t][j];atomicStore(&slots[key],next);out_vertices[next]=vec4<u32>(position(key),0u);next++;
    }}
}
@compute @workgroup_size(128)
fn scatter_faces(@builtin(workgroup_id) w:vec3<u32>,@builtin(num_workgroups) nw:vec3<u32>,@builtin(local_invocation_index) l:u32){
    let g=group_index(w,nw.x);let t=128u*g+l;if t>=arrayLength(&polygons){return;}
    let p=polygons[t];let r=records[t];var next=groups[g].y+r.y;
    if (r.z&16u)!=0u{out_faces[next]=vec4<u32>(atomicLoad(&slots[p.x]),atomicLoad(&slots[p.y]),atomicLoad(&slots[p.z]),t);next++;}
    if (r.z&32u)!=0u{out_faces[next]=vec4<u32>(atomicLoad(&slots[p.x]),atomicLoad(&slots[p.z]),atomicLoad(&slots[p.w]),t);}
}
