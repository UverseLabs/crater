struct Params { dist: vec2<u32>, nv:u32, nt:u32, opaque:u32, max_pairs:u32, source_volume_exponent:u32, _c:u32 }
struct Source { p:vec4<u32>, nx:vec2<u32>, ny:vec2<u32>, nz:vec2<u32>, pad:vec2<u32> }
struct Node { lo:vec3<f32>, end:u32, hi:vec3<f32>, leaf:u32 }
@group(0) @binding(0) var<storage,read> source:array<Source>;
@group(0) @binding(1) var<storage,read> faces:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> nodes:array<Node>;
@group(0) @binding(3) var<storage,read_write> pos:array<vec4<u32>>;
@group(0) @binding(4) var<storage,read_write> report:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> terms:array<vec2<u32>>;
@group(0) @binding(6) var<uniform> params:Params;

fn offset_sub_fast(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return f64_add_fast(a, f64_neg(b));
}

fn displaced(p:u32,n:vec2<u32>)->u32 {
    return f32_bits_from_f64(f64_add_fast(f64_from_f32_bits(p), f64_mul_fast(n,params.dist)));
}
@compute @workgroup_size(64)
fn positions(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=params.nv{return;}let s=source[i];
    var p=s.p.xyz;
    if any(f64_magnitude(params.dist)!=vec2<u32>(0)) && s.p.w!=0u {
        p=vec3<u32>(displaced(p.x,s.nx),displaced(p.y,s.ny),displaced(p.z,s.nz));
    }
    if any(p!=s.p.xyz){atomicAdd(&report[0],1u);}
    let mag=p & vec3<u32>(0x7fffffffu);
    if any((mag!=vec3<u32>(0))&(mag<vec3<u32>(0x00800000u))) || any(mag>vec3<u32>(0x40800000u)){atomicOr(&report[3],1u);}
    pos[i]=vec4<u32>(p,i);
}

// A coordinate projection defines a plane through the 3D line a--b.
// Decide its strict side only when the computed two-product determinant
// certifies the exact sign. The input gate excludes nonfinite and subnormal
// vertices. The relative margin covers the four differences, two products
// and subtraction. The absolute margin covers differences and products
// flushed to zero on adapters that flush subnormal intermediates.
fn projected_side(a: vec3<f32>, b: vec3<f32>, p: vec3<f32>, axis: u32) -> i32 {
    let u = opaque3(b - a);
    let v = opaque3(p - a);
    let j = (axis + 1u) % 3u;
    let k = (axis + 2u) % 3u;
    let left = u[j] * v[k];
    let right = u[k] * v[j];
    let determinant = left - right;
    let edges = max(max(abs(u), abs(v)), vec3<f32>(1.0));
    let bound = RELATIVE_BOUND * (abs(left) + abs(right))
        + ABSOLUTE_BOUND * max(edges.x, max(edges.y, edges.z));
    if determinant > bound { return 1; }
    if -determinant > bound { return -1; }
    return 0;
}

// All intersections must lie on a's edge. The only corners of b allowed
// on its plane are actual shared 3D endpoints, so the intersection can
// consist only of their common corner or edge.
fn projected_separator(a: array<vec3<f32>, 3>, b: array<vec3<f32>, 3>) -> bool {
    for (var edge = 0u; edge < 3u; edge++) {
        let start = a[edge];
        let end = a[(edge + 1u) % 3u];
        let third = a[(edge + 2u) % 3u];
        for (var axis = 0u; axis < 3u; axis++) {
            let inside = projected_side(start, end, third, axis);
            if inside == 0 { continue; }
            var separated = true;
            for (var j = 0u; j < 3u; j++) {
                let p = b[j];
                if all(p == start) || all(p == end) { continue; }
                if projected_side(start, end, p, axis) != -inside {
                    separated = false;
                    break;
                }
            }
            if separated { return true; }
        }
    }
    return false;
}


fn vertex(i:u32)->vec3<f32>{return bitcast<vec3<f32>>(pos[i].xyz);}
@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=params.nt{return;}
    let a=faces[i].xyz;let a0=vertex(a.x);let a1=vertex(a.y);let a2=vertex(a.z);
    let lo=min(a0,min(a1,a2));let hi=max(a0,max(a1,a2));
    // Fast positive quality certificate. Anything at the boundary is deferred.
    let e=a1-a0;let f=a2-a0;let hi_edge=max(abs(e),max(abs(f),abs(a2-a1)));
    let m=max(hi_edge.x,max(hi_edge.y,hi_edge.z));let c=abs(cross(e,f));
    if m<0x1p-25f || max(c.x,max(c.y,c.z))<=0.0001*m*m {atomicOr(&report[3],2u);}
    var pairs=0u;var adj=0u;var uncertain=0u;var n=0u;
    // The input hierarchy includes 1/16 padding. Only this distance plus a
    // rounding margin is needed. Each bounded coordinate and bound rounds
    // by at most 2^-22; 2^-17 covers their sum and the normal multiplication.
    let distance = abs(bitcast<f32>(f32_bits_from_f64(params.dist)));
    let shrink = 0.0625f - (distance + 0x1p-17f);
    let prune_low = lo + vec3<f32>(shrink);
    let prune_high = hi - vec3<f32>(shrink);
    while n<arrayLength(&nodes) {
        let node=nodes[n];
        if any(prune_low>node.hi) || any(prune_high<node.lo){n=node.end;continue;}
        n+=1u;if node.leaf==0xffffffffu || node.leaf<=i{continue;}
        let b=faces[node.leaf].xyz;let b0=vertex(b.x);let b1=vertex(b.y);let b2=vertex(b.z);
        if any(lo>max(b0,max(b1,b2))) || any(hi<min(b0,min(b1,b2))){continue;}
        pairs+=1u;
        adj+=u32(any(b==vec3<u32>(a.x))||any(b==vec3<u32>(a.y))||any(b==vec3<u32>(a.z)));
        if !certified_no_contact(a0,a1,a2,b0,b1,b2) {
            let left = array<vec3<f32>, 3>(a0, a1, a2);
            let right = array<vec3<f32>, 3>(b0, b1, b2);
            if !projected_separator(left, right) && !projected_separator(right, left) {
                uncertain += 1u;
            }
        }
    }
    atomicAdd(&report[1],pairs);atomicAdd(&report[2],adj);atomicAdd(&report[4],uncertain);
}
fn f_at(p:vec3<u32>,i:u32)->vec2<u32>{return f64_from_f32_bits(p[i]);}
@compute @workgroup_size(64)
fn triangle_terms(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=params.nt{return;}
    var ids=faces[i].xyz;
    if ids.y<ids.x && ids.y<=ids.z{ids=ids.yzx;}else if ids.z<ids.x && ids.z<ids.y{ids=ids.zxy;}
    let a=pos[ids.x].xyz;let b=pos[ids.y].xyz;let c=pos[ids.z].xyz;
    var t=vec2<u32>(0u);
    for(var k=0u;k<3u+params.opaque;k+=1u){
        let j=(k+1u)%3u;let l=(k+2u)%3u;
        let cross_component=offset_sub_fast(f64_mul_fast(f_at(b,j),f_at(c,l)),f64_mul_fast(f_at(b,l),f_at(c,j)));
        let term=f64_mul_fast(f_at(a,k),cross_component);
        if k==0u{t=term;}else{t=f64_add_fast(t,term);}
    }
    terms[i]=f64_div(t,vec2<u32>(0x40180000u,0u));
}
@compute @workgroup_size(1)
fn volume(){
    var sum=vec2<u32>(0u);
    for(var i=0u;i<params.nt;i+=1u){sum=f64_add_fast(sum,terms[i]);}
    store_offset_volume(sum);
}

fn store_offset_volume(sum: vec2<u32>) {
    if atomicLoad(&report[1]) > params.max_pairs { atomicOr(&report[3], 4u); }
    atomicStore(&report[5],sum.x);atomicStore(&report[6],sum.y);
}
