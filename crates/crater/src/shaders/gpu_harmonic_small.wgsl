// All vector components are exact binary64 words (high, low).
// x is first in the storage buffer and is never read back during the solve.
struct HarmonicDimensions { rows:u32, unit_weights:u32, maximum:u32, reserved:u32 }
struct HarmonicState {
    rz:vec2<u32>, alpha:vec2<u32>, beta:vec2<u32>, residual:vec2<u32>,
    tolerance:vec2<u32>, iterations:u32, status:u32
}
@group(0) @binding(0) var<uniform> hd:HarmonicDimensions;
@group(0) @binding(1) var<storage,read_write> hs:HarmonicState;
@group(0) @binding(2) var<storage,read_write> hv:array<vec2<u32>>;
@group(0) @binding(3) var<storage,read> row_offsets:array<u32>;
@group(0) @binding(4) var<storage,read> columns:array<u32>;
@group(0) @binding(5) var<storage,read> weights:array<vec2<u32>>;
@group(0) @binding(6) var<storage,read> diagonals:array<vec2<u32>>;

// Vector slots contain x, residual, direction, matrix-direction, preconditioned.
// Three scalar rows follow: p.Ap, r.r and r.z.
fn slot(v:u32,i:u32)->u32 { return v*3u*hd.rows+i; }
fn metric(v:u32,row:u32)->u32 { return (15u+v)*hd.rows+row; }
fn finite64(v:vec2<u32>)->bool { return (v.x&0x7ff00000u)!=0x7ff00000u; }
fn positive64(v:vec2<u32>)->bool { return finite64(v) && (v.x&0x80000000u)==0u && any(v!=vec2<u32>(0u)); }
fn isnan64(x:vec2<u32>)->bool {
    return !finite64(x) && ((x.x & 0xfffffu)!=0u || x.y!=0u);
}
fn hmul(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    if finite64(a)&&finite64(b) {return f64_mul(a,b);}
    if isnan64(a)||isnan64(b)||u64_is_zero(f64_magnitude(a))||u64_is_zero(f64_magnitude(b)) {
        return vec2<u32>(0x7ff80000u,0u);
    }
    return vec2<u32>(((a.x^b.x)&0x80000000u)|0x7ff00000u,0u);
}
fn hadd(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    if finite64(a)&&finite64(b) {return f64_add(a,b);}
    if isnan64(a)||isnan64(b)||(!finite64(a)&&!finite64(b)&&a.x!=b.x) {
        return vec2<u32>(0x7ff80000u,0u);
    }
    return select(b,a,!finite64(a));
}
fn hfma(a:vec2<u32>,b:vec2<u32>,c:vec2<u32>)->vec2<u32> {
    if finite64(a)&&finite64(b) {
        if !finite64(c) {return c;}
        return harmonic_fma(a,b,c);
    }
    return hadd(hmul(a,b),c);
}
fn row_dot(left:u32,right:u32,row:u32)->vec2<u32> {
    let a=slot(left,3u*row);let b=slot(right,3u*row);
    return hfma(hv[a],hv[b],hfma(hv[a+1u],hv[b+1u],hmul(hv[a+2u],hv[b+2u])));
}
@compute @workgroup_size(64)
fn exact_matrix(@builtin(global_invocation_id) id:vec3<u32>){
    if hs.status!=0u || id.x>=hd.rows*3u{return;}
    let row=id.x/3u;let axis=id.x%3u;
    var sum=hmul(hv[slot(2u,id.x)],diagonals[row]);
    for(var j=row_offsets[row];j<row_offsets[row+1u];j++){
        let value=hv[slot(2u,3u*columns[j]+axis)];
        if hd.unit_weights!=0u {sum=hadd(sum,f64_neg(value));}
        else {sum=hfma(value,f64_neg(weights[j]),sum);}
    }
    hv[slot(3u,id.x)]=sum;
}
@compute @workgroup_size(64)
fn exact_denominator_rows(@builtin(global_invocation_id) id:vec3<u32>){
    if hs.status==0u && id.x<hd.rows { hv[metric(0u,id.x)]=row_dot(2u,3u,id.x); }
}
@compute @workgroup_size(1)
fn exact_alpha(){
    if hs.status!=0u{return;}
    var product=vec2<u32>(0u);
    for(var row=0u;row<hd.rows;row++){product=hadd(product,hv[metric(0u,row)]);}
    if !positive64(product){hs.status=3u;return;}
    hs.alpha=f64_div(hs.rz,product);
    if !finite64(hs.alpha){hs.status=3u;}
}
@compute @workgroup_size(64)
fn exact_update(@builtin(global_invocation_id) id:vec3<u32>){
    if hs.status!=0u || id.x>=hd.rows*3u{return;}
    let i=id.x;let rindex=slot(1u,i);
    hv[i]=hfma(hv[slot(2u,i)],hs.alpha,hv[i]);
    let residual=hfma(hv[slot(3u,i)],f64_neg(hs.alpha),hv[rindex]);
    hv[rindex]=residual;
    hv[slot(4u,i)]=hmul(residual,diagonals[hd.rows+i/3u]);
}
@compute @workgroup_size(64)
fn exact_norm_rows(@builtin(global_invocation_id) id:vec3<u32>){
    if hs.status==0u && id.x<hd.rows {
        hv[metric(1u,id.x)]=row_dot(1u,1u,id.x);
        hv[metric(2u,id.x)]=row_dot(1u,4u,id.x);
    }
}
@compute @workgroup_size(1)
fn exact_beta(){
    if hs.status!=0u{return;}
    var squared=vec2<u32>(0u);var next_rz=vec2<u32>(0u);
    for(var row=0u;row<hd.rows;row++){
        squared=hadd(squared,hv[metric(1u,row)]);
        next_rz=hadd(next_rz,hv[metric(2u,row)]);
    }
    hs.iterations+=1u;
    if !finite64(squared){hs.status=3u;return;}
    hs.residual=f64_sqrt(squared);
    if !finite64(hs.residual){hs.status=3u;return;}
    if !u64_lt(f64_magnitude(hs.tolerance),hs.residual){hs.status=1u;return;}
    if !positive64(next_rz){hs.status=3u;return;}
    hs.beta=f64_div(next_rz,hs.rz);
    hs.rz=next_rz;
    if hs.iterations==hd.maximum{hs.status=2u;}
}
@compute @workgroup_size(64)
fn exact_direction(@builtin(global_invocation_id) id:vec3<u32>){
    if hs.status==0u && id.x<hd.rows*3u {
        let i=slot(2u,id.x);
        // CPU direction uses a separately rounded product and addition.
        hv[i]=hadd(hv[slot(4u,id.x)],hmul(hv[i],hs.beta));
    }
}

// Validate the same f64 source-plus-displacement and f32 conversion as host
// assembly. Visit active rows in source order to retain its first error.
@compute @workgroup_size(1)
fn exact_validate_output(){
    if hs.status!=1u && hs.status!=2u{return;}
    for(var row=0u;row<hd.rows;row++){
        for(var axis=0u;axis<3u;axis++){
            let i=3u*row+axis;
            let output=hadd(diagonals[2u*hd.rows+i],hv[i]);
            if !finite64(output) || (f32_bits_from_f64(output)&0x7f800000u)==0x7f800000u{
                hs.iterations=row;
                hs.status=4u;
                return;
            }
        }
    }
}
