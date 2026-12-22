// Exact fused a*b+c for finite binary64 inputs. Limbs here are least significant
// first. The binary64 helpers use (high,low) pairs and round nearest-even.
fn wide_bits(a: vec4<u32>) -> u32 {
    if a.w != 0u { return 128u - countLeadingZeros(a.w); }
    if a.z != 0u { return 96u - countLeadingZeros(a.z); }
    if a.y != 0u { return 64u - countLeadingZeros(a.y); }
    return 32u - countLeadingZeros(a.x);
}
// Fixed components also compile on D3D12's FXC, which cannot store to a
// dynamically indexed vector lane in a loop.
fn wide_add(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let partial = a + b;
    let carry_x = select(0u, 1u, partial.x < a.x);
    let y = partial.y + carry_x;
    let carry_y = select(0u, 1u, partial.y < a.y || y < partial.y);
    let z = partial.z + carry_y;
    let carry_z = select(0u, 1u, partial.z < a.z || z < partial.z);
    return vec4<u32>(partial.x, y, z, partial.w + carry_z);
}
fn wide_sub(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let partial = a - b;
    let borrow_x = select(0u, 1u, a.x < b.x);
    let y = partial.y - borrow_x;
    let borrow_y = select(0u, 1u, a.y < b.y || partial.y < borrow_x);
    let z = partial.z - borrow_y;
    let borrow_z = select(0u, 1u, a.z < b.z || partial.z < borrow_y);
    return vec4<u32>(partial.x, y, z, partial.w - borrow_z);
}
fn wide_less(a: vec4<u32>, b: vec4<u32>) -> bool {
    if a.w!=b.w { return a.w<b.w; }
    if a.z!=b.z { return a.z<b.z; }
    if a.y!=b.y { return a.y<b.y; }
    return a.x<b.x;
}
fn wide_left(a: vec4<u32>, shift: u32) -> vec4<u32> {
    var limbs = a;
    switch shift / 32u {
        case 0u: {}
        case 1u: { limbs = vec4<u32>(0u, a.xyz); }
        case 2u: { limbs = vec4<u32>(0u, 0u, a.xy); }
        case 3u: { limbs = vec4<u32>(0u, 0u, 0u, a.x); }
        default: { return vec4<u32>(0u); }
    }
    let bits = shift % 32u;
    if bits == 0u { return limbs; }
    let carry = vec4<u32>(0u, limbs.xyz) >> vec4<u32>(32u - bits);
    return (limbs << vec4<u32>(bits)) | carry;
}
fn wide_right_jam(a: vec4<u32>, shift: u32) -> vec4<u32> {
    var limbs = a;
    switch shift / 32u {
        case 0u: {}
        case 1u: { limbs = vec4<u32>(a.yzw, 0u); }
        case 2u: { limbs = vec4<u32>(a.zw, 0u, 0u); }
        case 3u: { limbs = vec4<u32>(a.w, 0u, 0u, 0u); }
        default: {
            return vec4<u32>(select(0u, 1u, any(a != vec4<u32>(0u))), 0u, 0u, 0u);
        }
    }
    let bits = shift % 32u;
    if bits != 0u {
        let carry = vec4<u32>(limbs.yzw, 0u) << vec4<u32>(32u - bits);
        limbs = (limbs >> vec4<u32>(bits)) | carry;
    }
    let sticky = select(0u, 1u, any(wide_left(limbs, shift) != a));
    return vec4<u32>(limbs.x | sticky, limbs.yzw);
}
fn wide_align(a: vec4<u32>, shift: i32) -> vec4<u32> {
    if shift>=0 { return wide_left(a,u32(shift)); }
    return wide_right_jam(a,u32(-shift));
}

fn harmonic_fma(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
    let x=f64_decode(a);
    let y=f64_decode(b);
    let z=f64_decode(c);
    let sign=x.neg^y.neg;
    if u64_is_zero(x.m) || u64_is_zero(y.m) {
        return f64_add(vec2<u32>(sign<<31u,0u),c);
    }
    if u64_is_zero(z.m) { return f64_mul(a,b); }
    let ll=mul32(x.m.y,y.m.y);
    let lh=mul32(x.m.y,y.m.x);
    let hl=mul32(x.m.x,y.m.y);
    let hh=mul32(x.m.x,y.m.x);
    let product=wide_add(wide_add(vec4<u32>(ll.y,ll.x,hh.y,hh.x),
        vec4<u32>(0u,lh.y,lh.x,0u)),vec4<u32>(0u,hl.y,hl.x,0u));
    let addend=vec4<u32>(z.m.y,z.m.x,0u,0u);
    let product_scale=x.e+y.e;
    // A 106-bit product and 53-bit addend each align with top bit 124 or
    // lower. Only the smaller operand can lose low bits; then the other has
    // at least 19 trailing zeros and severe cancellation is impossible.
    let scale=max(product_scale+i32(wide_bits(product)),z.e+i32(wide_bits(addend)))-125;
    let left=wide_align(product,product_scale-scale);
    let right=wide_align(addend,z.e-scale);
    var magnitude=vec4<u32>(0u);
    var out_sign=sign;
    if sign==z.neg { magnitude=wide_add(left,right); }
    else if wide_less(left,right) { magnitude=wide_sub(right,left);out_sign=z.neg; }
    else { magnitude=wide_sub(left,right); }
    let bits=wide_bits(magnitude);
    if bits==0u { return vec2<u32>(0u); }
    let shift=max(63u,bits)-63u;
    let rounded=wide_right_jam(magnitude,shift);
    return f64_round(out_sign,scale+i32(shift),rounded.yx);
}
