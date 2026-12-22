
fn big_sign(a: array<u32, 8>) -> i32 {
    var x = a;
    if (x[7] & 0x80000000u) != 0u {
        return -1;
    }
    var any_bits = 0u;
    for (var k = 0u; k < 8u; k += 1u) {
        any_bits |= x[k];
    }
    return select(0, 1, any_bits != 0u);
}

// Biased exponent range (lowest, highest) of the nonzero coordinates; a
// subnormal, infinite or NaN coordinate makes it (0, 255) for good.
fn exponent_range(range: vec2<u32>, bits: vec3<u32>) -> vec2<u32> {
    var result = range;
    for (var k = 0u; k < 3u; k += 1u) {
        let magnitude = bits[k] & 0x7fffffffu;
        if magnitude == 0u {
            continue;
        }
        let exponent = magnitude >> 23u;
        if exponent == 0u || exponent == 255u {
            return vec2<u32>(0u, 255u);
        }
        result = vec2<u32>(min(result.x, exponent), max(result.y, exponent));
    }
    return result;
}

// Expand det[a,1; b,1; c,1; q,1] along its last column. Each of the
// 24 terms is a product of three binary32 significands (at most 72 bits).
// Their exponents span at most 3 * MAX_SPREAD. Even before cancellation,
// all partial signed sums fit in 72 + 168 + ceil(log2(24)) bits.
fn exact_shewchuk(
    a:vec3<u32>, b:vec3<u32>, c:vec3<u32>, q:vec3<u32>, lowest:u32,
) -> array<u32,8> {
    let points = array<vec3<u32>,4>(a,b,c,q);
    var sum:array<u32,8>;
    // The uniform zero prevents FXC from inlining every term and carry.
    for (var term=0u; term<24u+exact_zero; term++) {
        let omit=term/6u;
        let axis=(term%6u)/2u;
        let odd=(term&1u)!=0u;
        let x=points[select(0u,1u,omit==0u)][axis];
        let y=points[select(1u,2u,omit<=1u)][(axis+select(1u,2u,odd))%3u];
        let z=points[select(2u,3u,omit<=2u)][(axis+select(2u,1u,odd))%3u];
        let mags=vec3<u32>(x,y,z)&vec3<u32>(0x7fffffffu);
        if any(mags==vec3<u32>(0u)) {continue;}
        let sig=(mags&vec3<u32>(0x7fffffu))|vec3<u32>(0x800000u);
        let xy=mul_wide(sig.x,sig.y);
        let lo=mul_wide(xy.x,sig.z);
        let hi=mul_wide(xy.y,sig.z);
        let middle=lo.y+hi.x;
        let product=vec3<u32>(lo.x,middle,hi.y+select(0u,1u,middle<lo.y));
        let shift=(mags.x>>23u)+(mags.y>>23u)+(mags.z>>23u)-3u*lowest;
        let offset=shift&31u;
        let negative=((((x^y^z)>>31u)!=0u) != ((omit&1u)==0u)) != odd;
        var carry=select(0u,1u,negative);
        for(var k=0u;k<8u+exact_zero;k++){
            let limb=k-(shift>>5u);
            var word=0u;
            if limb<3u {word=product[limb]<<offset;}
            if offset!=0u && limb>=1u && limb<=3u {
                word|=product[limb-1u]>>(32u-offset);
            }
            if negative {word=~word;}
            let prev=sum[k];
            let added=prev+word;
            sum[k]=added+carry;
            carry=select(0u,1u,added<prev || sum[k]<added);
        }
    }
    return sum;
}
