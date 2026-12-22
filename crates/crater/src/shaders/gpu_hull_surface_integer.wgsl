
fn big_add(a: array<u32, 8>, b: array<u32, 8>) -> array<u32, 8> {
    var x = a;
    var y = b;
    var r: array<u32, 8>;
    var carry = 0u;
    for (var k = 0u; k < 8u; k += 1u) {
        let s = x[k] + y[k];
        let c1 = select(0u, 1u, s < x[k]);
        let t = s + carry;
        let c2 = select(0u, 1u, t < s);
        r[k] = t;
        carry = c1 + c2;
    }
    return r;
}

fn big_negate(a: array<u32, 8>) -> array<u32, 8> {
    var x = a;
    var r: array<u32, 8>;
    var carry = 1u;
    for (var k = 0u; k < 8u; k += 1u) {
        let t = ~x[k] + carry;
        carry = select(0u, 1u, carry == 1u && t == 0u);
        r[k] = t;
    }
    return r;
}

fn big_sub(a: array<u32, 8>, b: array<u32, 8>) -> array<u32, 8> {
    return big_add(a, big_negate(b));
}

fn big_negative(a: array<u32, 8>) -> bool {
    var x = a;
    return (x[7] & 0x80000000u) != 0u;
}

fn big_abs(a: array<u32, 8>) -> array<u32, 8> {
    if big_negative(a) {
        return big_negate(a);
    }
    return a;
}

// Limbs up to the highest nonzero one.
fn big_length(a: array<u32, 8>) -> u32 {
    var x = a;
    var length = 0u;
    for (var k = 0u; k < 8u; k += 1u) {
        if x[k] != 0u {
            length = k + 1u;
        }
    }
    return length;
}

// a * b for |a * b| < 2^255: magnitudes multiplied over their nonzero
// limbs only (schoolbook), then the sign applied.
fn big_mul(a: array<u32, 8>, b: array<u32, 8>) -> array<u32, 8> {
    let negative = big_negative(a) != big_negative(b);
    var x = big_abs(a);
    var y = big_abs(b);
    let x_length = big_length(x);
    let y_length = big_length(y);
    var r: array<u32, 8>;
    for (var i = 0u; i < x_length; i += 1u) {
        if x[i] == 0u {
            continue;
        }
        var carry = 0u;
        for (var j = 0u; j < y_length && i + j < 8u; j += 1u) {
            // r + x*y + carry < 2^64, so the high word cannot overflow.
            let p = mul_wide(x[i], y[j]);
            let s1 = r[i + j] + p.x;
            let c1 = select(0u, 1u, s1 < p.x);
            let s2 = s1 + carry;
            let c2 = select(0u, 1u, s2 < carry);
            r[i + j] = s2;
            carry = p.y + c1 + c2;
        }
        for (var k = i + y_length; k < 8u && carry != 0u; k += 1u) {
            let t = r[k] + carry;
            carry = select(0u, 1u, t < carry);
            r[k] = t;
        }
    }
    if negative {
        return big_negate(r);
    }
    return r;
}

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

// The coordinate `bits` as the integer value / 2^(lowest - 150), where
// `lowest` is the smallest biased exponent of the predicate's nonzero
// coordinates (an exact power-of-two scaling common to all of them).
fn big_from(bits: u32, lowest: u32) -> array<u32, 8> {
    var r: array<u32, 8>;
    let magnitude = bits & 0x7fffffffu;
    if magnitude == 0u {
        return r;
    }
    let shift = (magnitude >> 23u) - lowest;
    let mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    let limb = shift >> 5u;
    let bit = shift & 31u;
    r[limb] = mantissa << bit;
    if bit != 0u {
        r[limb + 1u] = mantissa >> (32u - bit);
    }
    if (bits & 0x80000000u) != 0u {
        return big_negate(r);
    }
    return r;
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

fn big_point(bits: vec3<u32>, lowest: u32) -> array<array<u32, 8>, 3> {
    return array<array<u32, 8>, 3>(
        big_from(bits.x, lowest),
        big_from(bits.y, lowest),
        big_from(bits.z, lowest),
    );
}

// Shewchuk's det[a - q; b - q; c - q] in integers (scaled by a power of two).
fn exact_shewchuk(
    a: vec3<u32>,
    b: vec3<u32>,
    c: vec3<u32>,
    q: vec3<u32>,
    lowest: u32,
) -> array<u32, 8> {
    let pa = big_point(a, lowest);
    let pb = big_point(b, lowest);
    let pc = big_point(c, lowest);
    let pq = big_point(q, lowest);
    let adx = big_sub(pa[0], pq[0]);
    let ady = big_sub(pa[1], pq[1]);
    let adz = big_sub(pa[2], pq[2]);
    let bdx = big_sub(pb[0], pq[0]);
    let bdy = big_sub(pb[1], pq[1]);
    let bdz = big_sub(pb[2], pq[2]);
    let cdx = big_sub(pc[0], pq[0]);
    let cdy = big_sub(pc[1], pq[1]);
    let cdz = big_sub(pc[2], pq[2]);
    let bc = big_sub(big_mul(bdy, cdz), big_mul(bdz, cdy));
    let ca = big_sub(big_mul(cdy, adz), big_mul(cdz, ady));
    let ab = big_sub(big_mul(ady, bdz), big_mul(adz, bdy));
    return big_add(big_add(big_mul(adx, bc), big_mul(bdx, ca)), big_mul(cdx, ab));
}
