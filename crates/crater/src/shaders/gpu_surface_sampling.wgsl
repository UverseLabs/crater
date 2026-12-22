// Exact GPU replay of `PreparedSurfaceSampler::sample` (sampling.rs).
//
// WebGPU has no f64, so every f64 operation of the CPU sampler is evaluated
// in software on IEEE-754 binary64 bit patterns held as vec2<u32>(low, high):
// add, multiply, divide and square root round to nearest-even exactly as the
// hardware does, and the f32/f64 conversions are the exact Rust `as` casts.
// Integer arithmetic is never reassociated by drivers, so the replay is
// bitwise identical to the CPU for every sample. Inputs are finite (the mesh
// rejects non-finite vertices and attributes); results never overflow f64.
//
// One thread per sample, writing resident output channels:
//   positions          3 words per sample (f32 bits)
//   geometric_normals  3 words (f32 bits)
//   provenance         7 words: source triangle, barycentric f64 x3 (lo, hi)
//   attributes         `attribute_stride` words: normal 3, tangent 4,
//                      tex_coords_0 2, color_0 4, material 1 (present only)
//   selection          5 words: alias record, radial f64, coordinate 3 f64
// `selection` lets the host rebuild a sample with its own f64 hardware from
// 20 bytes instead of downloading every channel.

struct Params {
    // count, chunk base, chunk sample count, record count
    p0: vec4<u32>,
    // multiplier, offset, pattern (0 stratified, 1 quasi-random), channels
    p1: vec4<u32>,
    // jitter (lo, hi), alias key (lo, hi)
    p2: vec4<u32>,
    // rotations of dimensions 0 and 1
    p3: vec4<u32>,
    // rotations of dimensions 2 and 3
    p4: vec4<u32>,
    // count as f64, record count as f64
    p5: vec4<u32>,
    // workgroups per dispatch row, attribute stride, unused, material offset
    p6: vec4<u32>,
    // word offsets of normals, tangents, tex_coords_0, colors_0 in `source`
    p7: vec4<u32>,
    // Loop bounds 3, 4, 32, 62 and 55, passed at run time: D3D12's FXC
    // inlines every function and unrolls constant loops, which made this
    // kernel take many minutes to compile. Each heavy binary64 operation
    // therefore has only one or two call sites, inside such loops.
    p8: vec4<u32>,
    p9: vec4<u32>,
}

// `digit as f64 * factor` of the radical inverse in bases 2, 3, 5 and 7,
// two f64 per vec4: base 2 levels 0..32 at entry 0, base 3 levels 0..21 at
// 64, base 5 levels 0..14 at 127, base 7 levels 0..12 at 197 (281 entries).
struct Terms {
    values: array<vec4<u32>, 141>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> terms: Terms;
// Per alias column: probability (lo, hi), alias record.
@group(0) @binding(2) var<storage, read> select_table: array<u32>;
// Per record: v0, v1, v2, source triangle, canonical corners (2 bits each),
// geometric normal x, y, z (f32 bits).
@group(0) @binding(3) var<storage, read> records: array<u32>;
// Positions (3 words per vertex) followed by the present attribute channels
// and triangle materials at the offsets in `params`.
@group(0) @binding(4) var<storage, read> source: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_positions: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_geometric_normals: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_provenance: array<u32>;
@group(0) @binding(8) var<storage, read_write> out_attributes: array<u32>;
@group(0) @binding(9) var<storage, read_write> out_selection: array<u32>;

const CHANNEL_NORMALS: u32 = 1u;
const CHANNEL_TANGENTS: u32 = 2u;
const CHANNEL_TEX_COORDS: u32 = 4u;
const CHANNEL_COLORS: u32 = 8u;
const CHANNEL_MATERIALS: u32 = 16u;

const F64_ONE: vec2<u32> = vec2<u32>(0u, 0x3ff00000u);

// ---- 64-bit unsigned integers as vec2<u32>(low, high) ----

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    return vec2<u32>(low, a.y + b.y + select(0u, 1u, low < a.x));
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn u64_is_zero(a: vec2<u32>) -> bool {
    return (a.x | a.y) == 0u;
}

// 0 <= s < 64.
fn u64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return a;
    }
    if (s >= 32u) {
        return vec2<u32>(0u, a.x << (s - 32u));
    }
    return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

// 0 <= s < 64.
fn u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return a;
    }
    if (s >= 32u) {
        return vec2<u32>(a.y >> (s - 32u), 0u);
    }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

// Right shift by any amount; a set bit 0 records discarded non-zero bits.
fn u64_shr_jam(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return a;
    }
    if (s >= 64u) {
        return vec2<u32>(select(0u, 1u, !u64_is_zero(a)), 0u);
    }
    let shifted = u64_shr(a, s);
    let restored = u64_shl(shifted, s);
    let lost = restored.x != a.x || restored.y != a.y;
    return vec2<u32>(shifted.x | select(0u, 1u, lost), shifted.y);
}

fn u64_leading_zeros(a: vec2<u32>) -> u32 {
    if (a.y != 0u) {
        return countLeadingZeros(a.y);
    }
    return 32u + countLeadingZeros(a.x);
}

fn mul32_wide(a: u32, b: u32) -> vec2<u32> {
    let a_low = a & 0xffffu;
    let a_high = a >> 16u;
    let b_low = b & 0xffffu;
    let b_high = b >> 16u;
    let p0 = a_low * b_low;
    let p1 = a_low * b_high;
    let p2 = a_high * b_low;
    let p3 = a_high * b_high;
    let middle = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    return vec2<u32>((p0 & 0xffffu) | (middle << 16u), p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u));
}

// Low 64 bits of a 64x64 product (Rust `wrapping_mul`).
fn u64_mul_low(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = mul32_wide(a.x, b.x);
    return vec2<u32>(low.x, low.y + a.x * b.y + a.y * b.x);
}

fn splitmix64(value: vec2<u32>) -> vec2<u32> {
    var z = u64_add(value, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    z = u64_mul_low(z ^ u64_shr(z, 30u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    z = u64_mul_low(z ^ u64_shr(z, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
    return z ^ u64_shr(z, 31u);
}

// ---- binary64 in software ----

fn f64_sign(a: vec2<u32>) -> u32 {
    return a.y >> 31u;
}

fn f64_field(a: vec2<u32>) -> u32 {
    return (a.y >> 20u) & 0x7ffu;
}

fn f64_is_zero(a: vec2<u32>) -> bool {
    return (a.x | (a.y & 0x7fffffffu)) == 0u;
}

fn f64_neg(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x, a.y ^ 0x80000000u);
}

fn f64_abs(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x, a.y & 0x7fffffffu);
}

// Significand with the hidden bit (53 bits) for a normal number.
fn f64_significand(a: vec2<u32>) -> vec2<u32> {
    let hidden = select(0u, 0x100000u, f64_field(a) != 0u);
    return vec2<u32>(a.x, (a.y & 0xfffffu) | hidden);
}

// Effective biased exponent: a = significand * 2^(exponent - 1075).
fn f64_exponent(a: vec2<u32>) -> i32 {
    return max(i32(f64_field(a)), 1);
}

// The significand normalized to bit 52 even for a subnormal, with the
// matching exponent; for non-zero a.
fn f64_normalized(a: vec2<u32>) -> vec3<u32> {
    var significand = f64_significand(a);
    var exponent = f64_exponent(a);
    let shift = u64_leading_zeros(significand) - 11u;
    if (shift != 0u) {
        significand = u64_shl(significand, shift);
        exponent = exponent - i32(shift);
    }
    return vec3<u32>(significand, bitcast<u32>(exponent));
}

// Rounds sig * 2^(exponent - 1084) (sig != 0) to nearest-even.
fn f64_round_pack(sign: u32, exponent_in: i32, sig_in: vec2<u32>) -> vec2<u32> {
    var exponent = exponent_in;
    var sig = sig_in;
    let leading = u64_leading_zeros(sig);
    if (leading == 0u) {
        sig = u64_shr_jam(sig, 1u);
        exponent = exponent + 1;
    } else if (leading > 1u) {
        sig = u64_shl(sig, leading - 1u);
        exponent = exponent - i32(leading - 1u);
    }
    if (exponent < 0) {
        sig = u64_shr_jam(sig, u32(min(-exponent, 64)));
        exponent = 0;
    }
    if (exponent >= 0x7ff) {
        return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
    }
    let round_bits = sig.x & 0x3ffu;
    sig = u64_shr(u64_add(sig, vec2<u32>(0x200u, 0u)), 10u);
    if (round_bits == 0x200u) {
        sig.x = sig.x & 0xfffffffeu;
    }
    let packed = u64_add(vec2<u32>(0u, u32(exponent) << 20u), sig);
    if ((packed.y >> 20u) >= 0x7ffu) {
        return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
    }
    return vec2<u32>(packed.x, packed.y | (sign << 31u));
}

fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a_zero = f64_is_zero(a);
    let b_zero = f64_is_zero(b);
    if (a_zero && b_zero) {
        return vec2<u32>(0u, (f64_sign(a) & f64_sign(b)) << 31u);
    }
    if (a_zero) {
        return b;
    }
    if (b_zero) {
        return a;
    }
    var large = a;
    var small = b;
    if (u64_lt(f64_abs(a), f64_abs(b))) {
        large = b;
        small = a;
    }
    let large_exponent = f64_exponent(large);
    let large_sig = u64_shl(f64_significand(large), 10u);
    let small_sig = u64_shr_jam(
        u64_shl(f64_significand(small), 10u),
        u32(large_exponent - f64_exponent(small)),
    );
    let sign = f64_sign(large);
    if (sign == f64_sign(small)) {
        return f64_round_pack(sign, large_exponent - 1, u64_add(large_sig, small_sig));
    }
    let difference = u64_sub(large_sig, small_sig);
    if (u64_is_zero(difference)) {
        return vec2<u32>(0u, 0u);
    }
    return f64_round_pack(sign, large_exponent - 1, difference);
}

fn f64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return f64_add(a, f64_neg(b));
}

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let sign = f64_sign(a) ^ f64_sign(b);
    if (f64_is_zero(a) || f64_is_zero(b)) {
        return vec2<u32>(0u, sign << 31u);
    }
    let na = f64_normalized(a);
    let nb = f64_normalized(b);
    let p00 = mul32_wide(na.x, nb.x);
    let p01 = mul32_wide(na.x, nb.y);
    let p10 = mul32_wide(na.y, nb.x);
    let p11 = mul32_wide(na.y, nb.y);
    // limb1 = p00.y + p01.x + p10.x; limb2 = p01.y + p10.y + p11.x + carries.
    let s1 = p00.y + p01.x;
    var carry = select(0u, 1u, s1 < p00.y);
    let limb1 = s1 + p10.x;
    carry = carry + select(0u, 1u, limb1 < s1);
    let s2 = p01.y + p10.y;
    var carry2 = select(0u, 1u, s2 < p01.y);
    let s3 = s2 + p11.x;
    carry2 = carry2 + select(0u, 1u, s3 < s2);
    let limb2 = s3 + carry;
    carry2 = carry2 + select(0u, 1u, limb2 < s3);
    let limb3 = p11.y + carry2;
    // The 106-bit product shifted right by 42 with sticky low bits.
    var sig = vec2<u32>((limb1 >> 10u) | (limb2 << 22u), (limb2 >> 10u) | (limb3 << 22u));
    if ((p00.x | (limb1 & 0x3ffu)) != 0u) {
        sig.x = sig.x | 1u;
    }
    let exponent = bitcast<i32>(na.z) + bitcast<i32>(nb.z) - 1024;
    return f64_round_pack(sign, exponent, sig);
}

// b != 0.
fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let sign = f64_sign(a) ^ f64_sign(b);
    if (f64_is_zero(a)) {
        return vec2<u32>(0u, sign << 31u);
    }
    let na = f64_normalized(a);
    let nb = f64_normalized(b);
    let divisor = nb.xy;
    var remainder = na.xy;
    var exponent = bitcast<i32>(na.z) - bitcast<i32>(nb.z) + 1022;
    if (u64_lt(remainder, divisor)) {
        remainder = u64_shl(remainder, 1u);
        exponent = exponent - 1;
    }
    remainder = u64_sub(remainder, divisor);
    var quotient = vec2<u32>(1u, 0u);
    // Run-time bound (62), see `Params::p8`.
    for (var bit = 0u; bit < params.p8.w; bit = bit + 1u) {
        remainder = u64_shl(remainder, 1u);
        quotient = u64_shl(quotient, 1u);
        if (!u64_lt(remainder, divisor)) {
            remainder = u64_sub(remainder, divisor);
            quotient.x = quotient.x | 1u;
        }
    }
    if (!u64_is_zero(remainder)) {
        quotient.x = quotient.x | 1u;
    }
    return f64_round_pack(sign, exponent, quotient);
}

// a >= 0.
fn f64_sqrt(a: vec2<u32>) -> vec2<u32> {
    if (f64_is_zero(a)) {
        return a;
    }
    let na = f64_normalized(a);
    var significand = na.xy;
    var exponent = bitcast<i32>(na.z) - 1075;
    if ((exponent & 1) != 0) {
        significand = u64_shl(significand, 1u);
        exponent = exponent - 1;
    }
    // Radicand significand * 2^56 < 2^110 as four limbs; 55 digit pairs.
    var limbs = array<u32, 4>(
        0u,
        significand.x << 24u,
        (significand.x >> 8u) | (significand.y << 24u),
        significand.y >> 8u,
    );
    var remainder = vec2<u32>(0u, 0u);
    var root = vec2<u32>(0u, 0u);
    // Run-time bound (55).
    for (var step = 0u; step < params.p9.x; step = step + 1u) {
        let pair = 54u - step;
        let digits = (limbs[pair >> 4u] >> ((pair & 15u) * 2u)) & 3u;
        remainder = u64_shl(remainder, 2u);
        remainder.x = remainder.x | digits;
        let trial = u64_shl(root, 2u) | vec2<u32>(1u, 0u);
        root = u64_shl(root, 1u);
        if (!u64_lt(remainder, trial)) {
            remainder = u64_sub(remainder, trial);
            root.x = root.x | 1u;
        }
    }
    var sig = u64_shl(root, 8u);
    if (!u64_is_zero(remainder)) {
        sig.x = sig.x | 1u;
    }
    return f64_round_pack(0u, (exponent - 56) / 2 + 1076, sig);
}

// a < b for finite values.
fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (f64_is_zero(a) && f64_is_zero(b)) {
        return false;
    }
    let sa = f64_sign(a);
    if (sa != f64_sign(b)) {
        return sa == 1u;
    }
    if (sa == 0u) {
        return u64_lt(a, b);
    }
    return u64_lt(f64_abs(b), f64_abs(a));
}

fn f64_from_u32(value: u32) -> vec2<u32> {
    if (value == 0u) {
        return vec2<u32>(0u, 0u);
    }
    return f64_round_pack(0u, 1084, vec2<u32>(value, 0u));
}

// Exact f32 -> f64 widening of finite bits.
fn f64_from_f32(bits: u32) -> vec2<u32> {
    let sign = bits & 0x80000000u;
    let field = (bits >> 23u) & 0xffu;
    let fraction = bits & 0x7fffffu;
    if (field == 0u) {
        if (fraction == 0u) {
            return vec2<u32>(0u, sign);
        }
        let top = 31u - countLeadingZeros(fraction);
        let normalized = (fraction << (23u - top)) & 0x7fffffu;
        return vec2<u32>(normalized << 29u, sign | ((top + 874u) << 20u) | (normalized >> 3u));
    }
    return vec2<u32>(fraction << 29u, sign | ((field + 896u) << 20u) | (fraction >> 3u));
}

// Rust `value as f32`: round to nearest-even, overflow to infinity.
fn f32_from_f64(a: vec2<u32>) -> u32 {
    let sign = a.y & 0x80000000u;
    let field = f64_field(a);
    if (field == 0u) {
        return sign;
    }
    let significand = f64_significand(a);
    let exponent = i32(field) - 896;
    if (exponent >= 255) {
        return sign | 0x7f800000u;
    }
    var shift = 29u;
    if (exponent < 1) {
        shift = 29u + u32(1 - exponent);
    }
    if (shift >= 54u) {
        return sign;
    }
    let quotient = u64_shr(significand, shift);
    let remainder = u64_sub(significand, u64_shl(quotient, shift));
    let half = u64_shl(vec2<u32>(1u, 0u), shift - 1u);
    var rounded = quotient.x;
    if (u64_lt(half, remainder)
        || (remainder.x == half.x && remainder.y == half.y && (rounded & 1u) == 1u)) {
        rounded = rounded + 1u;
    }
    if (exponent < 1) {
        return sign | rounded;
    }
    let bits = (u32(exponent - 1) << 23u) + rounded;
    if ((bits >> 23u) >= 255u) {
        return sign | 0x7f800000u;
    }
    return sign | bits;
}

// floor(a) for 0 <= a, saturated to u32.
fn f64_floor_u32(a: vec2<u32>) -> u32 {
    if (f64_sign(a) == 1u) {
        return 0u;
    }
    let field = f64_field(a);
    if (field < 1023u) {
        return 0u;
    }
    if (field >= 1075u) {
        return 0xffffffffu;
    }
    let integer = u64_shr(f64_significand(a), 1075u - field);
    if (integer.y != 0u) {
        return 0xffffffffu;
    }
    return integer.x;
}

// ---- sampler ----

fn hash_unit(value: vec2<u32>) -> vec2<u32> {
    let bits = u64_shr(splitmix64(value), 11u);
    if (u64_is_zero(bits)) {
        return vec2<u32>(0u, 0u);
    }
    return f64_round_pack(0u, 1031, bits);
}

fn term(entry: u32) -> vec2<u32> {
    let packed = terms.values[entry >> 1u];
    if ((entry & 1u) == 0u) {
        return packed.xy;
    }
    return packed.zw;
}

// trunc(a) for finite a >= 0.
fn f64_trunc(a: vec2<u32>) -> vec2<u32> {
    let field = f64_field(a);
    if (field < 1023u) {
        return vec2<u32>(0u, 0u);
    }
    if (field >= 1075u) {
        return a;
    }
    let mask = u64_sub(u64_shl(vec2<u32>(1u, 0u), 1075u - field), vec2<u32>(1u, 0u));
    return vec2<u32>(a.x & ~mask.x, a.y & ~mask.y);
}

// (multiplier * index + offset) mod count.
fn stratum(index: u32) -> u32 {
    let count = params.p0.x;
    let product = u64_add(mul32_wide(params.p1.x, index), vec2<u32>(params.p1.y, 0u));
    var remainder = product.y % count;
    for (var bit = 0u; bit < params.p8.z; bit = bit + 1u) {
        let next = (product.x >> (31u - bit)) & 1u;
        let overflow = remainder >> 31u;
        let doubled = (remainder << 1u) | next;
        if (overflow != 0u || doubled >= count) {
            remainder = doubled - count;
        } else {
            remainder = doubled;
        }
    }
    return remainder;
}

// sequence_coordinates()[dimension] for the sample `index`. Every addition
// runs through one call site: the radical-inverse digits, the rotation and
// the subtraction of `fract`; or the stratum plus jitter before division.
fn coordinate(dimension: u32, index: u32) -> vec2<u32> {
    let stratified = params.p1.z == 0u;
    if (stratified && dimension == 1u) {
        return hash_unit(vec2<u32>(index, 0u) ^ params.p2.zw);
    }
    var base = 2u;
    var first = 0u;
    var rotation = params.p3.xy;
    if (stratified) {
        if (dimension == 3u) {
            base = 3u;
            first = 64u;
        }
    } else if (dimension == 1u) {
        base = 3u;
        first = 64u;
    } else if (dimension == 2u) {
        base = 5u;
        first = 127u;
    } else if (dimension == 3u) {
        base = 7u;
        first = 197u;
    }
    if (dimension == 1u) {
        rotation = params.p3.zw;
    } else if (dimension == 2u) {
        rotation = params.p4.xy;
    } else if (dimension == 3u) {
        rotation = params.p4.zw;
    }
    var result = vec2<u32>(0u, 0u);
    var value = index + 1u;
    var level = 0u;
    // 0: digits, 1: rotation (or jitter), 2: fract, 3: done.
    var phase = 0u;
    let stratum_jitter = stratified && dimension == 0u;
    if (stratum_jitter) {
        result = f64_from_u32(stratum(index));
        rotation = params.p2.xy;
        phase = 1u;
    }
    loop {
        var addend = vec2<u32>(0u, 0u);
        if (phase == 0u && value != 0u) {
            let digit = value % base;
            value = value / base;
            // The digit-0 term is +0.0, which leaves the sum unchanged.
            addend = term(first + level * base + digit);
            level = level + 1u;
        } else if (phase <= 1u) {
            addend = rotation;
            phase = 2u;
        } else {
            if (stratum_jitter || f64_field(result) < 1023u) {
                break;
            }
            addend = f64_neg(f64_trunc(result));
            phase = 3u;
        }
        result = f64_add(result, addend);
        if (phase == 3u) {
            break;
        }
    }
    if (stratum_jitter) {
        return f64_div(result, params.p5.xy);
    }
    return result;
}

// interpolate_array / weighted_vec3 component: (v0*w0 + v1*w1) + v2*w2.
fn weighted(
    offset: u32,
    width: u32,
    component: u32,
    vertices: vec3<u32>,
    weights: array<vec2<u32>, 3>,
) -> vec2<u32> {
    var sum = vec2<u32>(0u, 0u);
    for (var corner = 0u; corner < params.p8.x; corner = corner + 1u) {
        let value = f64_from_f32(source[offset + vertices[corner] * width + component]);
        let product = f64_mul(value, weights[corner]);
        if (corner == 0u) {
            sum = product;
        } else {
            sum = f64_add(sum, product);
        }
    }
    return sum;
}

fn larger(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (f64_lt(b, a)) {
        return a;
    }
    return b;
}

// sampling.rs `normalize` as f32 bits: v / max|v|, then over its length.
fn normalize_bits(v: array<vec2<u32>, 3>) -> vec3<u32> {
    let maximum = larger(f64_abs(v[0]), larger(f64_abs(v[1]), f64_abs(v[2])));
    if (f64_is_zero(maximum)) {
        return vec3<u32>(0u, 0u, 0u);
    }
    var scaled = array<vec2<u32>, 3>(vec2<u32>(0u), vec2<u32>(0u), vec2<u32>(0u));
    var sum = vec2<u32>(0u, 0u);
    var length = vec2<u32>(0u, 0u);
    var result = array<u32, 3>(0u, 0u, 0u);
    let three = params.p8.x;
    for (var step = 0u; step < three * 2u; step = step + 1u) {
        var numerator = vec2<u32>(0u, 0u);
        var denominator = maximum;
        if (step < three) {
            numerator = v[step];
        } else {
            if (step == three) {
                length = f64_sqrt(sum);
            }
            numerator = scaled[step - three];
            denominator = length;
        }
        let quotient = f64_div(numerator, denominator);
        if (step < three) {
            scaled[step] = quotient;
            let square = f64_mul(quotient, quotient);
            if (step == 0u) {
                sum = square;
            } else {
                sum = f64_add(sum, square);
            }
        } else {
            result[step - three] = f32_from_f64(quotient);
        }
    }
    return vec3<u32>(result[0], result[1], result[2]);
}

@compute @workgroup_size(64)
fn sample_surface(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let slot = (workgroup.y * params.p6.x + workgroup.x) * 64u + local;
    if (slot >= params.p0.z) {
        return;
    }
    let index = params.p0.y + slot;
    let three = params.p8.x;
    var coordinates = array<vec2<u32>, 4>(
        vec2<u32>(0u),
        vec2<u32>(0u),
        vec2<u32>(0u),
        vec2<u32>(0u),
    );
    for (var dimension = 0u; dimension < params.p8.y; dimension = dimension + 1u) {
        coordinates[dimension] = coordinate(dimension, index);
    }

    // select_record
    let record_count = params.p0.w;
    let column = min(f64_floor_u32(f64_mul(coordinates[0], params.p5.zw)), record_count - 1u);
    let probability = vec2<u32>(select_table[column * 3u], select_table[column * 3u + 1u]);
    var record = column;
    if (!f64_lt(coordinates[1], probability)) {
        record = select_table[column * 3u + 2u];
    }

    // [1 - radial, radial * (1 - c3), radial * c3]
    let radial = f64_sqrt(coordinates[2]);
    let third = coordinates[3];
    var canonical = array<vec2<u32>, 3>(vec2<u32>(0u), vec2<u32>(0u), vec2<u32>(0u));
    for (var corner = 0u; corner < three; corner = corner + 1u) {
        let difference = f64_sub(F64_ONE, select(third, radial, corner == 0u));
        if (corner == 0u) {
            canonical[0] = difference;
        } else {
            canonical[corner] = f64_mul(radial, select(third, difference, corner == 1u));
        }
    }
    let base = record * 8u;
    let vertices = vec3<u32>(records[base], records[base + 1u], records[base + 2u]);
    let triangle = records[base + 3u];
    let corners = records[base + 4u];
    var weights = array<vec2<u32>, 3>(vec2<u32>(0u), vec2<u32>(0u), vec2<u32>(0u));
    for (var corner = 0u; corner < 3u; corner = corner + 1u) {
        weights[(corners >> (corner * 2u)) & 3u] = canonical[corner];
    }

    // Interpolated components: position 3, then the present normal 3,
    // tangent 4, tex_coords_0 2 and color_0 4.
    let channels = params.p1.w;
    let widths = vec4<u32>(3u, 4u, 2u, 4u);
    var component_count = 3u;
    for (var channel = 0u; channel < 4u; channel = channel + 1u) {
        if ((channels & (1u << channel)) != 0u) {
            component_count = component_count + widths[channel];
        }
    }
    var values: array<vec2<u32>, 16>;
    var rounded: array<u32, 16>;
    for (var component = 0u; component < component_count; component = component + 1u) {
        var offset = 0u;
        var width = 3u;
        var local_component = component;
        var start = 3u;
        for (var channel = 0u; channel < 4u; channel = channel + 1u) {
            if ((channels & (1u << channel)) != 0u) {
                if (component >= start && component < start + widths[channel]) {
                    offset = params.p7[channel];
                    width = widths[channel];
                    local_component = component - start;
                }
                start = start + widths[channel];
            }
        }
        let value = weighted(offset, width, local_component, vertices, weights);
        values[component] = value;
        rounded[component] = f32_from_f64(value);
    }

    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        out_positions[slot * 3u + axis] = rounded[axis];
        out_geometric_normals[slot * 3u + axis] = records[base + 5u + axis];
    }
    out_provenance[slot * 7u] = triangle;
    for (var corner = 0u; corner < 3u; corner = corner + 1u) {
        out_provenance[slot * 7u + 1u + corner * 2u] = weights[corner].x;
        out_provenance[slot * 7u + 2u + corner * 2u] = weights[corner].y;
    }
    out_selection[slot * 5u] = record;
    out_selection[slot * 5u + 1u] = radial.x;
    out_selection[slot * 5u + 2u] = radial.y;
    out_selection[slot * 5u + 3u] = third.x;
    out_selection[slot * 5u + 4u] = third.y;
    if (channels == 0u) {
        return;
    }

    // Normalized normal (from the f64 interpolation) and tangent direction
    // (from its f32-rounded interpolation), through one normalize call site.
    let has_normals = (channels & CHANNEL_NORMALS) != 0u;
    let has_tangents = (channels & CHANNEL_TANGENTS) != 0u;
    let tangent_first = select(3u, 6u, has_normals);
    var normal = vec3<u32>(0u, 0u, 0u);
    var direction = vec3<u32>(0u, 0u, 0u);
    let jobs = select(0u, 1u, has_normals) + select(0u, 1u, has_tangents);
    for (var job = 0u; job < jobs; job = job + 1u) {
        let tangent = has_tangents && (job == 1u || !has_normals);
        var input = array<vec2<u32>, 3>(vec2<u32>(0u), vec2<u32>(0u), vec2<u32>(0u));
        for (var axis = 0u; axis < 3u; axis = axis + 1u) {
            if (tangent) {
                input[axis] = f64_from_f32(rounded[tangent_first + axis]);
            } else {
                input[axis] = values[3u + axis];
            }
        }
        let result = normalize_bits(input);
        if (tangent) {
            direction = result;
        } else {
            normal = result;
        }
    }

    var cursor = slot * params.p6.y;
    var next = tangent_first;
    if (has_normals) {
        out_attributes[cursor] = normal.x;
        out_attributes[cursor + 1u] = normal.y;
        out_attributes[cursor + 2u] = normal.z;
        cursor = cursor + 3u;
    }
    if (has_tangents) {
        let w = rounded[tangent_first + 3u];
        var handedness = source[params.p7.y + vertices.x * 4u + 3u];
        if ((w & 0x7fffffffu) != 0u) {
            handedness = (w & 0x80000000u) | 0x3f800000u;
        }
        out_attributes[cursor] = direction.x;
        out_attributes[cursor + 1u] = direction.y;
        out_attributes[cursor + 2u] = direction.z;
        out_attributes[cursor + 3u] = handedness;
        cursor = cursor + 4u;
        next = next + 4u;
    }
    if ((channels & CHANNEL_TEX_COORDS) != 0u) {
        out_attributes[cursor] = rounded[next];
        out_attributes[cursor + 1u] = rounded[next + 1u];
        cursor = cursor + 2u;
        next = next + 2u;
    }
    if ((channels & CHANNEL_COLORS) != 0u) {
        for (var component = 0u; component < 4u; component = component + 1u) {
            out_attributes[cursor + component] = rounded[next + component];
        }
        cursor = cursor + 4u;
    }
    if ((channels & CHANNEL_MATERIALS) != 0u) {
        out_attributes[cursor] = source[params.p6.w + triangle];
    }
}
